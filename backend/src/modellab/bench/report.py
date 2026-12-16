"""Turn saved answers into scores, comparisons and exports. Everything here is computed, never stored."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from itertools import combinations, groupby
from typing import Any

from ..db import Database, now
from . import pack as packs
from .grade import describe
from .stats import median, paired_p_value, wilson
from .store import PackStore

EXPORT_SCHEMA = "modellab.run/1"
_TEXTS_UP_TO = 400  # questions whose text is sent along for the tooltips
_COLUMNS = 120  # of the answer strips. With more questions than this, several share a column
_GROUPS = 8  # of the answer strips. A pack with more categories than this is shown by area


def run_list(db: Database) -> list[dict[str, Any]]:
    """Every run with the score of each model, newest first."""
    runs = db.all(
        "SELECT r.*, p.name AS pack_name, p.version AS pack_version FROM runs r "
        "JOIN packs p ON p.sha256 = r.pack_sha256 ORDER BY r.created_at DESC"
    )
    models: dict[str, list[dict[str, Any]]] = {}
    for row in db.all(
        "SELECT m.id, m.run_id, m.state, m.model, COUNT(x.id) AS answered, "
        "COALESCE(SUM(x.passed), 0) AS passed, COALESCE(SUM(x.state = 'error'), 0) AS errors "
        "FROM run_models m LEFT JOIN results x ON x.run_model_id = m.id "
        "GROUP BY m.id ORDER BY m.run_id, m.position"
    ):
        model = json.loads(row.pop("model"))
        models.setdefault(row.pop("run_id"), []).append(
            {**row, "name": model["name"], "quantization": model["quantization"], "variant": model["variant"]}
        )
    return [{**r, "settings": json.loads(r["settings"]), "models": models.get(r["id"], [])} for r in runs]


def run_detail(db: Database, store: PackStore, run_id: str) -> dict[str, Any] | None:
    """Everything the result page shows, except the answers themselves.

    Each model has its marks as one character per question, in the order in which they were asked: 1 right,
    0 wrong, e no answer because of an error, - not asked yet. A run over 14,000 questions stays small that
    way. `question_detail` has the rest of one question.
    """
    run = db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
    if run is None:
        return None
    settings = json.loads(run["settings"])
    pack = store.get(run["pack_sha256"])
    items = packs.select(pack, settings["per_category"])
    hardware = db.one("SELECT data FROM hardware WHERE id = ?", (run["hardware_id"],))
    models = [
        _model_report(db, row, items)
        for row in db.all("SELECT * FROM run_models WHERE run_id = ? ORDER BY position", (run_id,))
    ]
    for model, title in zip(models, titles([m["model"] for m in models]), strict=True):
        model["title"] = title
    pairs = [
        {"a": a["id"], "b": b["id"], **compare(a["marks"], b["marks"])} for a, b in combinations(models, 2)
    ]
    return {
        **run,
        **verdict(models, pairs, len(items)),
        "settings": settings,
        "pack": pack.summary(),
        "questions": {
            "count": len(items),
            "categories": _asked_categories(items),
            "groups": _strip_groups(items),
            "per_column": -(-len(items) // _COLUMNS),
            "texts": [i.text[:200] for i in items] if len(items) <= _TEXTS_UP_TO else None,
        },
        "hardware": json.loads(hardware["data"]) if hardware else None,
        "models": models,
        "pairs": pairs,
        "differences": differences(models) + _unanswered(models),
    }


def _asked_categories(items: list[packs.Item]) -> list[dict[str, Any]]:
    counts = Counter(item.category for item in items)
    return [{"id": c.id, "name": c.name, "group": c.group, "count": count} for c, count in counts.items()]


def _strip_groups(items: list[packs.Item]) -> list[dict[str, Any]]:
    """The labelled stretches of the answer strips: categories, or areas if there are many categories."""
    if len({item.category for item in items}) > _GROUPS:
        areas = Counter(item.category.group for item in items)
        return [{"name": name, "count": count} for name, count in areas.items()]
    return [{"name": c["name"], "count": c["count"]} for c in _asked_categories(items)]


def _model_report(db: Database, row: dict[str, Any], items: list[packs.Item]) -> dict[str, Any]:
    results = db.all(
        "SELECT item_id, state, passed, completion_tokens, ttft_ms, prompt_tps, gen_tps, total_ms "
        "FROM results WHERE run_model_id = ?",
        (row["id"],),
    )
    marks = marks_of(results, items)
    graded = [r for r in results if r["state"] == "ok"]
    return {
        "id": row["id"],
        "model_id": row["model_id"],
        "state": row["state"],
        "error": row["error"],
        "model": json.loads(row["model"]),
        "engine": json.loads(row["engine"]) if row["engine"] else None,
        "load_ms": row["load_ms"],
        "memory": json.loads(row["memory"]) if row["memory"] else {},
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "complete": len(graded) == len(items),
        "errors": len(results) - len(graded),
        "marks": marks,
        "score": score(marks),
        "categories": category_scores(marks, items),
        "areas": area_scores(marks, items),
        "speed": {
            "gen_tps": median([r["gen_tps"] for r in graded if r["gen_tps"]]),
            "prompt_tps": median([r["prompt_tps"] for r in graded if r["prompt_tps"]]),
            "ttft_ms": median([r["ttft_ms"] for r in graded if r["ttft_ms"]]),
            "total_ms": sum(r["total_ms"] or 0 for r in graded),
            "tokens": sum(r["completion_tokens"] or 0 for r in graded),
        },
    }


def marks_of(results: list[dict[str, Any]], items: list[packs.Item]) -> str:
    by_item = {r["item_id"]: _mark(r) for r in results}
    return "".join(by_item.get(item.id, "-") for item in items)


def _mark(result: dict[str, Any]) -> str:
    return "e" if result["state"] == "error" else "1" if result["passed"] else "0"


def category_scores(marks: str, items: list[packs.Item]) -> list[dict[str, Any]]:
    """One score per category that has an answer. `items` is sorted by category."""
    out, start = [], 0
    for category, group in groupby(items, key=lambda item: item.category):
        end = start + sum(1 for _ in group)
        result = score(marks[start:end])
        if result["total"]:
            out.append({"id": category.id, "name": category.name, "group": category.group, **result})
        start = end
    return out


def area_scores(marks: str, items: list[packs.Item]) -> list[dict[str, Any]]:
    """The categories of a pack belong to areas, such as Reasoning. One score for each of those."""
    areas: dict[str, str] = {}
    for mark, item in zip(marks, items, strict=True):
        areas[item.category.group] = areas.get(item.category.group, "") + mark
    return [{"name": name, **score(own)} for name, own in areas.items()]


def score(marks: str) -> dict[str, Any]:
    passed = marks.count("1")
    total = passed + marks.count("0")
    low, high = wilson(passed, total)
    return {
        "passed": passed,
        "total": total,
        "rate": passed / total if total else None,
        "low": low,
        "high": high,
    }


def compare(first: str, second: str) -> dict[str, Any]:
    """Two models on the questions that both of them answered."""
    seen = Counter(zip(first, second, strict=True))
    both, neither, only_a, only_b = seen["1", "1"], seen["0", "0"], seen["1", "0"], seen["0", "1"]
    return {
        "shared": both + neither + only_a + only_b,
        "only_a": only_a,
        "only_b": only_b,
        "both": both,
        "neither": neither,
        "p_value": paired_p_value(only_a, only_b),
    }


def titles(models: list[dict[str, Any]]) -> list[str]:
    """Names to tell models apart. Two files of the same model differ only in precision, so that is added."""
    names = Counter(m["name"] for m in models)
    return [
        f"{m['name']} {m['quantization'] or ''}".strip() if names[m["name"]] > 1 else m["name"]
        for m in models
    ]


def verdict(models: list[dict[str, Any]], pairs: list[dict[str, Any]], total: int) -> dict[str, str]:
    """What a run shows, in two plain sentences that never claim more than the numbers allow."""
    scored = [m for m in models if m["score"]["total"]]
    if not scored:
        headline = "No answers were recorded yet."
        if models and all(m["state"] == "failed" for m in models):
            one = len(models) == 1
            headline = f"{models[0]['title']} could not run." if one else "None of the models could run."
        return {"headline": headline, "detail": ""}
    said = _verdict(scored, pairs, total)
    if missing := [m["title"] for m in models if not m["score"]["total"]]:
        verb = "has" if len(missing) == 1 else "have"
        said["detail"] = f"{said['detail']} {join_names(missing)} {verb} no answers yet.".strip()
    return said


def _verdict(scored: list[dict[str, Any]], pairs: list[dict[str, Any]], total: int) -> dict[str, str]:
    if not all(m["complete"] for m in scored):
        parts = [f"{m['title']} {m['score']['passed']:,} of {m['score']['total']:,}" for m in scored]
        return {
            "headline": f"So far: {', '.join(parts)} right.",
            "detail": "Not every question has been answered, so don't compare the totals yet.",
        }
    ranked = sorted(scored, key=lambda m: -m["score"]["passed"])
    first, passed = ranked[0], ranked[0]["score"]["passed"]
    if len(ranked) == 1:
        low, high = percent(first["score"]["low"]), percent(first["score"]["high"])
        return {
            "headline": f"{first['title']} answered {passed:,} of {total:,} questions correctly.",
            "detail": f"With this many questions, its true rate is likely between {low} and {high}.",
        }
    tied = [m["title"] for m in ranked if m["score"]["passed"] == passed]
    if len(tied) > 1:
        both = "both" if len(tied) == 2 else "all"
        return {
            "headline": f"{join_names(tied)} {both} answered {passed:,} of {total:,} questions correctly.",
            "detail": "Look at the categories below to see where they differ.",
        }
    second = ranked[1]
    p = next(pair["p_value"] for pair in pairs if {pair["a"], pair["b"]} == {first["id"], second["id"]})
    chance = "p < 0.001" if p < 0.001 else f"p = {p_text(p)}"
    return {
        "headline": f"{first['title']} answered {passed:,} of {total:,} questions correctly, "
        f"{second['title']} {second['score']['passed']:,}.",
        "detail": f"A gap like this is unlikely to be chance ({chance}), but it only covers these {total:,} "
        "questions."
        if p < 0.05
        else f"With {total:,} questions, a gap this size can easily be chance ({chance}). "
        "Treat them as equal for now.",
    }


def percent(rate: float | None) -> str:
    return "none" if rate is None else f"{rate * 100:.0f}%"


def p_text(p: float) -> str:
    return "less than 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def join_names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def differences(models: list[dict[str, Any]]) -> list[str]:
    """Ways in which the models were not run under the same conditions. Shown beside every comparison."""
    out = []
    if len({m["model"]["variant"] for m in models}) > 1:
        out.append("Base and instruction-tuned models are mixed. They are built for different jobs.")
    quants = {m["model"]["quantization"] for m in models}
    if len(quants) > 1:
        out.append(
            f"The weights have different precision: {_join(quants)}. "
            "Lower precision usually costs some accuracy."
        )
    loaded = [m["engine"] for m in models if m["engine"]]
    engines = {f"{e['engine']} {e['version'] or ''}".strip() for e in loaded}
    if len(engines) > 1:
        out.append(f"They ran on different engines: {_join(engines)}. Compare speed with care.")
    devices = {str(e["settings"].get("device")) for e in loaded if e["settings"].get("device")}
    if len(devices) > 1:
        out.append(f"They ran on different devices: {_join(devices)}. Speeds can't be compared.")
    contexts = {e["settings"].get("context") for e in loaded if e["settings"].get("context")}
    if len(contexts) > 1:
        out.append(
            f"They were loaded with different context lengths: {_join(f'{c:,}' for c in contexts)} tokens."
        )
    return out


def _unanswered(models: list[dict[str, Any]]) -> list[str]:
    if len(models) < 2 or not any(m["score"]["total"] for m in models):
        return []
    if any(not m["complete"] for m in models if m["state"] in ("done", "failed")):
        return ["Not every model answered every question, so the totals cover different questions."]
    return []


def _join(values: Any) -> str:
    return join_names(sorted(str(v or "unknown") for v in values))


def question_detail(db: Database, store: PackStore, run_id: str, index: int) -> dict[str, Any] | None:
    """One question, by its position in the run, with every model's full answer."""
    run = db.one("SELECT pack_sha256, settings FROM runs WHERE id = ?", (run_id,))
    if run is None:
        return None
    items = packs.select(store.get(run["pack_sha256"]), json.loads(run["settings"])["per_category"])
    if not 0 <= index < len(items):
        return None
    item = items[index]
    rows = db.all(
        "SELECT m.id AS run_model_id, x.state, x.output, x.answer, x.passed, x.finish_reason, "
        "x.prompt_tokens, x.completion_tokens, x.ttft_ms, x.gen_tps, x.total_ms, x.error "
        "FROM run_models m LEFT JOIN results x ON x.run_model_id = m.id AND x.item_id = ? "
        "WHERE m.run_id = ? ORDER BY m.position",
        (item.id, run_id),
    )
    return {
        "index": index,
        "item_id": item.id,
        "category": item.category.name,
        "text": item.text,
        "prompt": item.prompt,
        "expected": describe(item.grader, item.expected),
        "answers": rows,
    }


def answers_by_question(db: Database, store: PackStore, run_id: str) -> list[dict[str, Any]]:
    """Every question of a run with the part of each model's answer that was graded."""
    run = db.one("SELECT pack_sha256, settings FROM runs WHERE id = ?", (run_id,))
    if run is None:
        return []
    items = packs.select(store.get(run["pack_sha256"]), json.loads(run["settings"])["per_category"])
    given = [
        {
            row["item_id"]: row
            for row in db.all(
                "SELECT item_id, state, passed, answer FROM results WHERE run_model_id = ?", (model["id"],)
            )
        }
        for model in db.all("SELECT id FROM run_models WHERE run_id = ? ORDER BY position", (run_id,))
    ]
    out = []
    for number, item in enumerate(items, 1):
        rows = [own.get(item.id) for own in given]
        out.append(
            {
                "number": number,
                "text": item.text,
                "grader": item.grader,
                "expected": describe(item.grader, item.expected),
                "answers": [
                    {"mark": _mark(row) if row else "-", "answer": row["answer"] if row else None}
                    for row in rows
                ],
            }
        )
    return out


# -- exports ------------------------------------------------------------------------------------------


def export_json(db: Database, store: PackStore, run_id: str) -> dict[str, Any] | None:
    """A complete, self-describing record of a run.

    Folder paths are left out, because they can reveal user and server names. Everything needed to repeat
    the run is in: pack hash, model revision and fingerprint, engine version, settings and hardware.
    """
    detail = run_detail(db, store, run_id)
    if detail is None:
        return None
    for key in ("headline", "detail"):
        del detail[key]
    items = packs.select(store.get(detail["pack"]["sha256"]), detail["settings"]["per_category"])
    detail["questions"] = [
        {
            "item_id": item.id,
            "category": item.category.id,
            "prompt": item.prompt,
            "expected": describe(item.grader, item.expected),
        }
        for item in items
    ]
    for model in detail["models"]:
        model["model"].pop("location", None)
        del model["model_id"], model["marks"]
        model["results"] = [
            {k: v for k, v in row.items() if k not in ("category", "expected")}
            for row in _results(db, model["id"])
        ]
    return {"schema": EXPORT_SCHEMA, "exported_at": now(), "run": detail}


def _results(db: Database, run_model_id: str) -> list[dict[str, Any]]:
    return db.all(
        "SELECT item_id, category, state, passed, answer, expected, finish_reason, prompt_tokens, "
        "completion_tokens, ttft_ms, prompt_tps, gen_tps, total_ms, error, output "
        "FROM results WHERE run_model_id = ? ORDER BY id",
        (run_model_id,),
    )


def export_csv(db: Database, run_id: str) -> str | None:
    """One row per answer, for spreadsheets."""
    models = db.all("SELECT id, model, engine FROM run_models WHERE run_id = ? ORDER BY position", (run_id,))
    if not models:
        return None
    columns = [
        "model", "quantization", "variant", "engine", "item_id", "category", "passed", "answer", "expected",
        "finish_reason", "prompt_tokens", "completion_tokens", "ttft_ms", "prompt_tps", "gen_tps", "total_ms",
        "error",
    ]  # fmt: skip
    out = io.StringIO()
    writer = csv.DictWriter(out, columns, extrasaction="ignore", lineterminator="\r\n")
    writer.writeheader()
    for row in models:
        model, engine = json.loads(row["model"]), json.loads(row["engine"] or "null")
        facts = {
            "model": model["name"],
            "quantization": model["quantization"],
            "variant": model["variant"],
            "engine": f"{engine['engine']} {engine['version'] or ''}".strip() if engine else "",
        }
        for result in _results(db, row["id"]):
            writer.writerow({k: _cell(v) for k, v in {**facts, **result}.items()})
    return "\ufeff" + out.getvalue()  # the mark makes Excel read it as UTF-8


def _cell(value: Any) -> Any:
    """Model output is untrusted. A leading =, +, - or @ would make a spreadsheet run it as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value
