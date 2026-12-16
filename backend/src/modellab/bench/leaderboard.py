"""Rank every tested model on one benchmark.

Only full answers to the very same questions are ranked together. Because a small sample is always part of
every larger one, a run over more questions also counts for the smaller samples.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from ..db import Database
from ..inference.manager import memory_used
from . import pack as packs
from .report import area_scores, compare, differences, marks_of, score
from .stats import median
from .store import PackStore

GB = 1024**3
_SIZES = ((1e9, "Up to 1B"), (4e9, "1B to 4B"), (9e9, "4B to 9B"), (35e9, "9B to 35B"), (None, "Over 35B"))
_MEMORY = (4, 8, 12, 16, 24, 32, 48)


class Leaderboard:
    def __init__(self, db: Database, store: PackStore):
        self._db = db
        self._store = store
        self._answers: dict[tuple[str, int | None], dict[str, Any]] = {}  # finished runs never change

    def build(
        self,
        pack_sha256: str | None = None,
        per_category: int | None = None,
        filters: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """The ranking for one benchmark and sample size. If none is named, the one with the most models."""
        runs = self._complete_runs()
        benchmarks = self._benchmarks(runs)
        chosen = next((b for b in benchmarks if b["sha256"] == pack_sha256), None)
        if chosen is None:
            if not benchmarks:
                return {"benchmarks": [], "chosen": None, "unfinished": self._unfinished(None)}
            chosen = benchmarks[0]
            per_category = chosen["sizes"][0]["per_category"]
        pack = self._store.get(chosen["sha256"])
        items = packs.select(pack, per_category)
        listed = _latest(
            r for r in runs if r["pack_sha256"] == pack.sha256 and _covers(r["per_category"], per_category)
        )
        facets = {name: _facet(name, listed, value) for name, value in _FACETS.items()}
        wanted = {name: value for name, value in (filters or {}).items() if value and name in _FACETS}
        listed = [r for r in listed if all(value in _FACETS[name](r) for name, value in wanted.items())]
        entries = [{**r, **self._results(r["id"], items, per_category)} for r in listed]
        entries.sort(key=lambda e: (-e["score"]["passed"], -(e["speed"]["gen_tps"] or 0)))
        for entry in entries:
            first = entries[0]
            entry["rank"] = 1 + sum(e["score"]["passed"] > entry["score"]["passed"] for e in entries)
            entry["p_value"] = None if entry is first else compare(first["marks"], entry["marks"])["p_value"]
        notes = differences(entries)
        if len({e["hardware_id"] for e in entries}) > 1:
            notes.append("They were tested on different computers, so compare speed with care.")
        for entry in entries:
            del entry["marks"]
        return {
            "benchmarks": benchmarks,
            "chosen": {
                "sha256": pack.sha256,
                "per_category": per_category,
                "name": pack.name,
                "version": pack.version,
                "questions": len(items),
            },
            "filters": facets,
            "entries": entries,
            "notes": notes,
            "unfinished": self._unfinished(pack.sha256),
        }

    # -- what there is ------------------------------------------------------------------------------

    def _complete_runs(self) -> list[dict[str, Any]]:
        """Every model in every run that answered all of its questions, the newest first."""
        rows = self._db.all(
            "SELECT m.id, m.run_id, m.model, m.engine, m.memory, m.load_ms, m.finished_at, r.pack_sha256, "
            "r.settings, r.hardware_id, h.data AS hardware, "
            "(SELECT COUNT(*) FROM results x WHERE x.run_model_id = m.id AND x.state = 'ok') AS answered "
            "FROM run_models m JOIN runs r ON r.id = m.run_id LEFT JOIN hardware h ON h.id = r.hardware_id "
            "WHERE m.state = 'done' AND m.engine IS NOT NULL ORDER BY m.finished_at DESC"
        )
        out = []
        for row in rows:
            settings = json.loads(row.pop("settings"))
            if row.pop("answered") < settings["question_count"]:
                continue
            model = json.loads(row["model"])
            model.pop("location", None)
            memory = json.loads(row["memory"] or "{}")
            out.append(
                {
                    **row,
                    "model": model,
                    "engine": json.loads(row["engine"]),
                    "hardware": _hardware_name(json.loads(row["hardware"] or "null")),
                    "memory": memory_used(memory),
                    "per_category": settings["per_category"],
                    "questions": settings["question_count"],
                }
            )
        return out

    def _benchmarks(self, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The benchmarks that have results, each with the sample sizes that were run. Most models first."""
        out = []
        for sha256 in dict.fromkeys(r["pack_sha256"] for r in runs):
            own = [r for r in runs if r["pack_sha256"] == sha256]
            sizes = [
                {
                    "per_category": size,
                    "questions": questions,
                    "models": len(_latest(r for r in own if _covers(r["per_category"], size))),
                }
                for size, questions in dict.fromkeys((r["per_category"], r["questions"]) for r in own)
            ]
            sizes.sort(key=lambda s: (-s["models"], -s["questions"]))
            pack = self._store.get(sha256)
            out.append({"sha256": sha256, "name": pack.name, "version": pack.version, "sizes": sizes})
        return sorted(out, key=lambda b: -b["sizes"][0]["models"])

    def _unfinished(self, pack_sha256: str | None) -> int:
        """Models that are missing from the ranking, because some of their questions have no answer."""
        row = self._db.one(
            "SELECT COUNT(*) AS n FROM run_models m JOIN runs r ON r.id = m.run_id "
            "WHERE r.state NOT IN ('queued', 'running') AND (? IS NULL OR r.pack_sha256 = ?) "
            "AND (SELECT COUNT(*) FROM results x WHERE x.run_model_id = m.id AND x.state = 'ok') "
            "< json_extract(r.settings, '$.question_count')",
            (pack_sha256, pack_sha256),
        )
        return row["n"] if row else 0

    def _results(
        self, run_model_id: str, items: list[packs.Item], per_category: int | None
    ) -> dict[str, Any]:
        key = (run_model_id, per_category)
        if key not in self._answers:
            asked = {item.id for item in items}
            rows = self._db.all(
                "SELECT item_id, state, passed, ttft_ms, prompt_tps, gen_tps FROM results "
                "WHERE run_model_id = ?",
                (run_model_id,),
            )
            rows = [r for r in rows if r["item_id"] in asked]
            marks = marks_of(rows, items)
            self._answers[key] = {
                "marks": marks,
                "score": score(marks),
                "areas": area_scores(marks, items),
                "speed": {
                    k: median([r[k] for r in rows if r[k]]) for k in ("gen_tps", "prompt_tps", "ttft_ms")
                },
            }
        return dict(self._answers[key])


def _covers(larger: int | None, smaller: int | None) -> bool:
    """Whether a run with `larger` questions per category holds every question of the smaller sample."""
    return larger is None or (smaller is not None and larger >= smaller)


def _latest(runs: Any) -> list[dict[str, Any]]:
    """The newest result of every model on every engine. Models are told apart by weights, not by name."""
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:
        model = run["model"]
        weights = model["fingerprint"] or f"{model['name']} {model['quantization']}"
        seen.setdefault((weights, run["engine"]["engine"]), run)
    return list(seen.values())


def _hardware_name(hardware: dict[str, Any] | None) -> str:
    if not hardware:
        return "unknown hardware"
    return ", ".join(g["name"] for g in hardware["gpus"]) or hardware["cpu"]["name"]


# -- filters ------------------------------------------------------------------------------------------


def _size(run: dict[str, Any]) -> list[str]:
    count = run["model"]["param_count"]
    return [next(label for limit, label in _SIZES if limit is None or count <= limit)] if count else []


def _fits(run: dict[str, Any]) -> list[str]:
    """Every common amount of memory that is enough for this model."""
    need = run["memory"] or run["model"]["size_bytes"]
    return [f"{size} GB" for size in _MEMORY if need <= size * GB] if need else []


def _one(value: str | None) -> list[str]:
    return [value] if value else []


_FACETS: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "kind": lambda r: _one(r["model"]["variant"]),
    "size": _size,
    "memory": _fits,
    "precision": lambda r: _one(r["model"]["quantization"]),
    "architecture": lambda r: _one(r["model"]["architecture"]),
    "license": lambda r: _one(r["model"]["license"]),
    "engine": lambda r: _one(r["engine"]["engine"]),
}


def _facet(
    name: str, runs: list[dict[str, Any]], values: Callable[[dict[str, Any]], list[str]]
) -> list[dict[str, Any]]:
    """The choices of one filter, each with the number of models that it leaves."""
    counts: dict[str, int] = {}
    for run in runs:
        for value in values(run):
            counts[value] = counts.get(value, 0) + 1
    order = {"size": [label for _, label in _SIZES], "memory": [f"{s} GB" for s in _MEMORY]}.get(name)
    ordered = sorted(counts, key=order.index if order else str.casefold)
    return [{"value": value, "models": counts[value]} for value in ordered]
