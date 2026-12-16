"""The report and the scorecard of a run, as web pages that need nothing from outside.

Prompts and model output are untrusted text. Everything goes through `e`, and the pages also forbid scripts
and network access in their own header, so that a mistake here couldn't do any harm.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from datetime import datetime
from html import escape
from importlib import resources
from typing import Any

from ..inference.manager import memory_used
from .report import join_names, p_text, percent

COLORS = ("#8f5fe0", "#cf5f88", "#2f86bd", "#a67c14")
CARD_COLORS = ("#ad81fe", "#e3769b", "#419bd4", "#c3972a")
CARD_SIZE = (1200, 630)
_CARD_MODELS = 5
_ALL_ANSWERS_UP_TO = 200  # questions. Longer runs only list those that tell the models apart
_ANSWERS_AT_MOST = 100
_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:"

_GRADERS = {
    "text": "Short answers count as right when the first line is an accepted answer, or starts with one. "
    "Capital letters, accents, articles and punctuation at the ends are ignored.",
    "number": "For numbers, the one after “the answer is” counts, or the last one if that phrase is missing.",
    "output": "Program output has to match exactly. Only the amount of space between parts is ignored.",
    "choice": "For multiple choice, the letter at the start of the answer counts, or the one after “the "
    "answer is”.",
}
_WORDS = {"1": ("ok", "Right"), "0": ("no", "Wrong"), "e": ("none", "Error"), "-": ("none", "Not asked")}


def report_page(detail: dict[str, Any], answers: list[dict[str, Any]]) -> str:
    """`detail` comes from `report.run_detail`, and `answers` from `report.answers_by_question`."""
    scored = [i for i, m in enumerate(detail["models"]) if m["score"]["total"]]
    answers = [{**a, "answers": [a["answers"][i] for i in scored]} for a in answers]
    detail = _only_scored(detail)
    models, pack, asked = detail["models"], detail["pack"], detail["questions"]["count"]
    sample = "all" if asked == pack["items"] else f"{asked:,} of its"
    meta = f"{pack['name']} {pack['version']}, {sample} {pack['items']:,} questions. {_day(detail)}."
    footer = (
        f"Made with CAS Model Lab {detail['app_version']} from saved answers. Run {detail['id']}, benchmark "
        f"fingerprint {pack['sha256'][:16]}."
    )
    body = [
        f"<header>{_logo(104, 68)}<p>CAS Model Lab<br>Benchmark report</p></header>",
        f"<h1>{e(detail['headline'])}</h1>",
        f'<p class="lead">{e(detail["detail"])}</p>',
        f'<p class="meta">{e(meta)} {e(_hardware(detail))}.</p>',
        strips(detail, COLORS),
        _legend(detail["questions"]["per_column"]),
        f"<h2>Correct answers</h2>{_scores(detail)}{_pairs(detail)}",
        f"<h2>Speed and memory</h2>{_speed(models)}",
        f'<h2>Models</h2><div class="models">{"".join(map(_model, models))}</div>',
        f"<h2>How the test was run</h2>{_method(detail, {a['grader'] for a in answers})}",
        f"<h2>What this result doesn’t show</h2>{_limits(detail)}",
        _answers(models, answers),
        f"<footer>{e(footer)}</footer>",
    ]
    return _page(detail["headline"], "report.css", "\n".join(body))


def card_page(detail: dict[str, Any]) -> str:
    """A picture for sharing, 1200 by 630 pixels."""
    detail = _only_scored(detail)
    models = sorted(detail["models"], key=lambda m: -m["score"]["passed"])[:_CARD_MODELS]
    colors = [CARD_COLORS[detail["models"].index(m) % 4] for m in models]
    engines = join_names(sorted({m["engine"]["engine"] for m in models if m["engine"]}) or ["no engine"])
    below = f"{detail['questions']['count']:,} questions, the same for every model"
    if rest := len(detail["models"]) - len(models):
        below += f". {rest} more models in the full report"
    body = (
        f'<main class="card card-{len(models)}">'
        f"<header>{_logo(119, 78)}<div><h1>{e(detail['pack']['name'])}</h1><p>{e(below)}</p></div></header>"
        f"{strips({**detail, 'models': models}, colors, card=True)}"
        f"<footer><p>{e(detail['detail'])}</p>"
        f"<p>{e(f'{_hardware(detail)}, {engines}. {_day(detail)}. Tested with CAS Model Lab.')}</p></footer>"
        "</main>"
    )
    return _page(detail["headline"], "card.css", body)


def _only_scored(detail: dict[str, Any]) -> dict[str, Any]:
    """Without models that gave no answer, because they failed or weren't asked yet. The report names them."""
    models = [m for m in detail["models"] if m["score"]["total"]]
    ids = {m["id"] for m in models}
    silent = [
        f"{m['title']} is not in this report, because it gave no answers. {m['error'] or ''}".strip()
        for m in detail["models"]
        if m["id"] not in ids
    ]
    return {
        **detail,
        "models": models,
        "pairs": [p for p in detail["pairs"] if {p["a"], p["b"]} <= ids],
        "differences": [*silent, *detail["differences"]],
    }


# -- the answer strips --------------------------------------------------------------------------------


def strips(detail: dict[str, Any], colors: Sequence[str], card: bool = False) -> str:
    """The answers of every model in the order of the questions: lit for right, dark for wrong.

    In long runs several questions share a column, and its height is the share that was right.
    """
    groups, step = detail["questions"]["groups"], detail["questions"]["per_column"]
    widths = [f'<div class="group" style="flex-grow:{-(-g["count"] // step)}">' for g in groups]
    names = "".join(f"{w}<span>{e(g['name'])}</span></div>" for w, g in zip(widths, groups, strict=True))
    out = [] if card else [f'<div class="strip names"><div class="title"></div>{names}</div>']
    for position, model in enumerate(detail["models"]):
        cells, start = "", 0
        for width, group in zip(widths, groups, strict=True):
            marks = model["marks"][start : start + group["count"]]
            start += group["count"]
            bars = "".join(_bar(marks[i : i + step]) for i in range(0, len(marks), step))
            cells += f"{width}{bars}</div>"
        score, facts = model["score"], model["model"]
        below = f"{score['passed']:,} of {score['total']:,} right"
        if card:
            below = ", ".join(filter(None, [facts["quantization"], _kind(facts)]))
            cells += f'<div class="score"><b>{percent(score["rate"])}</b>{_likely(score)}</div>'
        out.append(
            f'<div class="strip" style="--model:{colors[position % len(colors)]}">'
            f'<div class="title"><b>{e(model["title"])}</b><small>{e(below)}</small></div>{cells}</div>'
        )
    return f'<div class="strips">{"".join(out)}</div>'


def _bar(marks: str) -> str:
    right, total = marks.count("1"), marks.count("1") + marks.count("0")
    if not total:
        return '<i class="unasked"></i>'
    return f'<i class="right" style="--share:{right / total:.3f}"></i>' if right else "<i></i>"


def _legend(step: int) -> str:
    many = (
        ""
        if step == 1
        else f" Each bar stands for {step} questions, and its height for the share of right ones."
    )
    return (
        f'<p class="legend"><i class="right"></i> right <i></i> wrong.{many} All models got the same '
        "questions in the same order.</p>"
    )


# -- tables -------------------------------------------------------------------------------------------


def _scores(detail: dict[str, Any]) -> str:
    models, categories = detail["models"], detail["questions"]["categories"]
    head = [m["title"] for m in models]
    areas = list(dict.fromkeys(c["group"] for c in categories))
    total = "".join(
        f"<td><b>{m['score']['passed']:,} of {m['score']['total']:,}, {percent(m['score']['rate'])}</b>"
        f"{_likely(m['score'])}</td>"
        for m in models
    )
    total = f'<tr class="total"><th>All questions</th>{total}</tr>'
    if len(categories) <= 12:
        rows = ""
        for area in areas:
            if len(areas) > 1:
                rows += f'<tr class="area"><th colspan="{len(models) + 1}">{e(area)}</th></tr>'
            for c in categories:
                if c["group"] == area:
                    rows += _score_row(c["name"], [_pick(m["categories"], "id", c["id"]) for m in models])
        return _table(["Category", *head], rows + total)
    rows = "".join(_score_row(area, [_pick(m["areas"], "name", area) for m in models]) for area in areas)
    lines = "".join(
        _score_row(c["name"], [_pick(m["categories"], "id", c["id"]) for m in models], bars=False)
        for c in categories
    )
    return (
        _table(["Area", *head], rows + total)
        + f"<h3>All {len(categories)} subjects</h3>"
        + _table(["Subject", *head], lines, "small")
    )


def _score_row(name: str, scores: list[dict[str, Any] | None], bars: bool = True) -> str:
    cells = ""
    for position, score in enumerate(scores):
        if score and score["total"]:
            bar = _share(position, score["rate"]) if bars else ""
            cells += f"<td>{bar}{score['passed']:,} of {score['total']:,}</td>"
        else:
            cells += "<td>none</td>"
    return f"<tr><td>{e(name)}</td>{cells}</tr>"


def _pairs(detail: dict[str, Any]) -> str:
    names = {m["id"]: m["title"] for m in detail["models"]}
    out = ""
    for pair in detail["pairs"]:
        if pair["shared"]:
            a, b = e(names[pair["a"]]), e(names[pair["b"]])
            out += (
                f"<p>{pair['both']:,} of {pair['shared']:,} shared questions were answered correctly by "
                f"both. {a} alone got {pair['only_a']:,}, {b} alone got {pair['only_b']:,}, and "
                f"{pair['neither']:,} were missed by both. If the two were equally good, a split like this "
                f"would happen by chance with probability {p_text(pair['p_value'])}.</p>"
            )
    return out


def _speed(models: list[dict[str, Any]]) -> str:
    fastest = max((m["speed"]["gen_tps"] or 0 for m in models), default=0) or 1
    rows = ""
    for position, model in enumerate(models):
        speed, memory = model["speed"], memory_used(model["memory"])
        cells = [
            _share(position, (speed["gen_tps"] or 0) / fastest) + _tokens(speed["gen_tps"]),
            _tokens(speed["prompt_tps"]),
            _ms(speed["ttft_ms"]),
            _ms(model["load_ms"]),
            f"{memory / 1024**3:.1f} GB" if memory else "not measured",
        ]
        rows += f"<tr><td>{e(model['title'])}</td>{''.join(f'<td>{c}</td>' for c in cells)}</tr>"
    head = ["Median per answer", "Writing", "Reading", "First token after", "Loaded in", "Memory"]
    return _table(head, rows) + (
        '<p class="note">Memory is what the model took on the graphics card, or in system memory if it ran '
        "on the processor. Speeds depend on the hardware, the driver and the engine.</p>"
    )


def _answers(models: list[dict[str, Any]], answers: list[dict[str, Any]]) -> str:
    title, note, shown = "Every answer", "", answers
    if len(answers) > _ALL_ANSWERS_UP_TO:
        telling = [a for a in answers if any(x["mark"] == "0" for x in a["answers"])]
        if len(models) > 1:
            telling = [a for a in telling if len({x["mark"] for x in a["answers"]}) > 1]
        shown = telling[:_ANSWERS_AT_MOST]
        title = "Questions that the models answered differently" if len(models) > 1 else "Wrong answers"
        note = (
            f'<p class="note">{len(shown):,} of {len(telling):,}. The JSON and CSV exports of this run have '
            "every question and answer.</p>"
        )
    if not shown:
        return ""
    rows = ""
    for entry in shown:
        cells = ""
        for given in entry["answers"]:
            style, word = _WORDS[given["mark"]]
            cells += f'<td class="{style}"><b>{word}</b> {e(_short(given["answer"], 70))}</td>'
        question = f"<td>{entry['number']}</td><td>{e(_short(entry['text'], 260))}</td>"
        rows += f"<tr>{question}<td>{e(entry['expected'])}</td>{cells}</tr>"
    head = ["No.", "Question", "Expected", *(m["title"] for m in models)]
    return f"<h2>{title}</h2>{note}{_table(head, rows, 'answers')}"


def _table(head: list[str], rows: str, style: str = "") -> str:
    names = "".join(f"<th>{e(name)}</th>" for name in head)
    return f'<table class="{style}"><thead><tr>{names}</tr></thead><tbody>{rows}</tbody></table>'


def _share(position: int, share: float) -> str:
    return f'<i class="share" style="--model:{COLORS[position % 4]};--share:{share:.3f}"></i>'


# -- texts --------------------------------------------------------------------------------------------


def _model(model: dict[str, Any]) -> str:
    facts, engine = model["model"], model["engine"]
    device = engine["settings"].get("device") if engine else None
    where = {"cpu": "on the processor", None: "on a server"}.get(device, "on the graphics card")
    rows = {
        "Kind": _kind(facts),
        "Architecture": facts["architecture"],
        "Parameters": facts["param_count"] and f"{facts['param_count'] / 1e9:.2f} billion",
        "Precision": facts["quantization"],
        "Source": facts["repo_id"] or "local files",
        "Revision": facts["revision"],
        "File fingerprint": facts["fingerprint"],
        "License": facts["license"],
        "Engine": engine and f"{engine['engine']} {engine['version'] or ''}, {where}".replace(" ,", ","),
        "Problem": model["error"],
    }
    lines = "".join(f"<dt>{name}</dt><dd>{e(value)}</dd>" for name, value in rows.items() if value)
    return f"<section><h3>{e(model['title'])}</h3><dl>{lines}</dl></section>"


def _method(detail: dict[str, Any], graders: set[str]) -> str:
    settings, pack = detail["settings"], detail["pack"]
    lines = []
    if pack["source"] and pack["source"]["url"]:
        source, authors = pack["source"], pack["authors"]
        by = f" by {join_names(authors[:3])}{' and others' if len(authors) > 3 else ''}" if authors else ""
        link = f'<a href="{e(source["url"])}">{e(source["name"] or source["url"])}</a>'
        lines.append(f"The questions come from {link}{e(by)}, license {e(pack['license'])}.")
    lines += [
        "Every question was sent as plain text, with the same words around it for every model. No chat "
        "format was used.",
        f"The most likely answer was always taken (temperature {settings['temperature']:g}), with "
        f"{settings['context']:,} tokens of context. The models ran one after the other.",
        "Fixed rules decided what is right. No other AI model was asked to judge.",
        *(rule for name, rule in _GRADERS.items() if name in graders),
        "The likely range is a 95% Wilson interval. Two models are compared with the exact McNemar test, on "
        "the questions that only one of them got right.",
    ]
    return f"<ul>{''.join(f'<li>{line}</li>' for line in lines)}</ul>"


def _limits(detail: dict[str, Any]) -> str:
    asked, pack = detail["questions"]["count"], detail["pack"]
    lines = []
    if asked < pack["items"]:
        lines.append(
            f"Only {asked:,} of the {pack['items']:,} questions were used, the first ones of each category. "
            "The score can’t be compared with results for the whole benchmark."
        )
    if asked < 300:
        lines.append(f"With {asked:,} questions, only large differences can be told apart from chance.")
    lines.append(
        "It says nothing about abilities that these questions don’t ask for, such as holding a conversation, "
        "writing stories or handling sensitive topics."
    )
    if pack["source"]:
        lines += [
            "The questions are public. A model that saw them in training can score higher than it deserves.",
            "Scores published elsewhere often use other prompts and rules, so they can differ.",
        ]
    return f"<ul>{''.join(f'<li>{e(line)}</li>' for line in lines + detail['differences'])}</ul>"


# -- small helpers ------------------------------------------------------------------------------------


def e(value: Any) -> str:
    return escape(str(value or ""), quote=True)


def _short(text: str | None, length: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= length else f"{text[: length - 1].rstrip()}…"


def _pick(scores: list[dict[str, Any]], key: str, value: str) -> dict[str, Any] | None:
    return next((s for s in scores if s[key] == value), None)


def _kind(facts: dict[str, Any]) -> str:
    return {"base": "base model", "instruct": "instruction-tuned"}.get(facts["variant"], "")


def _likely(score: dict[str, Any]) -> str:
    return f"<small>likely {percent(score['low'])} to {percent(score['high'])}</small>"


def _tokens(value: float | None) -> str:
    return "not measured" if value is None else f"{value:,.{0 if value >= 100 else 1}f} tokens/s"


def _ms(value: float | None) -> str:
    if value is None:
        return "not measured"
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def _day(detail: dict[str, Any]) -> str:
    at = datetime.fromisoformat(detail["started_at"] or detail["created_at"]).astimezone()
    return f"{at:%B} {at.day}, {at.year}"


def _hardware(detail: dict[str, Any]) -> str:
    """The graphics card if a model ran on it, or else the processor."""
    facts = detail["hardware"]
    if not facts:
        return "Unknown hardware"
    devices = [m["engine"]["settings"].get("device") for m in detail["models"] if m["engine"]]
    cards = list(dict.fromkeys(g["name"] for g in facts["gpus"]))
    return (
        join_names(cards) if cards and any(d not in (None, "cpu") for d in devices) else facts["cpu"]["name"]
    )


def _logo(width: int, height: int) -> str:
    return f'<img src="{_file("cas-logo.webp", "image/webp")}" alt="CAS" width="{width}" height="{height}">'


def _file(name: str, kind: str) -> str:
    data = (resources.files("modellab") / "assets" / name).read_bytes()
    return f"data:{kind};base64,{base64.b64encode(data).decode()}"


def _page(title: str, style: str, body: str) -> str:
    font = _file("schibsted-grotesk.woff2", "font/woff2")
    css = (resources.files("modellab") / "assets" / style).read_text(encoding="utf-8")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{_CSP}">
<meta name="viewport" content="width=device-width">
<title>{e(title)}</title>
<style>
@font-face {{
  font-family: "Schibsted Grotesk";
  src: url({font}) format("woff2");
  font-weight: 400 900;
}}

{css}</style>
</head>
<body>
{body}
</body>
</html>
"""
