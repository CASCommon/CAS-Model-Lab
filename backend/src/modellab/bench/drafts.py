"""Benchmarks that are still being written, and the way from a file or a finished benchmark to a draft.

A draft may be incomplete. Publishing turns it into a pack that never changes again: results point at the
hash of its content, so every later change is a new version.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

from ..db import Database, new_id, now
from . import pack as packs
from .store import PackStore

MAX_BYTES = 32 * 1024 * 1024
MAX_QUESTIONS = 50_000

# How a new category asks. It suits short answers: the model goes on after “Answer:” until the line ends.
NEW_CATEGORY = {"prefix": "Question: ", "suffix": "\nAnswer:", "stop": ["\n"], "max_tokens": 32}

_COLUMNS = {
    "question": ("question", "prompt", "text", "input"),
    "answer": ("answer", "expected", "solution", "target", "output", "correct"),
    "category": ("category", "subject", "topic"),
    "grader": ("grader", "type", "check"),
    "id": ("id",),
}


class Drafts:
    def __init__(self, db: Database, store: PackStore):
        self._db = db
        self._store = store

    def list(self) -> list[dict[str, Any]]:
        out = []
        for row in self._db.all("SELECT * FROM drafts ORDER BY updated_at DESC"):
            data = json.loads(row["data"])
            out.append(
                {
                    "id": row["id"],
                    "name": data.get("name") or "Untitled benchmark",
                    "version": data.get("version"),
                    "questions": len(data.get("items", [])),
                    "updated_at": row["updated_at"],
                }
            )
        return out

    def get(self, draft_id: str) -> dict[str, Any] | None:
        row = self._db.one("SELECT * FROM drafts WHERE id = ?", (draft_id,))
        if row is None:
            return None
        data = json.loads(row["data"])
        return {
            "id": row["id"],
            "data": data,
            "problem": self._problem(data),
            "updated_at": row["updated_at"],
        }

    def create(self, pack_sha256: str | None = None) -> str:
        """An empty draft, the next version of one's own benchmark, or a copy of a built-in one.

        The copy gets a name of its own, so that nobody takes its scores for those of the original.
        """
        if pack_sha256 is None:
            return self._add(_empty())
        data = json.loads(json.dumps(self._store.get(pack_sha256).raw))
        if self._store.is_built_in(pack_sha256):
            return self._add({**data, "id": "", "name": f"My version of {data['name']}", "version": "1.0.0"})
        major, minor, _ = data["version"].split(".")
        data["version"] = f"{major}.{int(minor) + 1}.0"
        return self._add(data)

    def import_file(self, name: str, text: str) -> str:
        """A benchmark from a file: JSON as Model Lab exports it, or a table in CSV format."""
        if len(text.encode()) > MAX_BYTES:
            raise packs.PackError("This file is too large. The limit is 32 MB.")
        if name.lower().endswith(".csv"):
            return self._add(from_csv(text, re.sub(r"\.csv$", "", name, flags=re.I)))
        try:
            raw = json.loads(text)
        except ValueError as exc:
            raise packs.PackError(
                "This file isn't valid JSON. Use a benchmark from Model Lab, or CSV."
            ) from exc
        packs.parse(raw)  # explains what is wrong
        return self._add(raw)

    def save(self, draft_id: str, data: dict[str, Any]) -> str | None:
        """Keep the changes. Returns what is still missing before it can be published."""
        data = {**data, "schema": packs.SCHEMA}
        if not self._db.update("drafts", draft_id, {"data": data, "updated_at": now()}):
            raise packs.PackError("This draft no longer exists.")
        return self._problem(data)

    def publish(self, draft_id: str) -> packs.Pack:
        draft = self.get(draft_id)
        if draft is None:
            raise packs.PackError("This draft no longer exists.")
        pack = packs.parse(_named(draft["data"]))
        if clash := self._clash(pack):
            raise packs.PackError(clash)
        with self._db.transaction():
            self._store.keep(pack, origin="own")
            self.delete(draft_id)
        return pack

    def delete(self, draft_id: str) -> None:
        self._db.execute("DELETE FROM drafts WHERE id = ?", (draft_id,))

    def _add(self, data: dict[str, Any]) -> str:
        if len(data["items"]) > MAX_QUESTIONS:
            raise packs.PackError(f"A benchmark can have at most {MAX_QUESTIONS:,} questions.")
        draft_id = new_id("draft")
        self._db.insert("drafts", {"id": draft_id, "data": data, "created_at": now(), "updated_at": now()})
        return draft_id

    def _problem(self, data: dict[str, Any]) -> str | None:
        try:
            return self._clash(packs.parse(_named(data)))
        except packs.PackError as exc:
            return str(exc)

    def _clash(self, pack: packs.Pack) -> str | None:
        """Two different benchmarks must never share a name and a version."""
        for other in self._store.offered():
            if (other["id"], other["version"]) == (pack.id, pack.version):
                if other["sha256"] == pack.sha256:
                    return "This is the same as a benchmark that you already have."
                return (
                    f"Version {pack.version} of “{pack.id}” already exists. Give this one a higher version."
                )
        return None


def _empty() -> dict[str, Any]:
    return {
        "schema": packs.SCHEMA,
        "id": "",  # follows from the name when it is published
        "version": "1.0.0",
        "name": "",
        "description": "",
        "license": "",
        "authors": [],
        "categories": [{"id": "general", "name": "General", "group": "General", **NEW_CATEGORY}],
        "items": [],
    }


def _named(data: dict[str, Any]) -> dict[str, Any]:
    return data if data.get("id") else {**data, "id": slug(str(data.get("name", "")))}


# -- CSV ----------------------------------------------------------------------------------------------


def from_csv(text: str, name: str) -> dict[str, Any]:
    """One question per line. The columns `question` and `answer` are needed.

    With the columns A, B, C and so on, the questions are multiple choice and the answer is a letter. Several
    accepted answers are separated by |. Nothing in the table is ever executed.
    """
    table = csv.DictReader(io.StringIO(text.lstrip("﻿"), newline=""), dialect=_dialect(text))
    given = {(name or "").strip().lower(): name for name in table.fieldnames or []}
    columns = {key: next((given[n] for n in names if n in given), None) for key, names in _COLUMNS.items()}
    if not columns["question"] or not columns["answer"]:
        raise packs.PackError(
            "The first line of the table must name the columns. “question” and “answer” are needed."
        )
    letters = [letter for letter in "ABCDEFGHIJ" if letter.lower() in given] if "b" in given else []

    data = {**_empty(), "name": name, "categories": [], "items": []}
    categories: dict[str, str] = {}
    counts: dict[str, int] = {}
    try:
        for row in table:
            cell = {key: (row.get(column) or "").strip() if column else "" for key, column in columns.items()}
            if not cell["question"]:
                continue
            options = [
                f"{letter}. {row[given[letter.lower()]].strip()}"
                for letter in letters
                if row.get(given[letter.lower()])
            ]
            category = cell["category"] or "General"
            if category not in categories:
                categories[category] = _unused(slug(category), set(categories.values()))
                data["categories"].append(
                    {"id": categories[category], "name": category, "group": category, **NEW_CATEGORY}
                    | ({"max_tokens": 4} if options else {})
                )
            own = categories[category]
            counts[own] = counts.get(own, 0) + 1
            grader, expected = _grader(cell["grader"].lower(), cell["answer"], options)
            data["items"].append(
                {
                    "id": cell["id"] or f"{own}-{counts[own]:04}",
                    "category": own,
                    "text": "\n".join([cell["question"], *options]),
                    "grader": grader,
                    "expected": expected,
                }
            )
    except csv.Error as exc:
        raise packs.PackError(f"Line {table.reader.line_num} of the table can't be read: {exc}.") from exc
    if not data["items"]:
        raise packs.PackError("The table has no questions.")
    return data


def _dialect(text: str) -> type[csv.Dialect] | csv.Dialect:
    """Excel uses semicolons in many countries, so look at the first line."""
    first = text.lstrip("﻿").split("\n", 1)[0]
    delimiter = max(",;\t", key=first.count)
    return type("Table", (csv.excel,), {"delimiter": delimiter, "strict": True})


def _grader(wanted: str, answer: str, options: list[str]) -> tuple[str, Any]:
    if wanted in ("", "auto"):
        wanted = "choice" if options else "number" if _number(answer) is not None else "text"
    if wanted == "number":
        value = _number(answer)
        return "number", answer if value is None else value
    if wanted == "text":
        return "text", [part.strip() for part in answer.split("|") if part.strip()]
    if wanted == "choice":  # the table may name the right answer by its text
        return "choice", next(
            (o[0] for o in options if o[3:].casefold() == answer.casefold()), answer.upper()
        )
    return wanted, answer


def _number(text: str) -> int | float | None:
    plain = text.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", text) else text
    if not re.fullmatch(r"-?\d+(\.\d+)?", plain):
        return None
    return float(plain) if "." in plain else int(plain)


def slug(name: str) -> str:
    """A name as an id: lowercase letters, digits and hyphens."""
    text = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60].strip("-")
    return text if len(text) >= 2 else f"pack-{text}".strip("-")


def _unused(wanted: str, taken: set[str]) -> str:
    return (
        wanted
        if wanted not in taken
        else next(f"{wanted}-{n}" for n in range(2, 10**6) if f"{wanted}-{n}" not in taken)
    )
