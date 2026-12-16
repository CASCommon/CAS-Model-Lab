"""Benchmark packs: versioned JSON files of prompts and expected answers.

A pack is data. Nothing in it is ever executed, and its content hash is stored with every run, so a score
always points at the exact questions that produced it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .grade import GRADERS

SCHEMA = "modellab.pack/1"


class PackError(ValueError):
    """What is wrong with a pack, in words its author can act on."""


@dataclass(frozen=True)
class Category:
    id: str
    name: str
    group: str
    prefix: str
    suffix: str
    stop: tuple[str, ...]
    max_tokens: int


@dataclass(frozen=True)
class Item:
    id: str
    category: Category
    text: str
    grader: str
    expected: Any

    @property
    def prompt(self) -> str:
        """The exact text sent to every model."""
        return f"{self.category.prefix}{self.text}{self.category.suffix}"


@dataclass(frozen=True)
class Pack:
    id: str
    version: str
    name: str
    description: str
    license: str
    authors: tuple[str, ...]
    source: dict[str, str] | None  # where the questions come from, if somebody else wrote them
    sha256: str
    categories: tuple[Category, ...]
    items: tuple[Item, ...]
    raw: dict[str, Any]

    @property
    def context_needed(self) -> int:
        """Tokens that the longest question and its answer take, estimated at four bytes for each."""
        return max(len(item.prompt.encode()) // 4 + item.category.max_tokens for item in self.items)

    def summary(self) -> dict[str, Any]:
        counts = {c.id: 0 for c in self.categories}
        for item in self.items:
            counts[item.category.id] += 1
        return {
            "id": self.id,
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "license": self.license,
            "authors": list(self.authors),
            "source": self.source,
            "sha256": self.sha256,
            "items": len(self.items),
            "context_needed": self.context_needed,
            "categories": [
                {"id": c.id, "name": c.name, "group": c.group, "items": counts[c.id]} for c in self.categories
            ],
        }


def parse(raw: Any) -> Pack:
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise PackError(f"This is not a Model Lab pack. The schema must be “{SCHEMA}”.")
    pack_id = _text(raw, "id", "the pack")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", pack_id):
        raise PackError("The pack id may only use lowercase letters, digits and hyphens.")
    version = _text(raw, "version", "the pack")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise PackError("The pack version must look like 1.0.0.")

    categories: dict[str, Category] = {}
    for entry in _list(raw, "categories"):
        where = f"category {entry.get('id', '?')}"
        category = Category(
            id=_text(entry, "id", where),
            name=_text(entry, "name", where),
            group=_text(entry, "group", where),
            prefix=str(entry.get("prefix", "")),
            suffix=str(entry.get("suffix", "")),
            stop=tuple(_strings(entry.get("stop", []), f"stop in {where}")),
            max_tokens=_whole(entry.get("max_tokens", 64), 1, 8192, f"max_tokens in {where}"),
        )
        if category.id in categories:
            raise PackError(f"The category {category.id} appears twice.")
        categories[category.id] = category

    items: dict[str, Item] = {}
    for entry in _list(raw, "items"):
        where = f"question {entry.get('id', '?')}"
        item_id = _text(entry, "id", where)
        if item_id in items:
            raise PackError(f"The question {item_id} appears twice.")
        category = categories.get(entry.get("category", ""))
        if category is None:
            raise PackError(f"The {where} uses a category that doesn't exist.")
        grader = entry.get("grader")
        if grader not in GRADERS:
            raise PackError(f"The {where} uses an unknown grader. Choose one of: {', '.join(GRADERS)}.")
        problem = GRADERS[grader].check(entry.get("expected"))
        if problem:
            raise PackError(f"The {where} has a bad expected answer: {problem}")
        items[item_id] = Item(item_id, category, _text(entry, "text", where), grader, entry["expected"])

    return Pack(
        id=pack_id,
        version=version,
        name=_text(raw, "name", "the pack"),
        description=str(raw.get("description", "")),
        license=str(raw.get("license") or "not stated"),
        authors=tuple(_authors(raw.get("authors", []))),
        source=_source(raw.get("source")),
        sha256=content_hash(raw),
        categories=tuple(categories.values()),
        items=tuple(items.values()),
        raw=raw,
    )


def content_hash(raw: dict[str, Any]) -> str:
    canonical = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def select(pack: Pack, per_category: int | None) -> list[Item]:
    """The questions of a run, sorted by area and category: all of them, or the first few of each category.

    Always the same ones, so a small sample is part of every larger one, and runs of different size can be
    compared on what they share.
    """
    own: dict[str, list[Item]] = {}
    for item in pack.items:
        own.setdefault(item.category.id, []).append(item)
    areas = list(dict.fromkeys(c.group for c in pack.categories))
    categories = sorted(pack.categories, key=lambda c: areas.index(c.group))
    return [item for category in categories for item in own.get(category.id, [])[:per_category]]


def _text(entry: dict[str, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PackError(f"“{key}” is missing in {where}.")
    return value


def _list(raw: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = raw.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(v, dict) for v in value):
        raise PackError(f"The pack needs a list of {key}.")
    return value


def _strings(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value) or len(value) > 4:
        raise PackError(f"The {where} must be a list of up to four texts.")
    return value


def _authors(value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise PackError("“authors” must be a list of names.")
    return [v for v in value if v.strip()]


def _source(value: Any) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise PackError("“source” must have texts for name, url and revision.")
    if value.get("url") and not value["url"].startswith("https://"):
        raise PackError("The address of the source must start with https://.")
    return {k: value.get(k, "") for k in ("name", "url", "revision")}


def _whole(value: Any, low: int, high: int, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise PackError(f"The {where} must be a whole number from {low} to {high}.")
    return value
