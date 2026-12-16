"""The benchmark editor: drafts, imports, and versions that never change."""

from __future__ import annotations

import json

import pytest

from modellab.bench import pack as packs
from modellab.bench.drafts import from_csv, slug
from modellab.bench.grade import grade
from modellab.services import Services

QUESTION = {"id": "q1", "category": "general", "text": "2+2?", "grader": "number", "expected": 4}


def complete(**changes) -> dict:
    return {
        "id": "",
        "version": "1.0.0",
        "name": "My Own Test",
        "license": "CC0",
        "categories": [
            {
                "id": "general",
                "name": "General",
                "group": "General",
                "prefix": "Q: ",
                "suffix": "\nA:",
                "stop": ["\n"],
            }
        ],
        "items": [QUESTION],
        **changes,
    }


async def test_from_an_empty_draft_to_a_benchmark(lab: Services):
    draft_id = lab.drafts.create()
    draft = lab.drafts.get(draft_id)
    assert draft["problem"] == "The pack needs a list of items."  # says what is missing, and still saves
    assert lab.drafts.save(draft_id, complete()) is None
    pack = lab.drafts.publish(draft_id)
    assert (pack.id, pack.items[0].prompt) == ("my-own-test", "Q: 2+2?\nA:")
    assert lab.drafts.get(draft_id) is None
    assert lab.packs.offered()[-1]["origin"] == "own"


async def test_a_published_version_never_changes(lab: Services):
    first = lab.drafts.create()
    lab.drafts.save(first, complete())
    pack = lab.drafts.publish(first)

    other = lab.drafts.create()
    problem = lab.drafts.save(other, complete(items=[{**QUESTION, "expected": 5}]))
    assert "already exists" in problem
    with pytest.raises(packs.PackError, match="higher version"):
        lab.drafts.publish(other)

    again = lab.drafts.create(pack.sha256)  # editing a finished benchmark starts its next version
    assert lab.drafts.get(again)["data"]["version"] == "1.1.0"
    assert lab.drafts.publish(again).sha256 != pack.sha256
    assert lab.packs.get(pack.sha256).items[0].expected == 4


async def test_a_copy_of_a_built_in_benchmark_gets_its_own_name(lab: Services):
    original = next(p for p in lab.packs.offered() if p["id"] == "arc-challenge")
    copy = lab.drafts.publish(lab.drafts.create(original["sha256"]))
    assert (copy.id, copy.version) == ("my-version-of-arc-challenge", "1.0.0")
    assert (copy.license, copy.source) == (original["license"], original["source"])  # both must stay


async def test_a_file_keeps_its_fingerprint(lab: Services):
    """Results are compared by this hash, so it must survive the way from one computer to another."""
    draft_id = lab.drafts.create()
    lab.drafts.save(draft_id, complete())
    pack = lab.drafts.publish(draft_id)
    text = json.dumps(pack.raw, ensure_ascii=False, indent=1)
    lab.packs.remove(pack.sha256)
    assert pack.sha256 not in {p["sha256"] for p in lab.packs.offered()}
    copy = lab.drafts.import_file("shared.json", text)
    assert lab.drafts.publish(copy).sha256 == pack.sha256


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("x.json", "{", "valid JSON"),
        ("x.json", "[]", "not a Model Lab pack"),
        ("x.json", "a" * 34_000_000, "too large"),
        ("x.csv", "color,shape\nred,round", "must name the columns"),
        ("x.csv", "question,answer\n", "no questions"),
        ("x.csv", 'question,answer\n"open quote,1', "Line 2"),
    ],
)
async def test_bad_files_are_explained(lab: Services, name: str, text: str, message: str):
    with pytest.raises(packs.PackError, match=message):
        lab.drafts.import_file(name, text)
    assert lab.drafts.list() == []


def parsed(text: str) -> packs.Pack:
    return packs.parse({**from_csv(text, "Table"), "id": "table"})


def test_csv_with_short_answers():
    pack = parsed(
        "﻿Category,Question,Answer\r\n"
        "Math,What is 1+1?,2\r\n"
        "Geography,Capital of France?,Paris|The city of Paris\r\n"
        'Math,"How many people, roughly, live there?","1,250"\r\n'
    )
    assert [c.name for c in pack.categories] == ["Math", "Geography"]
    assert [(i.grader, i.expected) for i in pack.items] == [
        ("number", 2),
        ("text", ["Paris", "The city of Paris"]),
        ("number", 1250),
    ]
    assert [i.id for i in pack.items] == ["math-0001", "geography-0001", "math-0002"]
    assert grade("text", " Paris.", pack.items[1].expected).passed


def test_csv_with_choices_and_semicolons():
    """Excel writes semicolons in many countries. The right answer may be given as a letter or as a text."""
    pack = parsed("question;A;B;C;answer\nLargest planet?;Mars;Jupiter;;B\nHot?;Ice;Fire;;fire\n")
    assert pack.items[0].text == "Largest planet?\nA. Mars\nB. Jupiter"
    assert [(i.grader, i.expected) for i in pack.items] == [("choice", "B")] * 2
    assert pack.items[0].prompt.endswith("B. Jupiter\nAnswer:")


def test_csv_content_stays_text():
    (item,) = parsed("question,answer\n=HYPERLINK(1),__import__('os')\n").items
    assert (item.text, item.expected) == ("=HYPERLINK(1)", ["__import__('os')"])


def test_ids_from_names():
    assert [slug(n) for n in ("My Own Test!", "Ünïcode", "x", "")] == [
        "my-own-test",
        "n-code",
        "pack-x",
        "pack",
    ]


async def test_a_benchmark_with_results_stays(lab: Services, gguf_file, scripted):
    from conftest import until

    draft_id = lab.drafts.create()
    lab.drafts.save(draft_id, complete())
    pack = lab.drafts.publish(draft_id)
    model = lab.library.add_path(gguf_file)
    run_id = lab.bench.create(pack_sha256=pack.sha256, model_ids=[model["id"]])
    await until(lambda: lab.db.one("SELECT state FROM runs")["state"] == "done")
    with pytest.raises(packs.PackError, match="Delete those runs first"):
        lab.packs.remove(pack.sha256)
    lab.bench.delete(run_id)
    lab.packs.remove(pack.sha256)
