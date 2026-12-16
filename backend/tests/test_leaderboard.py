"""The leaderboard ranks full answers to the same questions, and nothing else."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import ScriptedEngine, until

from modellab.bench import pack as packs
from modellab.services import Services


def a_pack(questions: int = 40) -> packs.Pack:
    categories = [
        {"id": c, "name": c.title(), "group": area, "prefix": "", "suffix": " =", "stop": ["\n"]}
        for c, area in (("sums", "Math"), ("words", "Language"), ("products", "Math"))
    ]
    items = [
        {
            "id": f"{c['id']}-{n}",
            "category": c["id"],
            "text": f"{c['id']} {n}",
            "grader": "number",
            "expected": n,
        }
        for c in categories
        for n in range(questions)
    ]
    raw = {"schema": packs.SCHEMA, "id": "test", "version": "1.0.0", "name": "Test", "categories": categories}
    return packs.parse({**raw, "items": items})


def right_up_to(limit: int):
    """A model that knows the first `limit` questions of each category."""

    def answer(prompt: str) -> str:
        number = prompt.split()[1] if prompt.endswith(" =") else "0"
        return number if int(number) < limit else "-1"

    return answer


def add(lab: Services, gguf_file: Path, name: str, size: int = 0) -> str:
    copy = gguf_file.with_name(f"{name}.gguf")
    copy.write_bytes(gguf_file.read_bytes() + b"\0" * size)
    return lab.library.add_path(copy)["id"]


async def run(
    lab: Services, scripted, pack: packs.Pack, model: str, knows: int, size: int | None = None
) -> str:
    scripted.answer = staticmethod(right_up_to(knows))
    run_id = lab.bench.create(pack_sha256=pack.sha256, model_ids=[model], per_category=size)
    await until(lambda: lab.db.one("SELECT state FROM runs WHERE id = ?", (run_id,))["state"] == "done")
    return run_id


@pytest.fixture
def pack(lab: Services) -> packs.Pack:
    pack = a_pack()
    lab.packs.keep(pack, origin="own")
    return pack


async def test_empty(lab: Services):
    assert lab.leaderboard.build() == {"benchmarks": [], "chosen": None, "unfinished": 0}


async def test_ranking(lab: Services, gguf_file: Path, scripted, pack: packs.Pack):
    weak, good, close = (
        add(lab, gguf_file, n, i) for i, n in enumerate(["Weak-Base", "Good-Base", "Close-Base"])
    )
    await run(lab, scripted, pack, weak, 10)
    await run(lab, scripted, pack, good, 30)
    await run(lab, scripted, pack, close, 29)
    board = lab.leaderboard.build()
    assert [(e["model"]["name"], e["rank"], e["score"]["passed"]) for e in board["entries"]] == [
        ("Good-Base", 1, 90),
        ("Close-Base", 2, 87),
        ("Weak-Base", 3, 30),
    ]
    best, close_one, weak_one = board["entries"]
    assert best["p_value"] is None
    assert close_one["p_value"] == 0.25 and weak_one["p_value"] < 1e-6  # only one of them is clearly behind
    assert [(a["name"], a["passed"], a["total"]) for a in best["areas"]] == [
        ("Math", 60, 80),
        ("Language", 30, 40),
    ]
    assert best["speed"]["gen_tps"] == 50
    assert str(gguf_file.parent) not in json.dumps(board)


async def test_larger_runs_count_for_smaller_samples(
    lab: Services, gguf_file: Path, scripted, pack: packs.Pack
):
    one, two = add(lab, gguf_file, "One"), add(lab, gguf_file, "Two", 1)
    await run(lab, scripted, pack, one, 30)  # all 40 of each category
    await run(lab, scripted, pack, two, 30, size=5)
    board = lab.leaderboard.build()
    (benchmark,) = board["benchmarks"]
    assert benchmark["sizes"] == [
        {"per_category": 5, "questions": 15, "models": 2},
        {"per_category": None, "questions": 120, "models": 1},
    ]
    assert board["chosen"]["per_category"] == 5  # the sample that most models have in common
    assert [e["score"]["passed"] for e in board["entries"]] == [15, 15]
    assert [e["rank"] for e in board["entries"]] == [1, 1]
    assert [e["score"]["total"] for e in lab.leaderboard.build(pack.sha256, None)["entries"]] == [120]


async def test_only_complete_and_current_results_count(
    lab: Services, gguf_file: Path, scripted, pack: packs.Pack
):
    model = add(lab, gguf_file, "Only-One")
    await run(lab, scripted, pack, model, 10)
    latest = await run(lab, scripted, pack, model, 20)
    assert [e["run_id"] for e in lab.leaderboard.build()["entries"]] == [latest]

    broken = await run(lab, scripted, pack, model, 40)
    lab.db.execute(
        "UPDATE results SET state = 'error', passed = NULL WHERE item_id = 'sums-3' AND run_model_id IN "
        "(SELECT id FROM run_models WHERE run_id = ?)",
        (broken,),
    )
    board = lab.leaderboard.build()
    assert [e["run_id"] for e in board["entries"]] == [latest]
    assert board["unfinished"] == 1


async def test_filters(lab: Services, gguf_file: Path, scripted, pack: packs.Pack):
    base, chat = add(lab, gguf_file, "Alpha-Base"), add(lab, gguf_file, "Alpha-Instruct", 1)
    await run(lab, scripted, pack, base, 10)
    await run(lab, scripted, pack, chat, 30)
    board = lab.leaderboard.build()
    assert {f["value"]: f["models"] for f in board["filters"]["kind"]} == {"base": 1, "instruct": 1}
    assert [f["value"] for f in board["filters"]["memory"]][0] == "4 GB"
    assert any("Base and instruction-tuned models are mixed" in note for note in board["notes"])

    only = lab.leaderboard.build(pack.sha256, None, {"kind": "base", "memory": "8 GB", "unknown": "x"})
    assert [e["model"]["name"] for e in only["entries"]] == ["Alpha-Base"]
    assert only["entries"][0]["rank"] == 1
    assert only["filters"] == board["filters"]  # the choices stay, so that a filter can be changed
    assert only["notes"] == []


async def test_benchmarks_are_never_mixed(lab: Services, gguf_file: Path, scripted, pack: packs.Pack):
    other = a_pack(questions=8)
    lab.packs.keep(other, origin="own")
    model = add(lab, gguf_file, "Model")
    await run(lab, scripted, pack, model, 10)
    await run(lab, scripted, other, model, 5)
    for sha256, total in ((pack.sha256, 120), (other.sha256, 24)):
        board = lab.leaderboard.build(sha256, None)
        assert [e["score"]["total"] for e in board["entries"]] == [total]
    assert len(board["benchmarks"]) == 2
    assert len(ScriptedEngine.instances) == 2
