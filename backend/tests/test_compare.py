"""Side-by-side comparisons: the order of things, and that a blind one stays blind."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import ScriptedEngine, until

from modellab.compare import TIE, ComparisonError
from modellab.inference.base import EngineError, GenerationOptions
from modellab.inference.manager import EngineBusy
from modellab.services import Services


def add_models(lab: Services, gguf_file: Path, count: int) -> list[str]:
    ids = []
    for n in range(count):
        copy = gguf_file.with_name(f"Model-{n}-Base.Q4_K_M.gguf")
        copy.write_bytes(gguf_file.read_bytes() + b"\0" * n)
        ids.append(lab.library.add_path(copy)["id"])
    return ids


def start(lab: Services, model_ids: list[str], blind: bool = True, **changes) -> str:
    wanted = {
        "mode": "raw",
        "prompt": "Once upon a time",
        "system": "",
        "context": 2048,
        "options": GenerationOptions(max_tokens=32, temperature=0.7),
    }
    return lab.comparisons.create(model_ids=model_ids, blind=blind, **{**wanted, **changes})


async def finished(lab: Services, comparison_id: str) -> dict:
    await until(lambda: lab.comparisons.get(comparison_id)["state"] != "running")
    await until(lambda: lab.inference.status()["busy_with"] is None)
    return lab.comparisons.get(comparison_id)


async def test_every_model_gets_the_same_request(lab: Services, gguf_file: Path, scripted):
    ids = add_models(lab, gguf_file, 3)
    result = await finished(lab, start(lab, ids, blind=False))
    assert result["state"] == "done"
    assert [a["model"]["id"] for a in result["answers"]] == ids  # in the chosen order
    assert [e.prompts for e in scripted.instances] == [["Once upon a time"]] * 3
    assert all(a["numbers"]["gen_tps"] == 50 and a["output"] == "42" for a in result["answers"])
    assert not any(e.is_alive for e in scripted.instances)
    assert lab.inference.status()["state"] == "empty"


async def test_a_blind_comparison_gives_nothing_away(lab: Services, gguf_file: Path, scripted, monkeypatch):
    events: list[dict] = []
    real = lab.events.publish
    monkeypatch.setattr(lab.events, "publish", lambda kind, **data: (events.append(data), real(kind, **data)))
    scripted.load_delay = 0.02
    ids = add_models(lab, gguf_file, 2)
    comparison_id = start(lab, ids)
    await until(lambda: lab.inference.status()["state"] == "loading")

    def secrets() -> str:
        return json.dumps(
            [lab.comparisons.get(comparison_id), lab.comparisons.list(), lab.inference.status()], default=str
        )

    assert "Model-" not in secrets()
    result = await finished(lab, comparison_id)
    assert result["hidden"]
    assert {a["output"] for a in result["answers"]} == {"42"}
    for telling in ("Model-", "gen_tps", "gguf", "Q4_K_M", ids[0], ids[1]):
        assert telling not in secrets(), telling
        assert telling not in json.dumps([e for e in events if "sample" not in e], default=str), telling

    lab.comparisons.vote(comparison_id, result["answers"][0]["id"])
    after = lab.comparisons.get(comparison_id)
    assert {a["model"]["id"] for a in after["answers"]} == set(ids)
    assert after["answers"][0]["numbers"]["gen_tps"] == 50
    with pytest.raises(ComparisonError, match="already voted"):
        lab.comparisons.vote(comparison_id, TIE)


async def test_the_text_of_a_blind_answer_waits_for_the_others(lab: Services, gguf_file: Path, scripted):
    """Otherwise the first answer to appear would show which model loads fastest."""
    scripted.load_delay = 0.05
    comparison_id = start(lab, add_models(lab, gguf_file, 2))
    await until(lambda: lab.db.one("SELECT 1 FROM comparison_answers WHERE state = 'done'"))
    early = lab.comparisons.get(comparison_id)
    assert early["state"] == "running"
    assert [(a["state"], a["output"]) for a in early["answers"]] == [("waiting", "")] * 2
    await finished(lab, comparison_id)


async def test_places_and_turns_are_shuffled_separately(lab: Services, gguf_file: Path, scripted):
    ids = add_models(lab, gguf_file, 4)
    seen = set()
    for _ in range(12):
        await finished(lab, start(lab, ids))
        rows = lab.db.all(
            "SELECT model_id, position, turn FROM comparison_answers WHERE comparison_id = "
            "(SELECT id FROM comparisons ORDER BY created_at DESC LIMIT 1) ORDER BY model_id"
        )
        seen.add((tuple(r["position"] for r in rows), tuple(r["turn"] for r in rows)))
    assert len({places for places, _ in seen}) > 1 and len({turns for _, turns in seen}) > 1
    assert any(places != turns for places, turns in seen)


async def test_votes_are_counted_by_pair(lab: Services, gguf_file: Path, scripted):
    ids = add_models(lab, gguf_file, 2)

    async def vote(for_model: str | None, blind: bool = True) -> None:
        result = await finished(lab, start(lab, ids, blind=blind))
        row = lab.db.one(
            "SELECT id FROM comparison_answers WHERE comparison_id = ? AND model_id = ?",
            (result["id"], for_model),
        )
        lab.comparisons.vote(result["id"], row["id"] if row else TIE)

    for choice in (ids[0], ids[0], ids[0], ids[1], None):
        await vote(choice)
    await vote(ids[1], blind=False)  # everyone could see the names, so it doesn't count
    (pair,) = lab.comparisons.tally()
    assert (pair["a"], pair["b"]) == ("Model-0-Base Q4_K_M", "Model-1-Base Q4_K_M")
    assert (pair["wins_a"], pair["wins_b"], pair["ties"]) == (3, 1, 1)
    assert pair["p_value"] == 0.625
    assert lab.comparisons.longest_won()["total"] == 4


async def test_stopping(lab: Services, gguf_file: Path, scripted):
    scripted.delay = 0.05
    scripted.answer = staticmethod(lambda prompt: "a long answer")
    comparison_id = start(lab, add_models(lab, gguf_file, 2))
    with pytest.raises(EngineBusy):  # one at a time
        start(lab, ["m_a", "m_b"])
    await until(lambda: lab.inference.status()["state"] == "answering")
    lab.comparisons.stop(comparison_id)
    result = await finished(lab, comparison_id)
    assert result["state"] == "stopped"
    assert not result["hidden"]  # there is nothing to vote on, so there is no reason to keep the names secret
    with pytest.raises(ComparisonError, match="at least two answers"):
        lab.comparisons.vote(comparison_id, TIE)


async def test_one_model_that_fails(lab: Services, gguf_file: Path, scripted, monkeypatch):
    real = ScriptedEngine.load

    async def load(self, options):
        if len(ScriptedEngine.instances) == 1:
            raise EngineError("There wasn't enough memory.")
        return await real(self, options)

    monkeypatch.setattr(ScriptedEngine, "load", load)
    result = await finished(lab, start(lab, add_models(lab, gguf_file, 3)))
    assert result["state"] == "done" and result["hidden"]
    failed = [a for a in result["answers"] if a["state"] == "failed"]
    assert [a["error"] for a in failed] == ["This model could not answer."]  # the reason could name the model
    with pytest.raises(ComparisonError):
        lab.comparisons.vote(result["id"], failed[0]["id"])


async def test_bad_requests(lab: Services, gguf_file: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(lab.runtime, "find", lambda: None)
    ids = add_models(lab, gguf_file, 2)
    for changes, message in (
        ({"model_ids": ids[:1]}, "two to four"),
        ({"model_ids": [ids[0], ids[0]]}, "two to four"),
        ({"model_ids": [ids[0], "m_nope"]}, "no longer in the library"),
        ({"prompt": "  "}, "prompt"),
        ({"mode": "chat"}, "no chat template"),
        ({}, "Model-0-Base can't run yet. llama.cpp isn't installed"),
    ):
        wanted = {"model_ids": ids, **changes}
        with pytest.raises(ComparisonError, match=message):
            start(lab, wanted.pop("model_ids"), **wanted)


async def test_a_benchmark_waits_for_a_comparison(lab: Services, gguf_file: Path, scripted):
    scripted.delay = 0.01
    ids = add_models(lab, gguf_file, 2)
    comparison_id = start(lab, ids)
    run_id = lab.bench.create(pack_sha256=lab.packs.offered()[0]["sha256"], model_ids=ids[:1], per_category=1)
    await until(lambda: lab.inference.status()["busy_with"] == "comparison")
    assert lab.db.one("SELECT state FROM runs")["state"] == "queued"
    with pytest.raises(EngineBusy, match="comparison"):
        await lab.inference.unload()
    await until(lambda: lab.comparisons.get(comparison_id)["state"] == "done")
    await until(lambda: lab.db.one("SELECT state FROM runs WHERE id = ?", (run_id,))["state"] == "done")


async def test_a_comparison_is_refused_during_a_benchmark(lab: Services, gguf_file: Path, scripted):
    scripted.delay = 0.01
    ids = add_models(lab, gguf_file, 2)
    lab.bench.create(pack_sha256=lab.packs.offered()[0]["sha256"], model_ids=ids[:1], per_category=1)
    await until(lambda: lab.inference.status()["busy_with"] == "benchmark")
    with pytest.raises(EngineBusy, match="benchmark"):
        start(lab, ids)
