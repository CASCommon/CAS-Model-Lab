"""The question pack, the graders, the statistics and the run engine."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import json
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path

import pytest
from conftest import ScriptedEngine, hf_folder, until

from modellab import __version__
from modellab.bench import pack as packs
from modellab.bench import report
from modellab.bench.engine import RunError
from modellab.bench.grade import grade
from modellab.bench.stats import median, paired_p_value, wilson
from modellab.bench.store import UnknownPack
from modellab.inference.base import LoadOptions, LoadStopped
from modellab.services import Services

FOLDER = Path(packs.__file__).parent.parent / "packs"
INDEX = json.loads((FOLDER / "index.json").read_text(encoding="utf-8"))
BUILT_IN = {name: packs.parse(json.loads((FOLDER / name).read_text(encoding="utf-8"))) for name in INDEX}
CORE = BUILT_IN["cas-core-check-1.0.0.json"]
BY_ID = {item.id: item for item in CORE.items}


# -- the built-in packs -------------------------------------------------------------------------------


def test_the_index_has_every_pack_with_its_hash():
    assert {p.name for p in FOLDER.glob("*.json")} - {"index.json"} == set(INDEX)
    assert {name: pack.sha256 for name, pack in BUILT_IN.items()} == INDEX
    for name, pack in BUILT_IN.items():
        assert name == f"{pack.id}-{pack.version}.json"


def test_public_benchmarks_are_complete():
    """The published numbers of questions, and an answer that fits each question."""
    sizes = {pack.id: len(pack.items) for pack in BUILT_IN.values()}
    assert sizes == {"cas-core-check": 60, "gsm8k": 1319, "arc-challenge": 1172, "mmlu": 14042}
    mmlu = next(p for p in BUILT_IN.values() if p.id == "mmlu")
    assert {c.group for c in mmlu.categories} == {
        "STEM", "Humanities", "Social sciences", "Health, business and other",
    }  # fmt: skip
    for pack in BUILT_IN.values():
        assert pack.id == "cas-core-check" or pack.source["url"].startswith(
            "https://huggingface.co/datasets/"
        )
        for item in pack.items:
            if item.grader == "choice":
                assert f"\n{item.expected}. " in item.text, item.id
                assert item.category.prefix.count("\nAnswer: ") == 5, item.category.id


# -- the answer key of the CAS Core Check -------------------------------------------------------------


def test_pack_is_balanced():
    assert len(CORE.items) == 60
    assert {c["items"] for c in CORE.summary()["categories"]} == {10}


@pytest.mark.parametrize("item", [i for i in CORE.items if i.category.id == "code"], ids=lambda i: i.id)
def test_code_answers_are_what_python_prints(item: packs.Item):
    """Runs our own ten snippets, so a wrong answer key can't slip in."""
    ran = subprocess.run([sys.executable, "-I", "-c", item.text], capture_output=True, text=True, check=True)
    assert ran.stdout.strip() == item.expected


def test_math_answers():
    expected = {
        "math-01": 8 * 14 + 5,
        "math-02": 120 + 45 * 8,
        "math-03": 40 * 0.75 - 5,
        "math-04": 240 / (15 - 3),
        "math-05": 96 / 2 / 3,
        "math-06": next(w * (w + 3) for w in range(100) if 2 * (2 * w + 3) == 46),
        "math-07": 45 / 18 * 60,
        "math-08": 30 - (12 + 18 - 6),
        "math-09": (55 + 20) / 5,
        "math-10": (10 / 5 + 10 / 20) * 60,
    }
    assert {i.id: i.expected for i in CORE.items if i.category.id == "math"} == expected


def test_pattern_answers():
    def letters(*positions: int) -> str:
        return "".join(chr(64 + p) for p in positions)

    expected = {
        "patterns-01": 24 * 2,
        "patterns-02": 6**2,
        "patterns-03": 29 + 11,
        "patterns-04": 8 + 13,
        "patterns-05": 3 // 3,
        "patterns-06": 11 + 3,
        "patterns-07": letters(9),
        "patterns-08": letters(20 - 4),
        "patterns-09": 11 + 5,
        "patterns-10": "ab" * 4,
    }
    for item_id, value in expected.items():
        assert BY_ID[item_id].expected == [str(value)]


def test_coin_puzzle_has_one_solution():
    """logic-06: exactly one of the three boxes tells the truth."""
    solutions = [coin for coin in (1, 2, 3) if sum((coin == 1, coin != 2, coin != 1)) == 1]
    assert solutions == [2]
    assert "2" in BY_ID["logic-06"].expected


def test_race_order_has_one_solution():
    """logic-01: Kim before Lee, Moe after Lee, Nia before Kim."""
    orders = [
        dict(zip("KLMN", places, strict=True))
        for places in product(range(4), repeat=4)
        if len(set(places)) == 4
    ]
    first = {min(o, key=o.get) for o in orders if o["K"] < o["L"] < o["M"] and o["N"] < o["K"]}
    assert first == {"N"}


def test_every_expected_answer_passes_its_own_grader():
    for item in CORE.items:
        if item.grader == "text":
            for accepted in item.expected:
                assert grade("text", f" {accepted}.", item.expected).passed, item.id
        elif item.grader == "number":
            assert grade("number", f" So the answer is {item.expected}.", item.expected).passed, item.id
        else:
            assert grade("output", f" {item.expected}", item.expected).passed, item.id


def test_prompts_never_contain_their_own_answer_twice():
    """The worked examples must not give away a later answer."""
    for item in CORE.items:
        for example in item.category.prefix.split("\n\n"):
            assert item.text not in example


# -- graders ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "given"),
    [
        (" B", "B"),
        ("(B)", "B"),
        ("B. Paris", "B"),
        ("**B**", "B"),
        ("The answer is (B).", "B"),
        ("A dog barks", "A dog barks"),  # an article, not the letter A
        ("Both are true", "Both are true"),
        ("", ""),
    ],
)
def test_choice_grader(output: str, given: str):
    assert grade("choice", output, "B") == (given == "B", given)


@pytest.mark.parametrize(
    ("output", "expected", "passed"),
    [
        (" Jupiter", ["Jupiter"], True),
        (" jupiter, the largest planet", ["Jupiter"], True),
        (" The Red Sea.", ["Red Sea"], True),
        (" “Priya”", ["Priya"], True),
        (" Pelé", ["Pele"], True),
        (" 60", ["6"], False),
        (" 6.5", ["6"], False),
        (" 6, 7", ["6"], True),
        (" -4", ["4"], False),
        (" nothing", ["no"], False),
        (" no, she is not", ["no"], True),
        (" It is Jupiter", ["Jupiter"], False),  # the few-shot format asks for the bare answer
        ("", ["no"], False),
        ("\nyes", ["yes"], True),
        (" no\nyes", ["yes"], False),  # only the first line counts
    ],
)
def test_text_grader(output: str, expected: list[str], passed: bool):
    assert grade("text", output, expected).passed is passed


@pytest.mark.parametrize(
    ("output", "expected", "passed"),
    [
        ("8 x 14 = 112, plus 5 is 117. The answer is 117.", 117, True),
        ("The answer is 12. Wait. The answer is 117.", 117, True),
        ("The answer is $1,250.50", 1250.5, True),
        ("She has 15 ducks", 15, True),
        ("The answer is 1", 150, False),
        ("The answer is -5", 5, False),
        ("no idea", 5, False),
    ],
)
def test_number_grader(output: str, expected: float, passed: bool):
    assert grade("number", output, expected).passed is passed


@pytest.mark.parametrize(
    ("output", "expected", "passed"),
    [
        (" [4,16,36]", "[4, 16, 36]", True),
        (" 3  2", "3 2", True),
        (" 32", "3 2", False),
        (" Ledom", "ledom", False),
        (" '15'", "15", False),
    ],
)
def test_output_grader(output: str, expected: str, passed: bool):
    assert grade("output", output, expected).passed is passed


# -- statistics ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("passed", "total", "low", "high"),
    # Newcombe, Statistics in Medicine 17 (1998), table I, score method
    [(81, 263, 0.2553, 0.3662), (15, 148, 0.0624, 0.1605), (0, 20, 0.0, 0.1611), (1, 29, 0.0061, 0.1718)],
)
def test_wilson_matches_published_values(passed: int, total: int, low: float, high: float):
    assert wilson(passed, total) == pytest.approx((low, high), abs=5e-5)


def test_wilson_at_the_edges():
    assert wilson(10, 10)[1] == pytest.approx(1)
    assert wilson(0, 0) == (0, 1)


def test_paired_p_value():
    assert paired_p_value(0, 0) == 1
    assert paired_p_value(7, 8) == 1
    assert paired_p_value(0, 6) == pytest.approx(2 / 2**6)
    assert paired_p_value(10, 2) == paired_p_value(2, 10) == pytest.approx(2 * (1 + 12 + 66) / 2**12)


def test_median():
    assert median([]) is None
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 2, 3]) == 2.5


# -- packs --------------------------------------------------------------------------------------------


def test_pack_hash_depends_on_content_not_formatting():
    raw = json.loads(json.dumps(CORE.raw))
    reordered = dict(reversed(list(raw.items())))
    assert packs.parse(reordered).sha256 == CORE.sha256
    raw["items"][0]["text"] += " "
    assert packs.parse(raw).sha256 != CORE.sha256


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p.update(schema="other"), "schema"),
        (lambda p: p.update(version="1"), "1.0.0"),
        (lambda p: p.update(id="Has Spaces"), "lowercase"),
        (lambda p: p["items"].append(dict(p["items"][0])), "twice"),
        (lambda p: p["items"][0].update(category="nope"), "doesn't exist"),
        (lambda p: p["items"][0].update(grader="eval"), "unknown grader"),
        (lambda p: p["items"][0].update(expected=[]), "bad expected answer"),
        (lambda p: p["categories"][0].update(max_tokens=0), "max_tokens"),
        (lambda p: p.update(items=[]), "list of items"),
    ],
)
def test_bad_packs_are_explained(change, message: str):
    raw = json.loads(json.dumps(CORE.raw))
    change(raw)
    with pytest.raises(packs.PackError, match=message):
        packs.parse(raw)


def test_a_small_sample_is_part_of_every_larger_one():
    small, large = ([i.id for i in packs.select(CORE, n)] for n in (2, 5))
    assert len(small) == 12
    assert small[:2] == ["knowledge-01", "knowledge-02"]
    assert set(small) < set(large) < {i.id for i in packs.select(CORE, None)}


# -- the sentences above a result ---------------------------------------------------------------------


def said(scores: list[tuple[str, int]], p: float = 1.0, total: int = 60, complete: bool = True) -> dict:
    models = [
        {
            "id": f"m{i}",
            "title": name,
            "complete": complete,
            "score": {"passed": passed, "total": total if complete else 20, "low": 0.72, "high": 0.91},
        }
        for i, (name, passed) in enumerate(scores)
    ]
    ids = [m["id"] for m in models]
    pairs = [{"a": a, "b": b, "p_value": p} for a, b in combinations(ids, 2)]
    return report.verdict(models, pairs, total)


def test_verdicts():
    """They never claim more than the numbers allow."""
    small_gap = said([("A", 49), ("B", 50)], p=0.77)
    assert small_gap["headline"] == "B answered 50 of 60 questions correctly, A 49."
    assert "can easily be chance (p = 0.77)" in small_gap["detail"]
    clear_gap = said([("A", 1200), ("B", 900)], p=0.0001, total=1319)
    assert clear_gap["headline"].startswith("A answered 1,200 of 1,319 questions correctly")
    assert "unlikely to be chance (p < 0.001)" in clear_gap["detail"]
    assert "only covers these 1,319 questions" in clear_gap["detail"]
    assert said([("A", 40), ("B", 40)])["headline"] == "A and B both answered 40 of 60 questions correctly."
    assert "A, B and C all answered" in said([("A", 40), ("B", 40), ("C", 40)])["headline"]
    assert "between 72% and 91%" in said([("A", 50)])["detail"]
    unfinished = said([("A", 10), ("B", 12)], complete=False)
    assert unfinished["headline"] == "So far: A 10 of 20, B 12 of 20 right."
    assert "don't compare" in unfinished["detail"]
    assert said([])["headline"] == "No answers were recorded yet."


def test_a_verdict_when_nothing_could_run():
    failed = [
        {
            "id": f"m{i}",
            "title": title,
            "state": "failed",
            "complete": False,
            "score": {"passed": 0, "total": 0},
        }
        for i, title in enumerate("AB")
    ]
    assert report.verdict(failed[:1], [], 60)["headline"] == "A could not run."
    assert report.verdict(failed, [], 60)["headline"] == "None of the models could run."
    assert report._unanswered(failed) == []
    waiting = [{**failed[0], "state": "waiting"}, failed[1]]
    assert report.verdict(waiting, [], 60)["headline"] == "No answers were recorded yet."


def test_a_verdict_names_models_without_answers():
    silent = {"id": "m9", "title": "C", "complete": False, "score": {"passed": 0, "total": 0}}
    alone = {"id": "m0", "title": "A", "complete": True}
    alone["score"] = {"passed": 50, "total": 60, "low": 0.72, "high": 0.91}
    assert report.verdict([alone, silent], [], 60)["detail"].endswith("C has no answers yet.")


def test_precision_is_added_only_to_tell_two_files_apart():
    q4, q8 = {"name": "Qwen3", "quantization": "Q4_K_M"}, {"name": "Qwen3", "quantization": "Q8_0"}
    assert report.titles([q4, {"name": "SmolLM3", "quantization": "Q4_K_M"}]) == ["Qwen3", "SmolLM3"]
    assert report.titles([q4, q8]) == ["Qwen3 Q4_K_M", "Qwen3 Q8_0"]


# -- runs ---------------------------------------------------------------------------------------------


def add_models(lab: Services, gguf_file: Path, count: int = 2) -> list[str]:
    ids = []
    for n in range(count):
        copy = gguf_file.with_name(f"Model-{n}-Base.Q4_K_M.gguf")
        copy.write_bytes(gguf_file.read_bytes() + b"\0" * n)
        ids.append(lab.library.add_path(copy)["id"])
    return ids


def state(lab: Services, run_id: str) -> str:
    return lab.db.one("SELECT state FROM runs WHERE id = ?", (run_id,))["state"]


async def test_two_models_same_questions(lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]):
    answers = {item.prompt: item for item in CORE.items}

    def reply(prompt: str) -> str:
        item = answers.get(prompt)
        if item is None:
            return "warm-up"
        right = item.expected[0] if isinstance(item.expected, list) else item.expected
        first_model = len(scripted.instances) == 1
        return f" {right}" if first_model or item.category.id == "math" else " wrong answer"

    scripted.answer = staticmethod(reply)
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=add_models(lab, gguf_file))
    await until(lambda: state(lab, run_id) == "done")
    detail = report.run_detail(lab.db, lab.packs, run_id)
    first, second = detail["models"]
    assert (first["score"]["passed"], second["score"]["passed"]) == (60, 10)
    assert first["complete"] and second["complete"]
    assert scripted.instances[0].prompts[1:] == scripted.instances[1].prompts[1:]  # identical prompts
    assert len(scripted.instances[0].prompts) == 61  # one warm-up that isn't recorded
    assert first["marks"] == "1" * 60
    assert second["marks"] == "0" * 20 + "1" * 10 + "0" * 30  # only the math questions
    assert [c["passed"] for c in second["categories"]] == [0, 0, 10, 0, 0, 0]
    pair = detail["pairs"][0]
    assert (pair["both"], pair["only_a"], pair["only_b"], pair["neither"]) == (10, 50, 0, 0)
    assert pair["p_value"] < 1e-10
    assert not any(e.is_alive for e in scripted.instances)
    assert lab.inference.status()["state"] == "empty"


async def test_pause_and_continue_keeps_answers(
    lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]
):
    scripted.delay = 0.002
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=add_models(lab, gguf_file, 1))
    await until(lambda: lab.bench.live and lab.bench.live["done"] >= 5)
    lab.bench.pause(run_id)
    await until(lambda: state(lab, run_id) == "paused")
    saved = lab.db.all("SELECT id, item_id FROM results ORDER BY id")
    assert 5 <= len(saved) < 60
    await until(lambda: lab.inference.status()["state"] == "empty")  # the GPU is free while paused
    scripted.delay = 0.0
    lab.bench.resume(run_id)
    await until(lambda: state(lab, run_id) == "done")
    after = lab.db.all("SELECT id, item_id FROM results ORDER BY id")
    assert len(after) == 60
    assert after[: len(saved)] == saved  # nothing was asked twice


async def test_pausing_does_not_wait_for_a_model_to_load(
    lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]
):
    scripted.load_delay = 60
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=add_models(lab, gguf_file))
    await until(lambda: lab.inference.status()["state"] == "loading")
    lab.bench.pause(run_id)
    await until(lambda: state(lab, run_id) == "paused", timeout=3)
    rows = lab.db.all("SELECT state, error FROM run_models")
    assert [(r["state"], r["error"]) for r in rows] == [("waiting", None)] * 2  # stopped, not failed
    scripted.load_delay = 0.0
    lab.bench.resume(run_id)
    await until(lambda: state(lab, run_id) == "done")


async def test_loading_for_the_playground_can_be_stopped(
    lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]
):
    (model,) = add_models(lab, gguf_file, 1)
    scripted.load_delay = 60
    loading = asyncio.create_task(lab.inference.load(model, LoadOptions()))
    await until(lambda: lab.inference.status()["state"] == "loading")
    lab.inference.cancel()
    with pytest.raises(LoadStopped):
        await loading
    assert (lab.inference.status()["state"], lab.inference.current) == ("empty", None)

    loading = asyncio.create_task(lab.inference.load(model, LoadOptions()))
    await until(lambda: lab.inference.status()["state"] == "loading")
    scripted.load_delay = 0.0
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=[model])  # a benchmark comes first
    with pytest.raises(LoadStopped):
        await loading
    await until(lambda: state(lab, run_id) == "done")
    await lab.inference.load(model, LoadOptions())
    assert lab.inference.status()["state"] == "ready"


async def test_cancel(lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]):
    scripted.delay = 0.01
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=add_models(lab, gguf_file, 1))
    await until(lambda: lab.bench.live and lab.bench.live["phase"] == "answering")
    lab.bench.cancel(run_id)
    await until(lambda: state(lab, run_id) == "cancelled")


async def test_recovery_after_a_crash(tmp_path: Path, gguf_file: Path, scripted: type[ScriptedEngine]):
    """Simulates a hard stop: the database still says the run is active when the app starts again."""
    from modellab.paths import AppPaths

    scripted.delay = 0.002
    lab = Services(AppPaths(tmp_path / "crash"))
    await lab.start()
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=add_models(lab, gguf_file, 1))
    await until(lambda: lab.bench.live and lab.bench.live["done"] >= 3)
    await lab.stop()
    with contextlib.closing(__import__("sqlite3").connect(tmp_path / "crash" / "modellab.db")) as raw:
        raw.execute("UPDATE runs SET state = 'running'")
        raw.execute("UPDATE run_models SET state = 'running'")
        raw.commit()

    lab = Services(AppPaths(tmp_path / "crash"))
    await lab.start()
    try:
        assert state(lab, run_id) == "interrupted"
        scripted.delay = 0.0
        lab.bench.resume(run_id)
        await until(lambda: state(lab, run_id) == "done")
        assert lab.db.one("SELECT COUNT(*) AS n FROM results")["n"] == 60
    finally:
        await lab.stop()


async def test_one_broken_model_does_not_stop_the_others(
    lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]
):
    ids = add_models(lab, gguf_file)
    real_load = ScriptedEngine.load

    async def load(self, options):
        if len(ScriptedEngine.instances) == 1:
            from modellab.inference.base import EngineError

            raise EngineError("There wasn't enough memory to load this model.")
        return await real_load(self, options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ScriptedEngine, "load", load)
        run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=ids, per_category=1)
        await until(lambda: state(lab, run_id) == "done")
    first, second = report.run_detail(lab.db, lab.packs, run_id)["models"]
    assert (first["state"], second["state"]) == ("failed", "done")
    assert "enough memory" in first["error"]
    lab.bench.resume(run_id)  # retry only what failed
    await until(lambda: state(lab, run_id) == "done")
    detail = report.run_detail(lab.db, lab.packs, run_id)
    assert all(m["complete"] for m in detail["models"])


async def test_a_failed_run_can_be_repeated_after_an_update(
    lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]
):
    scripted.load_error = "Something that the next version fixes."
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=add_models(lab, gguf_file), per_category=1)
    await until(lambda: state(lab, run_id) == "failed")
    lab.db.execute("UPDATE runs SET app_version = '0.1.9'")
    scripted.load_error = None
    lab.bench.resume(run_id)
    await until(lambda: state(lab, run_id) == "done")
    detail = report.run_detail(lab.db, lab.packs, run_id)
    assert all(m["complete"] and m["error"] is None for m in detail["models"])
    assert detail["app_version"] == __version__  # the version that the answers come from


@pytest.mark.parametrize("kind", ["gguf", "safetensors"])
async def test_a_run_needs_its_engine(
    lab: Services, gguf_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
):
    """Better no run at all than one in which every model fails."""
    monkeypatch.setattr(lab.runtime, "find", lambda: None)
    monkeypatch.setattr(lab.pytorch, "versions", lambda: {"torch": None, "transformers": None})
    model = lab.library.add_path(gguf_file if kind == "gguf" else hf_folder(tmp_path / "weights"))
    with pytest.raises(RunError, match="can't run yet.*" + ("llama.cpp" if kind == "gguf" else "PyTorch")):
        lab.bench.create(pack_sha256=CORE.sha256, model_ids=[model["id"]])
    assert lab.db.all("SELECT 1 FROM runs") == []


async def test_playground_is_refused_during_a_benchmark(
    lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]
):
    from modellab.inference.base import LoadOptions
    from modellab.inference.manager import EngineBusy

    scripted.delay = 0.01
    ids = add_models(lab, gguf_file, 1)
    run_id = lab.bench.create(pack_sha256=CORE.sha256, model_ids=ids)
    await until(lambda: lab.bench.live and lab.bench.live["phase"] == "answering")
    with pytest.raises(EngineBusy):
        await lab.inference.load(ids[0], LoadOptions())
    lab.bench.cancel(run_id)
    await until(lambda: lab.inference.status()["busy_with"] is None)
    await lab.inference.load(ids[0], LoadOptions())


async def test_bad_run_requests(lab: Services, gguf_file: Path):
    with pytest.raises(RunError):
        lab.bench.create(pack_sha256=CORE.sha256, model_ids=[])
    with pytest.raises(RunError):
        lab.bench.create(pack_sha256=CORE.sha256, model_ids=["m_nope"])
    with pytest.raises(UnknownPack):
        lab.bench.create(pack_sha256="nope", model_ids=add_models(lab, gguf_file, 1))


async def test_exports(lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]):
    scripted.answer = staticmethod(lambda prompt: " =HYPERLINK(1)")
    run_id = lab.bench.create(
        pack_sha256=CORE.sha256, model_ids=add_models(lab, gguf_file, 1), per_category=1
    )
    await until(lambda: state(lab, run_id) == "done")
    data = report.export_json(lab.db, lab.packs, run_id)
    assert data["schema"] == "modellab.run/1"
    text = json.dumps(data)
    assert str(gguf_file.parent) not in text  # no local paths in something people share
    assert data["run"]["models"][0]["model"]["fingerprint"].startswith("quick-sha256:")
    assert data["run"]["questions"][0]["prompt"].endswith("Answer:")
    assert [q["item_id"] for q in data["run"]["questions"]] == [
        r["item_id"] for r in data["run"]["models"][0]["results"]
    ]
    rows = list(csv.DictReader(io.StringIO(report.export_csv(lab.db, run_id).lstrip("﻿"))))
    assert len(rows) == 6
    assert rows[0]["answer"].startswith("'=")  # can't run as a spreadsheet formula


async def test_runs_wait_for_each_other(lab: Services, gguf_file: Path, scripted: type[ScriptedEngine]):
    scripted.delay = 0.001
    ids = add_models(lab, gguf_file, 1)
    runs = [lab.bench.create(pack_sha256=CORE.sha256, model_ids=ids, per_category=1) for _ in range(3)]
    seen: set[int] = set()
    while state(lab, runs[-1]) != "done":
        seen.add(sum(state(lab, r) == "running" for r in runs))
        await asyncio.sleep(0.001)
    assert seen <= {0, 1}
    assert [state(lab, r) for r in runs] == ["done"] * 3
