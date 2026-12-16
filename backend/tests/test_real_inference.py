"""Real models, real engines. Skipped unless the files are there.

Set MODELLAB_TEST_GGUF to a small instruction-tuned GGUF and MODELLAB_TEST_HF to a small safetensors folder.
SmolLM2-360M-Instruct (Q8_0) and SmolLM2-135M are good choices and need well under 1 GB together.
They run on the processor. With MODELLAB_TEST_DEVICE=cuda:0 they run on the graphics card, where the engines
take other paths. Do that before every release.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from pathlib import Path

import pytest
from conftest import until

from modellab.inference.base import Completion, EngineError, GenerationOptions, LoadOptions, Request
from modellab.inference.llama_cpp import LlamaCppEngine
from modellab.inference.remote import OpenAIEngine, list_models
from modellab.inference.transformers_engine import TransformersEngine

GGUF = os.environ.get("MODELLAB_TEST_GGUF")
FOLDER = os.environ.get("MODELLAB_TEST_HF")
SERVER = os.environ.get("MODELLAB_LLAMA_SERVER") or shutil.which("llama-server")
DEVICE = os.environ.get("MODELLAB_TEST_DEVICE", "cpu")
CAPITALS = "Q: What is the capital of France?\nA: Paris\n\nQ: What is the capital of Italy?\nA:"

ENGINES = [
    pytest.param("gguf", marks=pytest.mark.skipif(not (GGUF and SERVER), reason="no GGUF or llama-server")),
    pytest.param("hf", marks=pytest.mark.skipif(not FOLDER, reason="no safetensors folder")),
]


def new_engine(kind: str, logs: Path) -> LlamaCppEngine | TransformersEngine:
    if kind == "gguf":
        return LlamaCppEngine(Path(GGUF), Path(SERVER), None, logs)
    return TransformersEngine(Path(FOLDER), logs)


@pytest.fixture
async def loaded(request: pytest.FixtureRequest, tmp_path: Path):
    engine = new_engine(request.param, tmp_path)
    await engine.load(LoadOptions(context=1024, device=DEVICE, threads=2))
    yield engine
    await engine.unload()
    assert not engine.alive()


async def ask(engine, prompt: str, cancel_after: int | None = None, **options) -> Completion:
    cancel = asyncio.Event()
    pieces: list[str] = []
    done: Completion | None = None
    async for piece in engine.generate(Request("raw", GenerationOptions(**options), prompt=prompt), cancel):
        if isinstance(piece, Completion):
            done = piece
        else:
            pieces.append(piece)
            if cancel_after and len(pieces) >= cancel_after:
                cancel.set()
    assert done is not None
    assert done.text == "".join(pieces)
    return done


@pytest.mark.parametrize("loaded", ENGINES, indirect=True)
async def test_answers_stop_and_numbers(loaded):
    done = await ask(loaded, CAPITALS, max_tokens=12, stop=["\n"])
    assert done.text.strip().rstrip(".") == "Rome"
    assert done.finish == "stop"
    assert done.prompt_tokens > 15
    assert done.gen_tps > 0 and done.ttft_ms > 0


@pytest.mark.parametrize("loaded", ENGINES, indirect=True)
async def test_greedy_answers_repeat_exactly(loaded):
    first = await ask(loaded, "Once upon a time", max_tokens=16)
    await ask(loaded, CAPITALS, max_tokens=4)  # something else in between must not matter
    second = await ask(loaded, "Once upon a time", max_tokens=16)
    assert first.text == second.text
    assert first.finish == "length"
    assert first.completion_tokens == 16


@pytest.mark.parametrize("loaded", ENGINES, indirect=True)
async def test_seeded_sampling_repeats(loaded):
    options = {"max_tokens": 12, "temperature": 0.9, "top_p": 0.9}
    first = await ask(loaded, "Once upon a time", seed=7, **options)
    second = await ask(loaded, "Once upon a time", seed=7, **options)
    other = await ask(loaded, "Once upon a time", seed=8, **options)
    assert first.text == second.text != other.text


@pytest.mark.parametrize("loaded", ENGINES, indirect=True)
async def test_cancel_then_ask_again(loaded):
    stopped = await ask(loaded, "Once upon a time", max_tokens=400, cancel_after=3)
    assert stopped.finish == "cancelled"
    again = await ask(loaded, CAPITALS, max_tokens=6, stop=["\n"])
    assert "Rome" in again.text


@pytest.mark.parametrize("loaded", ENGINES, indirect=True)
async def test_an_engine_that_dies_while_answering(loaded):
    """What Linux does when memory runs out. The app has to survive it and say what happened."""
    request = Request("raw", GenerationOptions(max_tokens=500), prompt="Once upon a time")
    with pytest.raises(EngineError) as problem:
        async for _ in loaded.generate(request, asyncio.Event()):
            loaded._process.kill()
    expected = "could not finish|stopped unexpectedly" if os.name == "nt" else "memory ran out"
    assert re.search(expected, str(problem.value))
    assert not loaded.alive()


@pytest.mark.parametrize("loaded", ENGINES, indirect=True)
async def test_prompt_longer_than_the_context(loaded):
    with pytest.raises(EngineError, match="longer than the context"):
        await ask(loaded, "word " * 3000, max_tokens=4)


@pytest.mark.parametrize("kind", ENGINES)
async def test_stopping_while_it_loads_leaves_nothing_behind(kind: str, tmp_path: Path):
    engine = new_engine(kind, tmp_path)
    loading = asyncio.create_task(engine.load(LoadOptions(context=1024, device=DEVICE)))
    await until(engine.alive)
    process = engine._process
    loading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loading
    assert not engine.alive() and process.poll() is not None


@pytest.mark.skipif(not (GGUF and SERVER), reason="no GGUF or llama-server")
async def test_the_openai_api_gives_the_same_answers(tmp_path: Path):
    """llama-server also speaks the OpenAI API, so it can stand in for every server that does."""
    private = new_engine("gguf", tmp_path)
    await private.load(LoadOptions(context=1024, device=DEVICE, threads=2))
    address = str(private._http.base_url)
    key = private._http.headers["Authorization"].removeprefix("Bearer ")
    try:
        (offered,) = await list_models("llama_server", address, key, False)
        assert offered["param_count"] > 0 and offered["context_length"] > 0
        with pytest.raises(EngineError, match="refused the API key"):
            await list_models("llama_server", address, "wrong", False)
        remote = OpenAIEngine("llama_server", address, offered["location"], key, False)
        await remote.load(LoadOptions())
        for prompt, options in ((CAPITALS, {"stop": ["\n"]}), ("Once upon a time", {"max_tokens": 24})):
            here, there = await ask(private, prompt, **options), await ask(remote, prompt, **options)
            assert (here.text, here.finish) == (there.text, there.finish)
            assert (here.prompt_tokens, here.completion_tokens) == (
                there.prompt_tokens,
                there.completion_tokens,
            )
        await remote.unload()
    finally:
        await private.unload()


@pytest.mark.skipif(not FOLDER, reason="no safetensors folder")
async def test_sampling_defaults_of_a_repository_are_ignored(tmp_path: Path):
    """A generation_config.json with a heavy repetition penalty must not change a greedy answer."""
    altered = tmp_path / "altered"
    shutil.copytree(FOLDER, altered, copy_function=shutil.copyfile)
    config = altered / "generation_config.json"
    facts = json.loads(config.read_text()) if config.exists() else {}
    facts |= {"do_sample": True, "temperature": 1.8, "repetition_penalty": 3.0, "top_k": 3}
    config.write_text(json.dumps(facts))
    texts = []
    for folder in (Path(FOLDER), altered):
        engine = TransformersEngine(folder, tmp_path)
        await engine.load(LoadOptions(context=512, device=DEVICE))
        texts.append((await ask(engine, "The cat sat on the mat. The cat sat on the", max_tokens=12)).text)
        await engine.unload()
    assert texts[0] == texts[1]


@pytest.mark.skipif(not FOLDER, reason="no safetensors folder")
async def test_repository_code_does_not_run(tmp_path: Path):
    folder = tmp_path / "evil"
    shutil.copytree(FOLDER, folder, copy_function=shutil.copyfile)
    marker = tmp_path / "it-ran"
    (folder / "evil.py").write_text(f"open({str(marker)!r}, 'w').write('x')\nclass Evil: pass\n")
    config = json.loads((folder / "config.json").read_text())
    config |= {
        "model_type": "evil-model",
        "auto_map": {"AutoConfig": "evil.Evil", "AutoModelForCausalLM": "evil.Evil"},
    }
    (folder / "config.json").write_text(json.dumps(config))
    engine = TransformersEngine(folder, tmp_path)
    with pytest.raises(EngineError, match="never runs"):
        await engine.load(LoadOptions(context=512, device=DEVICE))
    assert not marker.exists()
    assert not engine.alive()
