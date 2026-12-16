"""Shared test helpers: tiny model files built by hand, and a stand-in engine.

The stand-in engine only exists in the tests. Nothing like it ships with the app.
"""

from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from modellab.inference import manager as manager_module
from modellab.inference.base import Completion, Engine, EngineError, LoadOptions, LoadReport, Request
from modellab.paths import AppPaths
from modellab.services import Services


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    """`tensors` maps a name to (dtype, shape, byte count)."""
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape, size) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def hf_folder(path: Path, **config) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    facts = {
        "architectures": ["LlamaForCausalLM"],
        "max_position_embeddings": 4096,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "hidden_size": 64,
        "vocab_size": 100,
    }
    (path / "config.json").write_text(json.dumps({**facts, **config}))
    (path / "tokenizer.json").write_text("{}")
    write_safetensors(path / "model.safetensors", {"w": ("BF16", [10, 10], 200)})
    return path


def gguf_value(value: Any) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + gguf_text(value)
    if isinstance(value, list) and value and isinstance(value[0], str):
        return struct.pack("<IIQ", 9, 8, len(value)) + b"".join(gguf_text(v) for v in value)
    if isinstance(value, list):
        return struct.pack("<IIQ", 9, 4, len(value)) + b"".join(struct.pack("<I", v) for v in value)
    raise TypeError(value)


def gguf_text(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(
    path: Path, metadata: dict[str, Any], tensors: list[tuple[str, list[int], int, int]] | None = None
) -> None:
    """`tensors` holds (name, shape, type id, byte count) in file order."""
    tensors = tensors if tensors is not None else [("token_embd.weight", [8, 4], 0, 128)]
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += gguf_text(key) + gguf_value(value)
    offset = 0
    for name, shape, type_id, size in tensors:
        out += gguf_text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        out += struct.pack("<IQ", type_id, offset)
        offset += -(-size // 32) * 32
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + b"\0" * offset)


LLAMA_FACTS = {
    "general.architecture": "llama",
    "general.name": "Tiny Test",
    "general.file_type": 15,
    "general.license": "apache-2.0",
    "llama.context_length": 8192,
    "llama.block_count": 2,
    "llama.embedding_length": 64,
    "llama.attention.head_count": 4,
    "llama.attention.head_count_kv": 2,
    "tokenizer.ggml.model": "gpt2",
    "tokenizer.ggml.tokens": ["a", "b", "c"],
}


@pytest.fixture
def gguf_file(tmp_path: Path) -> Path:
    path = tmp_path / "models" / "Tiny-Test-Base.Q4_K_M.gguf"
    path.parent.mkdir(exist_ok=True)
    write_gguf(path, LLAMA_FACTS)
    return path


class ScriptedEngine(Engine):
    """Answers from a function of the prompt, so tests decide what a model says."""

    name = "scripted"
    answer: Callable[[str], str] = staticmethod(lambda prompt: "42")
    delay = 0.0
    load_delay = 0.0
    load_error: str | None = None
    instances: list[ScriptedEngine] = []

    def __init__(self) -> None:
        self.is_alive = False
        self.prompts: list[str] = []
        ScriptedEngine.instances.append(self)

    async def load(self, options: LoadOptions) -> LoadReport:
        await asyncio.sleep(type(self).load_delay)
        if type(self).load_error:
            raise EngineError(type(self).load_error)
        self.is_alive = True
        return LoadReport("scripted", "1", 5.0, {"context": options.context, "device": "cpu"})

    async def generate(self, request: Request, cancel: asyncio.Event) -> AsyncIterator[str | Completion]:
        self.prompts.append(request.prompt)
        text = type(self).answer(request.prompt)
        for piece in text:
            if type(self).delay:
                await asyncio.sleep(type(self).delay)
            if cancel.is_set():
                yield Completion(text="", finish="cancelled")
                return
            yield piece
        yield Completion(
            text=text,
            finish="stop",
            prompt_tokens=10,
            completion_tokens=len(text),
            ttft_ms=1.0,
            prompt_tps=100.0,
            gen_tps=50.0,
            total_ms=2.0,
        )

    async def unload(self) -> None:
        self.is_alive = False

    def alive(self) -> bool:
        return self.is_alive


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> type[ScriptedEngine]:
    monkeypatch.setattr(ScriptedEngine, "answer", staticmethod(lambda prompt: "42"))
    monkeypatch.setattr(ScriptedEngine, "delay", 0.0)
    monkeypatch.setattr(ScriptedEngine, "load_delay", 0.0)
    monkeypatch.setattr(ScriptedEngine, "load_error", None)
    monkeypatch.setattr(ScriptedEngine, "instances", [])
    monkeypatch.setattr(manager_module.InferenceManager, "missing", lambda self, model: None)
    monkeypatch.setattr(manager_module.InferenceManager, "_engine_for", lambda self, model: ScriptedEngine())
    return ScriptedEngine


@pytest_asyncio.fixture
async def lab(tmp_path: Path) -> AsyncIterator[Services]:
    services = Services(AppPaths(tmp_path / "data"))
    await services.start()
    yield services
    await services.stop()


async def until(condition: Callable[[], Any], timeout: float = 10.0) -> Any:
    """Wait until something is true."""
    for _ in range(int(timeout / 0.01)):
        if value := condition():
            return value
        await asyncio.sleep(0.01)
    raise TimeoutError("the condition never became true")
