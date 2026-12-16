"""Loads one model at a time and decides who may use it.

The playground, the comparison and the benchmark share the GPU. The last two reserve it: they unload whatever
the playground had open, and the playground is refused until they have finished.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psutil

from ..events import EventBus
from ..hardware import Hardware, HardwareMonitor, card_index
from ..models.library import Library
from ..paths import AppPaths
from ..pytorch import TorchSupport
from ..runtimes import LlamaRuntime
from .base import Completion, Engine, EngineError, LoadOptions, LoadReport, LoadStopped, Request
from .llama_cpp import LlamaCppEngine
from .remote import OllamaEngine, OpenAIEngine
from .transformers_engine import TransformersEngine

log = logging.getLogger(__name__)

Owner = Literal["playground", "benchmark", "comparison"]


class EngineBusy(EngineError):
    """Something else is using the engine."""


BUSY = {
    "benchmark": "A benchmark is using the GPU. Pause it, or wait until it has finished.",
    "comparison": "A comparison is using the GPU. Stop it, or wait until it has finished.",
}


@dataclass
class Loaded:
    model: dict[str, Any]
    engine: Engine
    options: LoadOptions
    report: LoadReport
    owner: Owner
    loaded_at: float


class InferenceManager:
    def __init__(
        self,
        library: Library,
        hardware: Hardware,
        monitor: HardwareMonitor,
        runtime: LlamaRuntime,
        pytorch: TorchSupport,
        paths: AppPaths,
        events: EventBus,
    ):
        self._library = library
        self._hardware = hardware
        self._monitor = monitor
        self._runtime = runtime
        self._pytorch = pytorch
        self._logs = paths.logs
        self._events = events
        self._lock = asyncio.Lock()
        self._cancel: asyncio.Event | None = None
        self._loading: asyncio.Task[LoadReport] | None = None
        self._reserved = asyncio.Lock()
        self._busy_with: Owner | None = None
        self._hidden = False  # a blind comparison must not show which model is loaded
        self.current: Loaded | None = None
        self.state: Literal["empty", "loading", "ready", "answering"] = "empty"
        self._loading_name: str | None = None

    # -- status -------------------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        current = None if self._hidden else self.current
        return {
            "state": self.state,
            "busy_with": self._busy_with,
            "hidden": self._hidden,
            "loading": None if self._hidden else self._loading_name,
            "model": {
                k: current.model[k] for k in ("id", "name", "quantization", "variant", "has_chat_template")
            }
            if current
            else None,
            "report": current.report.as_dict() if current else None,
        }

    def _set_state(self, state: str, loading: str | None = None) -> None:
        self.state = state  # type: ignore[assignment]
        self._loading_name = loading
        self._events.publish("engine.changed", status=self.status())

    # -- who may use it -----------------------------------------------------------------------------

    async def reserve(self, owner: Owner, hidden: bool = False) -> None:
        """Take the engine for a longer job. Waits for another job that has it."""
        await self._reserved.acquire()
        self._busy_with, self._hidden = owner, hidden
        self.cancel()
        async with self._lock:
            await self._unload()

    async def release(self) -> None:
        async with self._lock:
            await self._unload()
        self._busy_with, self._hidden = None, False
        self._reserved.release()
        self._set_state("empty")

    def _check_owner(self, owner: Owner) -> None:
        if self._busy_with is not None and owner != self._busy_with:
            raise EngineBusy(BUSY[self._busy_with])

    # -- loading ------------------------------------------------------------------------------------

    async def load(self, model_id: str, wanted: LoadOptions, owner: Owner = "playground") -> Loaded:
        self._check_owner(owner)
        async with self._lock:
            self._check_owner(owner)
            model = self._library.get(model_id)
            if model is None:
                raise EngineError("This model is no longer in the library.")
            options = self._resolve(model, wanted)
            engine = self._engine_for(model)
            card = card_index(options.device) if model["format"] != "remote" else None
            self._set_state("loading", model["name"])
            # In a task of its own, because `cancel` has to be able to stop it: reading a large model from a
            # network drive can take minutes.
            self._loading = asyncio.create_task(self._replace(engine, options, card))
            try:
                report = await self._loading
            except BaseException as exc:
                self._set_state("empty")
                if isinstance(exc, asyncio.CancelledError) and not asyncio.current_task().cancelling():  # type: ignore[union-attr]
                    raise LoadStopped("Loading was stopped.") from None
                raise
            finally:
                self._loading = None
            rss = engine_rss(engine)
            if rss is not None:
                report.memory["process_ram"] = rss
            self.current = Loaded(model, engine, options, report, owner, time.time())
            self._set_state("ready")
            return self.current

    async def _replace(self, engine: Engine, options: LoadOptions, card: int | None) -> LoadReport:
        """Free the memory of the model before, load the next one and measure how much VRAM it took."""
        await self._unload()
        self._monitor.start_peak()
        before = self._hardware.nvml.vram_used(card)
        report = await engine.load(options)
        after = self._hardware.nvml.vram_used(card)
        if before is not None and after is not None:
            report.memory |= {"vram_before": before, "vram_after": after}
        return report

    def measure(self, loaded: Loaded) -> dict[str, Any]:
        """What the model took, with the highest readings since it began to load."""
        report = loaded.report
        memory = dict(report.memory)
        if loaded.model["format"] != "remote":
            peak = self._monitor.peak(card_index(report.settings.get("device")))
            memory |= {"vram_peak": peak["vram_used"], "ram_peak": peak["ram_used"]}
            rss = engine_rss(loaded.engine)
            if rss is not None:
                memory["process_ram"] = max(rss, memory.get("process_ram") or 0)
        return memory

    async def unload(self, owner: Owner = "playground") -> None:
        self._check_owner(owner)
        self.cancel()
        async with self._lock:
            await self._unload()
            self._set_state("empty")

    async def _unload(self) -> None:
        current, self.current = self.current, None
        if current is not None:
            try:
                await current.engine.unload()
            except (EngineError, OSError):  # it was already gone
                log.exception("Unloading %s failed", current.model["name"])

    async def shutdown(self) -> None:
        self.cancel()
        await self._unload()

    def _resolve(self, model: dict[str, Any], wanted: LoadOptions) -> LoadOptions:
        """Fill in what the user left open from this computer's recommendation."""
        snapshot = self._hardware.snapshot()
        advice = snapshot["advice"]
        options = LoadOptions(**vars(wanted))
        if model["context_length"]:
            options.context = min(options.context, model["context_length"])
        options.threads = options.threads or advice["threads"]
        if model["format"] == "safetensors":
            gpu = next((g for g in snapshot["gpus"] if f"cuda:{g['index']}" == advice["device"]), None)
            options.device = options.device or (advice["device"] if gpu and gpu["torch_supported"] else "cpu")
            if options.dtype is None:
                if options.device != "cpu":
                    options.dtype = advice["dtype"]
                else:  # 32-bit is faster on most processors, but takes twice the memory
                    fits = (model["param_count"] or 0) * 4 < snapshot["ram_total"] * 0.6
                    options.dtype = "float32" if fits else "bfloat16"
        elif options.device is None:
            options.device = advice["device"]
        return options

    def missing(self, model: dict[str, Any]) -> str | None:
        """What has to be installed before this model can run, or None."""
        if model["format"] == "gguf" and self._runtime.find() is None:
            return "llama.cpp isn't installed yet. Install it in Settings to run GGUF models."
        if model["format"] == "safetensors" and not self._pytorch.versions()["torch"]:
            return (
                "Hugging Face weights need PyTorch. Install it in Settings, or use the GGUF version of "
                "this model."
            )
        return None

    def _engine_for(self, model: dict[str, Any]) -> Engine:
        if problem := self.missing(model):
            raise EngineError(problem)
        if model["format"] == "gguf":
            server, _ = self._runtime.find()  # type: ignore[misc]
            return LlamaCppEngine(Path(model["location"]), server, self._runtime.version(server), self._logs)
        if model["format"] == "safetensors":
            return TransformersEngine(Path(model["location"]), self._logs, self._pytorch.site)
        endpoint = self._library.endpoint(model["endpoint_id"])
        if endpoint is None:
            raise EngineError("The server this model belongs to was removed.")
        if endpoint["external"] and not endpoint["external_ok"]:
            raise EngineError(
                f"{endpoint['name']} is outside your network. "
                "Allow sending prompts there in the model library first."
            )
        engine = OllamaEngine if endpoint["kind"] == "ollama" else OpenAIEngine
        return engine(
            endpoint["kind"],
            endpoint["base_url"],
            model["location"],
            self._library.endpoint_key(endpoint["id"]),
            endpoint["external"],
        )

    # -- answering ----------------------------------------------------------------------------------

    async def generate(
        self, request: Request, owner: Owner = "playground"
    ) -> AsyncIterator[str | Completion]:
        self._check_owner(owner)
        if self._lock.locked() and owner == "playground":
            raise EngineBusy("The model is still busy. Stop the current answer first.")
        async with self._lock:
            if self.current is None:
                raise EngineError("Load a model first.")
            engine = self.current.engine
            if not engine.alive():
                await self._unload()
                self._set_state("empty")
                raise EngineError("The model stopped running. Load it again.")
            cancel = self._cancel = asyncio.Event()
            self._set_state("answering")
            try:
                # Close explicitly: an abandoned generator would keep this lock until it is collected.
                async with aclosing(engine.generate(request, cancel)) as stream:
                    async for piece in stream:
                        yield piece
            finally:
                self._cancel = None
                self._set_state("ready" if self.current else "empty")

    async def render(self, messages: list[dict[str, str]]) -> str | None:
        async with self._lock:
            if self.current is None:
                raise EngineError("Load a model first.")
            return await self.current.engine.render(messages)

    def cancel(self) -> None:
        """Stop whatever the engine is doing: an answer, or a model that is still loading."""
        if self._cancel is not None:
            self._cancel.set()
        if self._loading is not None:
            self._loading.cancel()


def memory_used(memory: dict[str, Any]) -> int | None:
    """The model's own memory: on the graphics card if it runs there, or else in the system's memory."""
    return memory.get("gpu_allocated") or memory.get("torch_allocated") or memory.get("process_ram")


def engine_rss(engine: Engine) -> int | None:
    """System memory held by an engine's process and its children."""
    process = getattr(engine, "_process", None)
    if process is None:
        return None
    try:
        root = psutil.Process(process.pid)
        return sum(p.memory_info().rss for p in (root, *root.children(recursive=True)))
    except psutil.Error:
        return None
