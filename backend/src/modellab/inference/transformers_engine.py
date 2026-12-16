"""The app's side of the Transformers worker process."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import subprocess
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from .. import procs
from .base import Completion, Engine, EngineError, LoadOptions, LoadReport, Request

_FIRST_IMPORT_TIMEOUT = 900


class TransformersEngine(Engine):
    name = "Transformers"

    def __init__(self, folder: Path, log_dir: Path, site: Path | None = None):
        self._folder = folder
        self._site = site  # where PyTorch is, if it isn't part of the app's own environment
        self._log_path = log_dir / f"transformers-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.log"
        self._process: subprocess.Popen | None = None
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._context = 4096
        self.last_memory: dict[str, Any] = {}

    async def load(self, options: LoadOptions) -> LoadReport:
        if not self._folder.is_dir():
            raise EngineError(f"The model folder is not there any more: {self._folder}")
        self._context = options.context
        self._start()
        loop = asyncio.get_running_loop()
        threading.Thread(target=self._listen, args=(loop, self._process), daemon=True).start()
        try:
            await self._expect("ready", timeout=120)
            self._send(type="load", path=str(self._folder), device=options.device, dtype=options.dtype)
            loaded = await self._expect("loaded", timeout=_FIRST_IMPORT_TIMEOUT)
        except BaseException:
            await self.unload()
            raise
        self.last_memory = loaded["memory"]
        versions = loaded["versions"]
        return LoadReport(
            engine=self.name,
            version=f"{versions['transformers']} with PyTorch {versions['torch']}",
            load_ms=loaded["load_ms"],
            settings={**loaded["settings"], "context": options.context},
            memory=loaded["memory"],
        )

    def _start(self) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log_path, "wb") as log:
            self._process = procs.spawn(
                procs.python("modellab.inference.transformers_worker", *site_arguments(self._site)),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
            )

    async def generate(self, request: Request, cancel: asyncio.Event) -> AsyncIterator[str | Completion]:
        self._send(
            type="generate",
            mode=request.mode,
            prompt=request.prompt,
            messages=request.messages,
            options=request.options.as_dict(),
            context=self._context,
        )
        stopper = asyncio.create_task(self._forward_cancel(cancel))
        text: list[str] = []
        finished = False
        try:
            while True:
                event = await self._next()
                if event["type"] == "token":
                    text.append(event["text"])
                    yield event["text"]
                elif event["type"] == "done":
                    finished = True
                    self.last_memory = event["memory"]
                    yield Completion(
                        text="".join(text),
                        finish=event["finish"],
                        prompt_tokens=event["prompt_tokens"],
                        completion_tokens=event["completion_tokens"],
                        ttft_ms=event["ttft_ms"],
                        prompt_tps=event["prompt_tps"],
                        gen_tps=event["gen_tps"],
                        total_ms=event["total_ms"],
                        timing="engine",
                    )
                    return
        except EngineError:
            finished = True
            raise
        finally:
            stopper.cancel()
            if not finished and self.alive():
                # The caller walked away mid-answer. Drain it so the next request starts clean.
                self._send(type="cancel")
                with contextlib.suppress(EngineError, TimeoutError):
                    async with asyncio.timeout(60):
                        while (await self._next())["type"] != "done":
                            pass

    async def render(self, messages: list[dict[str, str]]) -> str | None:
        self._send(type="render", messages=messages)
        return (await self._expect("rendered", timeout=60))["prompt"]

    async def unload(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        with contextlib.suppress(OSError):
            process.stdin.close()  # type: ignore[union-attr]
        try:
            await asyncio.to_thread(process.wait, 5)
        except subprocess.TimeoutExpired:
            await asyncio.to_thread(procs.stop, process)

    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    # -- pipe ---------------------------------------------------------------------------------------

    def _send(self, **command: Any) -> None:
        if not self.alive():
            raise EngineError(self._crash_message())
        try:
            self._process.stdin.write((json.dumps(command, ensure_ascii=False) + "\n").encode())  # type: ignore[union-attr]
            self._process.stdin.flush()  # type: ignore[union-attr]
        except OSError as exc:
            raise EngineError(self._crash_message()) from exc

    def _listen(self, loop: asyncio.AbstractEventLoop, process: subprocess.Popen) -> None:
        """Runs in a thread: hand each line from the worker to the event loop."""

        def deliver(event: dict[str, Any] | None) -> None:
            with contextlib.suppress(RuntimeError):  # the loop is closing
                loop.call_soon_threadsafe(self._events.put_nowait, event)

        for raw in process.stdout:  # type: ignore[union-attr]
            try:
                deliver(json.loads(raw))
            except json.JSONDecodeError:
                continue
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(5)  # so that its exit code is known when somebody asks why it ended
        deliver(None)

    async def _next(self) -> dict[str, Any]:
        event = await self._events.get()
        if event is None:
            raise EngineError(self._crash_message())
        if event["type"] == "error":
            raise EngineError(event["message"])
        return event

    async def _expect(self, kind: str, timeout: float) -> dict[str, Any]:
        try:
            async with asyncio.timeout(timeout):
                while (event := await self._next())["type"] != kind:
                    pass
                return event
        except TimeoutError as exc:
            raise EngineError(f"Transformers did not respond within {int(timeout // 60)} minutes.") from exc

    async def _forward_cancel(self, cancel: asyncio.Event) -> None:
        await cancel.wait()
        if self.alive():
            self._send(type="cancel")

    def _crash_message(self) -> str:
        try:
            log = self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log = ""
        return explain_crash(log, self._process.poll() if self._process else None)


def site_arguments(site: Path | None) -> list[str]:
    return ["--site", str(site)] if site else []


def explain_crash(log: str, code: int | None) -> str:
    """The worker ended without saying why. Its exit code and the end of its log may still tell."""
    if code == -9:  # Linux does this when memory is gone
        return (
            "The system ended the Transformers process, most likely because memory ran out. "
            "Close other programs, or use a smaller model or its GGUF version."
        )
    text = "The Transformers process stopped unexpectedly"
    if code:
        text += f" (exit code {code if abs(code) < 256 else f'{code:#x}'})"  # Windows uses large ones
    lines = log.strip().splitlines()
    return f"{text}. Last message: {lines[-1].strip()[:300]}" if lines else f"{text}."
