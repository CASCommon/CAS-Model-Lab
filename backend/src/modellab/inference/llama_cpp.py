"""GGUF inference through a private llama-server process.

The server listens on 127.0.0.1 with a random key, runs without its web interface or tools, and is
stopped when the model is unloaded, which returns all of its VRAM.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx

from .. import net, procs
from .base import (
    VC_RUNTIME_HINT,
    Completion,
    Engine,
    EngineError,
    LoadOptions,
    LoadReport,
    Request,
    answer_lines,
    next_or_cancel,
)

_LOAD_TIMEOUT = 900  # a large model on a network drive can take minutes


class LlamaCppEngine(Engine):
    name = "llama.cpp"

    def __init__(self, model_path: Path, server: Path, version: str | None, log_dir: Path):
        self._model = model_path
        self._server = server
        self._version = version
        self._log_path = log_dir / f"llama-server-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.log"
        self._process: subprocess.Popen | None = None
        self._http: httpx.AsyncClient | None = None

    async def load(self, options: LoadOptions) -> LoadReport:
        if not self._model.exists():
            raise EngineError(f"The model file is not there any more: {self._model}")
        started = time.perf_counter()
        port, key = procs.free_port(), secrets.token_urlsafe(24)
        args = [
            str(self._server),
            "--model", str(self._model),
            "--alias", "model",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--ctx-size", str(options.context),
            "--parallel", "1",
            "--no-webui",
            "--no-slots",
            "--offline",
            "--log-verbosity", "4",  # the level that reports layer placement and buffer sizes
        ]  # fmt: skip
        on_cpu = options.device == "cpu" or options.gpu_layers == 0
        if on_cpu:
            args += ["--gpu-layers", "0"]
        elif options.gpu_layers is not None:
            args += ["--gpu-layers", str(options.gpu_layers)]
        if options.threads:
            args += ["--threads", str(options.threads)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
        env["LLAMA_API_KEY"] = key  # through the environment, so it does not show up in process lists
        # llama-server keeps up to 8 GB of earlier prompts in memory for reuse. Answers here never reuse
        # anything, so that would only cost time and inflate the memory figures. Set through the environment
        # because older servers ignore variables they don't know but refuse unknown arguments.
        env["LLAMA_ARG_CACHE_RAM"] = "0"
        env["LLAMA_ARG_CTX_CHECKPOINTS"] = "0"
        if on_cpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        elif options.device and options.device.startswith("cuda:"):
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = options.device.split(":")[1]

        self._http = net.local_client(
            base_url=f"http://127.0.0.1:{port}", headers={"Authorization": f"Bearer {key}"}
        )
        self._start(args, env)
        try:
            await self._wait_until_ready(started)
            props = await self._props()
        except BaseException:
            await self.unload()
            raise
        facts = read_log(self._log_text())
        device, notes = where_it_runs(facts, "cpu" if on_cpu else options.device or "auto")
        context = (props.get("default_generation_settings") or {}).get("n_ctx") or options.context
        if context < options.context:
            notes.append(f"The context was reduced to {context:,} tokens to fit in memory.")
        return LoadReport(
            engine=self.name,
            version=self._version,
            load_ms=(time.perf_counter() - started) * 1000,
            settings={
                "context": context,
                "device": device,
                "gpu_layers": 0 if device == "cpu" else facts.get("layers_on_gpu"),
                "total_layers": facts.get("layers_total"),
                "threads": options.threads,
                "build": props.get("build_info"),
            },
            memory=facts.get("buffers", {}),
            notes=notes,
        )

    def _start(self, args: list[str], env: dict[str, str]) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log_path, "wb") as log:
            self._process = procs.spawn(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env)

    async def _wait_until_ready(self, started: float) -> None:
        assert self._http is not None and self._process is not None
        while True:
            if self._process.poll() is not None:
                raise EngineError(explain_failure(self._log_text(), self._process.returncode))
            try:
                if (await self._http.get("/health", timeout=5)).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            if time.perf_counter() - started > _LOAD_TIMEOUT:
                raise EngineError(f"The model did not finish loading within {_LOAD_TIMEOUT // 60} minutes.")
            await asyncio.sleep(0.15)

    async def _props(self) -> dict[str, Any]:
        assert self._http is not None
        try:
            response = await self._http.get("/props", timeout=10)
            return response.json() if response.status_code == 200 else {}
        except (httpx.HTTPError, json.JSONDecodeError):
            return {}

    async def generate(self, request: Request, cancel: asyncio.Event) -> AsyncIterator[str | Completion]:
        assert self._http is not None
        prompt = request.prompt
        if request.mode == "chat":
            prompt = await self.render(request.messages) or ""
        o = request.options
        body = {
            "prompt": prompt,
            "stream": True,
            # Each answer is computed from scratch. Reusing the previous prompt would make results depend on
            # question order and would inflate prompt speed.
            "cache_prompt": False,
            "n_predict": o.max_tokens,
            "temperature": o.temperature,
            "top_p": o.top_p,
            "top_k": o.top_k,
            "min_p": o.min_p,
            "repeat_penalty": o.repeat_penalty,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "seed": o.seed,
            "stop": o.stop,
        }
        text: list[str] = []
        final: dict[str, Any] | None = None
        started = time.perf_counter()
        first: float | None = None
        answer = answer_lines(self._http, "/completion", body, lambda _, content: _server_error(content))
        try:
            async with aclosing(answer) as lines:
                while (line := await next_or_cancel(lines, cancel, self.alive)) is not None:
                    if not line.startswith("data: "):
                        if line.startswith("error: "):
                            raise EngineError(_server_error(line[7:].encode()))
                        continue
                    event = json.loads(line[6:])
                    if "error" in event:
                        raise EngineError(_server_error(line[6:].encode()))
                    if event.get("content"):
                        first = first or time.perf_counter()
                        text.append(event["content"])
                        yield event["content"]
                    if event.get("stop"):
                        final = event
                        break
        except (httpx.TransportError, ConnectionError) as exc:
            if not self.alive():
                reason = explain_failure(self._log_text(), self._process.returncode, "finish this answer")
                raise EngineError(reason) from exc
            raise EngineError("The connection to llama.cpp was lost while it was answering.") from exc
        yield _completion("".join(text), final, started, first, cancel.is_set())

    async def render(self, messages: list[dict[str, str]]) -> str | None:
        assert self._http is not None
        response = await self._http.post("/apply-template", json={"messages": messages}, timeout=30)
        if response.status_code != 200:
            raise EngineError(_server_error(response.content))
        return response.json()["prompt"]

    async def unload(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._process is not None:
            await asyncio.to_thread(procs.stop, self._process)
            self._process = None

    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _log_text(self) -> str:
        try:
            return self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""


def _completion(
    text: str, final: dict[str, Any] | None, started: float, first: float | None, cancelled: bool
) -> Completion:
    total = (time.perf_counter() - started) * 1000
    ttft = (first - started) * 1000 if first else None
    if final is None:
        if not cancelled:
            raise EngineError("llama.cpp stopped answering before it finished.")
        return Completion(text=text, finish="cancelled", ttft_ms=ttft, total_ms=total)
    timings = final.get("timings") or {}
    produced = timings.get("predicted_n", final.get("tokens_predicted"))
    return Completion(
        text=text,
        finish="length" if final.get("stop_type") == "limit" else "stop",
        prompt_tokens=timings.get("prompt_n", final.get("tokens_evaluated")),
        completion_tokens=produced,
        ttft_ms=ttft,
        prompt_tps=timings.get("prompt_per_second"),
        # One token has no interval to measure, and llama.cpp then reports a meaningless huge number.
        gen_tps=timings.get("predicted_per_second") if (produced or 0) > 1 else None,
        total_ms=total,
        timing="engine",
    )


def _server_error(raw: bytes) -> str:
    try:
        error = json.loads(raw).get("error")
        message = error.get("message") if isinstance(error, dict) else error
    except (json.JSONDecodeError, AttributeError):
        message = raw.decode("utf-8", "replace")[:300]
    if message and "exceed" in message and "context" in message:
        return (
            "The prompt is longer than the context length this model was loaded with. "
            "Load it with more context."
        )
    return f"llama.cpp reported a problem: {message or 'no details given'}"


def read_log(text: str) -> dict[str, Any]:
    """Pick out what llama.cpp says about layer placement and buffer sizes."""
    facts: dict[str, Any] = {}
    offload = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", text)
    if offload:
        facts["layers_on_gpu"], facts["layers_total"] = map(int, offload[-1])
    buffers: dict[str, int] = {}
    for device, size in re.findall(
        r"(\S+)\s+(?:model|KV|RS|compute|output) buffer size\s*=\s*([\d.]+) MiB", text
    ):
        buffers[device] = buffers.get(device, 0) + int(float(size) * 1024**2)
    if buffers:
        facts["buffers"] = {
            "gpu_allocated": sum(v for k, v in buffers.items() if _is_gpu(k)),
            "system_allocated": sum(v for k, v in buffers.items() if not _is_gpu(k)),
        }
    return facts


def where_it_runs(facts: dict[str, Any], wanted: str) -> tuple[str, list[str]]:
    """The device that really holds the model, and what the user should know about it.

    When CUDA can't start, llama.cpp silently uses the processor, and its log still claims that every layer
    was offloaded. Only the buffers tell the truth. Such a run must never pass for one on the graphics card.
    """
    if wanted == "cpu":
        return "cpu", []
    if "buffers" in facts and not facts["buffers"]["gpu_allocated"]:
        return "cpu", [
            "llama.cpp can't use the graphics card, so the model runs on the processor. Check the graphics "
            "driver, and in Settings whether the recommended llama.cpp is installed."
        ]
    on_gpu, total = facts.get("layers_on_gpu"), facts.get("layers_total")
    if total and on_gpu < total:
        return wanted, [f"{on_gpu} of {total} layers are on the GPU. The rest run on the processor."]
    return wanted, []


def _is_gpu(buffer: str) -> bool:
    # CUDA_Host and Vulkan_Host are system memory that the card can read directly.
    return bool(re.match(r"(CUDA|Vulkan|ROCm|SYCL|MTL|Metal)\d*", buffer)) and "Host" not in buffer


def explain_failure(log: str, code: int | None, doing: str = "load this model") -> str:
    """Turn the end of a llama.cpp log into one useful sentence."""
    if code == -9:  # Linux does this when memory is gone
        return (
            "The system ended llama.cpp, most likely because memory ran out. "
            "Use less context, fewer GPU layers or a smaller file."
        )
    arch = re.search(r"unknown model architecture: '([^']+)'", log)
    if arch:
        return (
            f"This version of llama.cpp doesn't support the {arch.group(1)} architecture yet. "
            "Update it in Settings."
        )
    if re.search(
        r"out of memory|failed to allocate|unable to allocate|insufficient memory|ErrorOutOfDeviceMemory",
        log,
        re.I,
    ):
        return (
            "There wasn't enough memory for this model. Use less context, fewer GPU layers or a smaller file."
        )
    if re.search(
        r"invalid magic|tensor .* out of bounds|file is (corrupted|truncated)|data is not within", log, re.I
    ):
        return "The model file is damaged or incomplete. Download it again."
    errors = [
        line
        for line in log.splitlines()
        if re.search(r"\berror\b|failed", line, re.I) and "warning" not in line.lower()
    ]
    detail = re.sub(r"^[\d.]+\s+[EWI]\s+", "", errors[-1]).strip() if errors else f"exit code {code}"
    if os.name == "nt" and (code or 0) & 0xFFFFFFFF in (0xC0000135, 0xC0000139, 0xC0000005):
        # A missing DLL, a DLL without a needed function, or a crash right at the start.
        return f"llama.cpp could not start. {VC_RUNTIME_HINT} If that doesn't help, reinstall it in Settings."
    return f"llama.cpp could not {doing}: {detail[:300]}"
