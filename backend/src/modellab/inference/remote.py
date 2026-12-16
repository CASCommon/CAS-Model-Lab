"""Engines that are already running somewhere else: Ollama, LM Studio, llama.cpp servers and any
OpenAI-compatible address.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx

from .. import net
from .base import (
    Completion,
    Engine,
    EngineError,
    GenerationOptions,
    LoadOptions,
    LoadReport,
    Request,
    answer_lines,
    next_or_cancel,
)


class _RemoteEngine(Engine):
    def __init__(self, kind: str, base_url: str, model: str, key: str | None, external: bool):
        self._kind = kind
        self._base = base_url.rstrip("/")
        self._model = model
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = net.endpoint_client(external, base_url=self._base, headers=headers)

    async def unload(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str) -> dict[str, Any] | None:
        try:
            response = await self._http.get(path, timeout=10)
            return response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, json.JSONDecodeError):
            return None

    async def _lines(self, path: str, body: dict[str, Any], cancel: asyncio.Event) -> AsyncIterator[str]:
        answer = answer_lines(self._http, path, body, lambda *reply: _explain(*reply, self._base))
        try:
            async with aclosing(answer) as lines:
                while (line := await next_or_cancel(lines, cancel)) is not None:
                    if line.strip():
                        yield line
        except httpx.ConnectError as exc:
            raise EngineError(f"Nothing answered at {self._base}. Check that the server is running.") from exc
        except httpx.TransportError as exc:
            raise EngineError(f"The connection to {self._base} was lost while it was answering.") from exc

    def _event(self, text: str) -> dict[str, Any]:
        try:
            event = json.loads(text)
        except json.JSONDecodeError:
            event = None
        if not isinstance(event, dict):
            raise EngineError(f"The server at {self._base} sent something that isn't an answer.")
        if event.get("error"):
            raise EngineError(_explain(200, text.encode(), self._base))
        return event


class _Reasoning:
    """Servers send the reasoning of a model apart from its answer. Put both into one text again, marked
    the way most models write it themselves, so that it isn't lost and looks the same with every engine.
    """

    def __init__(self) -> None:
        self._open = False

    def join(self, reasoning: str | None, answer: str | None) -> str:
        text = ""
        if reasoning:
            text += reasoning if self._open else f"<think>\n{reasoning}"
            self._open = True
        if answer:
            text += f"\n</think>\n\n{answer}" if self._open else answer
            self._open = False
        return text


class OpenAIEngine(_RemoteEngine):
    """/v1/completions for raw prompts and /v1/chat/completions for chats."""

    name = "OpenAI-compatible"

    async def load(self, options: LoadOptions) -> LoadReport:
        started = time.perf_counter()
        listing = await self._get("/v1/models")
        if listing is None:
            raise EngineError(
                f"Nothing usable answered at {self._base}/v1/models. Check the address and the key."
            )
        names = [m.get("id") for m in listing.get("data", [])]
        if self._model not in names:
            raise EngineError(f"The server no longer offers {self._model}.")
        notes = ["The server decides on context length and hardware, and may reuse earlier prompts."]
        if self._kind == "openai":
            notes.append(
                "It may also apply a repetition penalty or other settings of its own. The OpenAI API has no "
                "way to ask or to switch them off."
            )
        return LoadReport(
            engine=self.name,
            version=None,
            load_ms=(time.perf_counter() - started) * 1000,
            settings={"address": self._base, "context": None},
            notes=notes,
        )

    async def generate(self, request: Request, cancel: asyncio.Event) -> AsyncIterator[str | Completion]:
        o = request.options
        body: dict[str, Any] = {
            "model": self._model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": o.max_tokens,
            "temperature": o.temperature,
            "top_p": o.top_p,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "seed": o.seed,
            **self._beyond_the_api(o),
        }
        if o.stop:
            body["stop"] = o.stop[:4]  # the API allows four
        if request.mode == "chat":
            path, body["messages"] = "/v1/chat/completions", request.messages
        else:
            path, body["prompt"] = "/v1/completions", request.prompt

        text: list[str] = []
        reasoning = _Reasoning()
        usage: dict[str, Any] = {}
        finish: str | None = None
        started = time.perf_counter()
        first = last = None
        async with aclosing(self._lines(path, body, cancel)) as lines:
            async for line in lines:
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    finish = finish or "stop"
                    break
                event = self._event(payload)
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = choice.get("text") or reasoning.join(
                        delta.get("reasoning_content") or delta.get("reasoning"), delta.get("content")
                    )
                    if piece:
                        last = time.perf_counter()
                        first = first or last
                        text.append(piece)
                        yield piece
                    finish = choice.get("finish_reason") or finish
        yield _timed(
            text,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            finish,
            started,
            first,
            last,
            cancel,
        )

    def _beyond_the_api(self, o: GenerationOptions) -> dict[str, Any]:
        """Settings that OpenAI's API doesn't have.

        LM Studio and llama.cpp know them and fill in defaults of their own when they are missing, so these
        two are always told. Other servers may refuse what they don't know, so they only get changed values.
        """
        knows_them = self._kind in ("lmstudio", "llama_server")
        extra: dict[str, Any] = {}
        if o.repeat_penalty != 1.0 or knows_them:
            extra["repeat_penalty"] = o.repeat_penalty
        if o.temperature > 0:  # without sampling there is nothing to choose from
            extra |= {k: v for k, v in (("top_k", o.top_k), ("min_p", o.min_p)) if v or knows_them}
        if self._kind == "llama_server":
            extra["cache_prompt"] = False
        return extra


class OllamaEngine(_RemoteEngine):
    """Ollama's own API, which can skip the chat template and reports its writing speed."""

    name = "Ollama"

    async def load(self, options: LoadOptions) -> LoadReport:
        started = time.perf_counter()
        self._context = options.context
        version = await self._get("/api/version")
        if version is None:
            raise EngineError(f"Ollama did not answer at {self._base}. Start Ollama and try again.")
        try:
            response = await self._http.post(
                "/api/generate",
                json={"model": self._model, "keep_alive": "10m", "options": {"num_ctx": options.context}},
                timeout=900,
            )
        except httpx.HTTPError as exc:
            raise EngineError("Ollama stopped answering while loading the model.") from exc
        if response.status_code != 200:
            raise EngineError(_explain(response.status_code, response.content, self._base))
        running = await self._get("/api/ps") or {}
        row = next((m for m in running.get("models", []) if m.get("name") == self._model), {})
        return LoadReport(
            engine=self.name,
            version=version.get("version"),
            load_ms=(time.perf_counter() - started) * 1000,
            settings={"address": self._base, "context": row.get("context_length") or options.context},
            # Its size_vram is left out: Ollama 0.40 reports a value even on computers without a GPU.
            notes=[
                "Ollama reuses parts of earlier prompts. That shortens its time to the first token, and its "
                "reading speed can't be measured."
            ],
        )

    async def generate(self, request: Request, cancel: asyncio.Event) -> AsyncIterator[str | Completion]:
        o = request.options
        body: dict[str, Any] = {
            "model": self._model,
            "stream": True,
            "keep_alive": "10m",
            "options": {
                "num_ctx": self._context,
                "num_predict": o.max_tokens,
                "temperature": o.temperature,
                "top_p": o.top_p,
                "top_k": o.top_k,
                "min_p": o.min_p,
                "repeat_penalty": o.repeat_penalty,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "seed": o.seed,
                "stop": o.stop,
            },
        }
        if request.mode == "chat":
            path, body["messages"] = "/api/chat", request.messages
        else:
            path, body["prompt"], body["raw"] = "/api/generate", request.prompt, True
        text: list[str] = []
        reasoning = _Reasoning()
        final: dict[str, Any] = {}
        started = time.perf_counter()
        first = last = None
        async with aclosing(self._lines(path, body, cancel)) as lines:
            async for line in lines:
                event = self._event(line)
                message = event.get("message") or {}
                piece = event.get("response") or reasoning.join(
                    message.get("thinking"), message.get("content")
                )
                if piece:
                    last = time.perf_counter()
                    first = first or last
                    text.append(piece)
                    yield piece
                if event.get("done"):
                    final = event
                    break
        done = _timed(
            text,
            final.get("prompt_eval_count"),
            final.get("eval_count"),
            final.get("done_reason"),
            started,
            first,
            last,
            cancel,
        )
        if final.get("eval_duration") and (final.get("eval_count") or 0) > 1:
            done.gen_tps = final["eval_count"] / final["eval_duration"] * 1e9
            done.timing = "engine"
        yield done


def _timed(
    text: list[str],
    prompt_tokens: int | None,
    completion_tokens: int | None,
    finish: str | None,
    started: float,
    first: float | None,
    last: float | None,
    cancel: asyncio.Event,
) -> Completion:
    if finish is None and not cancel.is_set():
        raise EngineError("The server stopped answering before it finished.")
    speed = None
    if completion_tokens and completion_tokens > 1 and first and last and last > first:
        speed = (completion_tokens - 1) / (last - first)
    return Completion(
        text="".join(text),
        finish="cancelled" if cancel.is_set() else "length" if finish == "length" else "stop",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=(first - started) * 1000 if first else None,
        gen_tps=speed,
        total_ms=(time.perf_counter() - started) * 1000,
    )


def _explain(status: int, raw: bytes, address: str) -> str:
    try:
        error = json.loads(raw).get("error")
        detail = error.get("message") if isinstance(error, dict) else error
    except (json.JSONDecodeError, AttributeError):
        detail = None
    if status in (401, 403):
        return f"The server at {address} refused the API key."
    if status == 404:
        text = f"The server at {address} doesn't offer this model or this kind of request."
        return f"{text} {detail}" if detail else text
    return f"The server at {address} answered with a problem: {detail or f'error {status}'}"[:400]


# -- listing ------------------------------------------------------------------------------------------


async def list_models(kind: str, base_url: str, key: str | None, external: bool) -> list[dict[str, Any]]:
    """Ask a server which models it offers, with as much metadata as its API gives."""
    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with net.endpoint_client(external, base_url=base, headers=headers) as http:
        try:
            if kind == "ollama":
                return await _ollama_models(http)
            if kind == "lmstudio":
                rows = await _json(http, "/api/v0/models")
                if rows is not None:
                    return [_lmstudio_row(m) for m in rows.get("data", []) if m.get("type") in ("llm", "vlm")]
            rows = await _json(http, "/v1/models")
        except httpx.ConnectError as exc:
            raise EngineError(
                f"Nothing answered at {base}. Check the address and that the server is running."
            ) from exc
        except httpx.HTTPError as exc:
            raise EngineError(
                f"The server at {base} did not answer properly ({type(exc).__name__})."
            ) from exc
    if rows is None:
        raise EngineError(f"{base} doesn't look like an OpenAI-compatible server.")
    return [
        {"location": m["id"], "name": m["id"], **_llama_meta(m.get("meta"))}
        for m in rows.get("data", [])
        if m.get("id")
    ]


async def _json(http: httpx.AsyncClient, path: str) -> dict[str, Any] | None:
    response = await http.get(path, timeout=10)
    if response.status_code in (401, 403):
        raise EngineError(f"The server at {str(http.base_url).rstrip('/')} refused the API key.")
    if response.status_code != 200:
        return None
    try:
        data = response.json()
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


async def _ollama_models(http: httpx.AsyncClient) -> list[dict[str, Any]]:
    tags = await _json(http, "/api/tags")
    if tags is None:
        raise EngineError(f"{str(http.base_url).rstrip('/')} doesn't look like Ollama.")
    out = []
    for model in tags.get("models", []):
        details = model.get("details") or {}
        row: dict[str, Any] = {
            "location": model["name"],
            "name": model["name"],
            "size_bytes": model.get("size"),
            "quantization": details.get("quantization_level"),
            "architecture": details.get("family"),
            "revision": (model.get("digest") or "")[:12] or None,
        }
        response = await http.post("/api/show", json={"model": model["name"]}, timeout=15)
        if response.status_code == 200:
            info = response.json().get("model_info") or {}
            family = info.get("general.architecture") or ""
            row |= {
                "param_count": info.get("general.parameter_count"),
                "context_length": info.get(f"{family}.context_length"),
                "license": info.get("general.license"),
                "architecture": family or row["architecture"],
            }
        out.append(row)
    return out


def _lmstudio_row(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "location": model["id"],
        "name": model["id"],
        "architecture": model.get("arch"),
        "quantization": model.get("quantization"),
        "context_length": model.get("max_context_length"),
    }


def _llama_meta(meta: Any) -> dict[str, Any]:
    """llama-server adds these to its model list."""
    if not isinstance(meta, dict):
        return {}
    return {
        "param_count": meta.get("n_params"),
        "context_length": meta.get("n_ctx_train"),
        "size_bytes": meta.get("size"),
    }
