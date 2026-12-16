"""The interface every inference engine implements.

Adding an engine means writing one class with these five methods and returning it from
`InferenceManager._engine_for`.
The benchmark, the playground and the result store know nothing about specific engines.
"""

from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import httpx

# On Windows, llama.cpp and PyTorch need Microsoft's C++ runtime, at least as new as their compiler.
VC_RUNTIME_HINT = "Install the current Visual C++ Redistributable (x64) from Microsoft."

_ALIVE_SECONDS = 2.0

_NO_MEMORY = re.compile(
    r"(winerror|os error) 1455|not enough memory|insufficient memory|out of memory|cannot allocate memory"
    r"|bad_alloc|bad allocation",
    re.I,
)


def out_of_memory(text: str) -> bool:
    """Whether an error means that system memory ran out. Windows calls that a paging file that is too small,
    error 1455, and translates the words but not the number.
    """
    return bool(_NO_MEMORY.search(text))


class EngineError(RuntimeError):
    """A problem to show the user as it is."""


class LoadStopped(EngineError):
    """The user stopped a model while it was loading."""


@dataclass
class LoadOptions:
    context: int = 4096
    gpu_layers: int | None = None  # None lets the engine fit as much as it can
    device: str | None = None  # None uses the recommended device
    dtype: str | None = None
    threads: int | None = None


@dataclass
class GenerationOptions:
    """Defaults are neutral and greedy.

    Engines and model repositories ship their own sampling defaults, and they differ (llama-server and
    Ollama both apply some unless told otherwise). Every value here is always sent, so two models are never
    compared under different hidden settings.
    """

    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0  # 0 = off
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    seed: int = 0
    stop: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Request:
    mode: Literal["raw", "chat"]
    options: GenerationOptions
    prompt: str = ""  # raw mode: sent exactly as written
    messages: list[dict[str, str]] = field(default_factory=list)  # chat mode


@dataclass
class Completion:
    text: str
    finish: Literal["stop", "length", "cancelled"]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_ms: float | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None
    total_ms: float | None = None
    # "engine": the engine reported token counts and speeds. "client": Model Lab timed the stream.
    timing: Literal["engine", "client"] = "client"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadReport:
    engine: str
    version: str | None
    load_ms: float
    settings: dict[str, Any]
    memory: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Engine(ABC):
    """One loaded model."""

    name: str

    @abstractmethod
    async def load(self, options: LoadOptions) -> LoadReport: ...

    @abstractmethod
    def generate(self, request: Request, cancel: asyncio.Event) -> AsyncIterator[str | Completion]:
        """Yield text as it is produced, then exactly one Completion."""

    async def render(self, messages: list[dict[str, str]]) -> str | None:
        """The exact prompt a chat becomes, or None if the engine can't show it."""
        return None

    @abstractmethod
    async def unload(self) -> None: ...

    def alive(self) -> bool:
        return True


async def answer_lines(
    http: httpx.AsyncClient, path: str, body: dict[str, Any], refusal: Callable[[int, bytes], str]
) -> AsyncGenerator[str]:
    """Send a request to an engine and hand out the lines of its answer as they come.

    The request is part of this generator on purpose: some servers are silent until they have read the whole
    prompt, and `next_or_cancel` has to be able to stop that, too.
    """
    async with http.stream("POST", path, json=body) as response:
        if response.status_code != 200:
            raise EngineError(refusal(response.status_code, await response.aread()))
        async for line in response.aiter_lines():
            yield line


async def next_or_cancel(
    source: AsyncIterator[Any], cancel: asyncio.Event, alive: Callable[[], bool] = lambda: True
) -> Any:
    """Wait for the next item, but return None at once if the user cancels.

    `alive` is asked while nothing comes. A program that ends closes its connections, but a run over night
    must not depend on that.
    """
    step = asyncio.ensure_future(anext(source, None))
    waiter = asyncio.ensure_future(cancel.wait())
    try:
        while not (step.done() or waiter.done()):
            await asyncio.wait({step, waiter}, timeout=_ALIVE_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            if not (step.done() or waiter.done() or alive()):
                raise ConnectionError("The program ended without closing its connection.")
        return step.result() if step.done() else None
    finally:
        waiter.cancel()
        if not step.done():
            step.cancel()
            await asyncio.gather(step, return_exceptions=True)
