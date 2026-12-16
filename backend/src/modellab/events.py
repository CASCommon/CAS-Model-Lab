"""In-process event feed. The interface listens to it over one WebSocket."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

# High-volume events that may be dropped for a listener that has fallen behind. State changes never are.
_DROPPABLE = {"hardware.sample", "run.token"}
_SOFT_LIMIT = 2_000
_HARD_LIMIT = 10_000


class EventBus:
    def __init__(self) -> None:
        self._listeners: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def listeners(self) -> int:
        return len(self._listeners)

    def publish(self, kind: str, **data: Any) -> None:
        """Send an event to every listener. Call from the event loop thread."""
        event = {"type": kind, **data}
        for queue in list(self._listeners):
            if kind in _DROPPABLE and queue.qsize() > _SOFT_LIMIT:
                continue
            if queue.qsize() >= _HARD_LIMIT:
                # The listener is gone or stuck. Dropping it makes the client reconnect and reload state,
                # which is safer than letting it show a partial picture.
                self._listeners.discard(queue)
                continue
            queue.put_nowait(event)

    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._listeners.add(queue)
        try:
            yield queue
        finally:
            self._listeners.discard(queue)

    def is_listening(self, queue: asyncio.Queue[dict[str, Any]]) -> bool:
        return queue in self._listeners
