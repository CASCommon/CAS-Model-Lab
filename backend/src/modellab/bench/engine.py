"""Run benchmarks: one queue, one model at a time, every answer saved the moment it is finished.

Because each answer is committed before the next question starts, pausing, a crash and a power cut are
all the same case: the run continues with the first question that has no saved answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import aclosing
from typing import Any

from .. import __version__
from ..db import Database, new_id, now
from ..events import EventBus
from ..hardware import Hardware
from ..inference.base import Completion, EngineError, GenerationOptions, LoadOptions, Request
from ..inference.manager import InferenceManager
from ..models.library import Library, facts_of
from . import pack as packs
from .grade import GRADER_RULES, describe, grade
from .store import PackStore

log = logging.getLogger(__name__)

_MAX_CONSECUTIVE_ERRORS = 3
_TOKEN_INTERVAL = 0.05


class RunError(ValueError):
    """A problem to show the user as it is."""


class _Interrupt(Exception):
    """The user paused or cancelled the run."""


class BenchEngine:
    def __init__(
        self,
        db: Database,
        store: PackStore,
        library: Library,
        manager: InferenceManager,
        hardware: Hardware,
        events: EventBus,
    ):
        self._db = db
        self._store = store
        self._library = library
        self._manager = manager
        self._hardware = hardware
        self._events = events
        self._wake = asyncio.Event()
        self._active: str | None = None
        self._stop_as: str | None = None  # "paused" or "cancelled" once the user asked for it
        self.live: dict[str, Any] | None = None  # what the live view shows
        self._recover()

    # -- startup ------------------------------------------------------------------------------------

    def _recover(self) -> None:
        """A run that is still marked active belongs to a session that ended without finishing it."""
        with self._db.transaction():
            self._db.execute("UPDATE runs SET state = 'interrupted' WHERE state IN ('running', 'queued')")
            self._db.execute("UPDATE run_models SET state = 'waiting' WHERE state = 'running'")

    # -- controls -----------------------------------------------------------------------------------

    def create(
        self,
        *,
        pack_sha256: str,
        model_ids: list[str],
        name: str = "",
        context: int = 4096,
        per_category: int | None = None,
    ) -> str:
        pack = self._store.get(pack_sha256)
        if not 1 <= len(model_ids) <= 20 or len(set(model_ids)) != len(model_ids):
            raise RunError("Choose between 1 and 20 different models.")
        models = [self._library.get(m) for m in model_ids]
        if None in models:
            raise RunError("One of the chosen models is no longer in the library.")
        for model in models:
            if problem := self._manager.missing(model):  # type: ignore[arg-type]
                raise RunError(f"{model['name']} can't run yet. {problem}")  # type: ignore[index]
        items = packs.select(pack, per_category)
        run_id = new_id("run")
        settings = {
            "context": context,
            "per_category": per_category,
            "question_count": len(items),
            "mode": "raw",
            "temperature": 0.0,
            "seed": 0,
            "graders": GRADER_RULES,
        }
        hardware_id = self._hardware.remember(self._db)
        with self._db.transaction():
            self._store.keep(pack)
            self._db.insert(
                "runs",
                {
                    "id": run_id,
                    "name": name.strip()[:120]
                    or f"{pack.name}, {len(models)} model{'s' * (len(models) != 1)}",
                    "pack_sha256": pack.sha256,
                    "state": "queued",
                    "settings": settings,
                    "hardware_id": hardware_id,
                    "app_version": __version__,
                    "created_at": now(),
                },
            )
            for position, model in enumerate(models):
                self._db.insert(
                    "run_models",
                    {
                        "id": new_id("rm"),
                        "run_id": run_id,
                        "model_id": model["id"],  # type: ignore[index]
                        "position": position,
                        "state": "waiting",
                        "model": facts_of(model),  # type: ignore[arg-type]
                    },
                )
        self._changed(run_id)
        self._wake.set()
        return run_id

    def pause(self, run_id: str) -> None:
        self._interrupt(run_id, "paused")

    def cancel(self, run_id: str) -> None:
        self._interrupt(run_id, "cancelled")

    def _interrupt(self, run_id: str, state: str) -> None:
        if run_id == self._active:
            self._stop_as = state
            self._manager.cancel()
            return
        if self._db.execute(
            "UPDATE runs SET state = ? WHERE id = ? AND state IN ('queued', 'paused', 'interrupted')",
            (state, run_id),
        ):
            self._changed(run_id)

    def resume(self, run_id: str) -> None:
        """Continue a stopped run, or retry the questions and models that failed."""
        if run_id == self._active:
            return
        run = self._db.one("SELECT state FROM runs WHERE id = ?", (run_id,))
        if run is None:
            raise RunError("This run no longer exists.")
        with self._db.transaction():
            self._db.execute(
                "DELETE FROM results WHERE state = 'error' AND run_model_id IN "
                "(SELECT id FROM run_models WHERE run_id = ?)",
                (run_id,),
            )
            # Models with every answer saved are skipped when the run starts, so all can go back to waiting.
            self._db.execute(
                "UPDATE run_models SET state = 'waiting', error = NULL WHERE run_id = ?", (run_id,)
            )
            self._db.execute(
                "UPDATE runs SET state = 'queued', error = NULL, finished_at = NULL WHERE id = ?", (run_id,)
            )
        self._changed(run_id)
        self._wake.set()

    def delete(self, run_id: str) -> None:
        if run_id == self._active:
            raise RunError("Cancel this run before deleting it.")
        self._db.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        self._events.publish("run.deleted", run_id=run_id)

    # -- the queue ----------------------------------------------------------------------------------

    async def work(self) -> None:
        while True:
            if self._next() is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            await self._manager.reserve("benchmark")  # waits while a comparison is running
            try:
                if run_id := self._next():  # it may have been cancelled in the meantime
                    await self._run(run_id)
            finally:
                await asyncio.shield(self._manager.release())

    def _next(self) -> str | None:
        row = self._db.one("SELECT id FROM runs WHERE state = 'queued' ORDER BY created_at LIMIT 1")
        return row["id"] if row else None

    async def _run(self, run_id: str) -> None:
        self._active, self._stop_as = run_id, None
        run = self._db.one("SELECT * FROM runs WHERE id = ?", (run_id,))
        assert run is not None
        changes = {
            "state": "running",
            "started_at": run["started_at"] or now(),
            "hardware_id": self._hardware.remember(self._db),
        }
        own_models = "SELECT id FROM run_models WHERE run_id = ?"
        if not self._db.one(f"SELECT 1 FROM results WHERE run_model_id IN ({own_models}) LIMIT 1", (run_id,)):
            changes["app_version"] = __version__  # an update can come between a failed try and the next one
        self._db.update("runs", run_id, changes)
        self._changed(run_id)
        state, error = "failed", None
        try:
            settings = json.loads(run["settings"])
            items = packs.select(self._store.get(run["pack_sha256"]), settings["per_category"])
            for row in self._db.all("SELECT * FROM run_models WHERE run_id = ? ORDER BY position", (run_id,)):
                await self._run_model(run_id, row, items, settings)
            failed = self._db.all("SELECT 1 FROM run_models WHERE run_id = ? AND state = 'failed'", (run_id,))
            total = self._db.all("SELECT 1 FROM run_models WHERE run_id = ?", (run_id,))
            state = "failed" if len(failed) == len(total) else "done"
        except _Interrupt:
            state = self._stop_as or "paused"
        except asyncio.CancelledError:  # the app is closing
            state = "interrupted"
            raise
        except Exception as exc:
            log.exception("Run %s stopped", run_id)
            error = f"Unexpected problem: {exc}"
        finally:
            finished = now() if state in ("done", "failed", "cancelled") else None
            self._db.update("runs", run_id, {"state": state, "error": error, "finished_at": finished})
            self._db.execute(
                "UPDATE run_models SET state = 'waiting' WHERE run_id = ? AND state = 'running'", (run_id,)
            )
            self._active = self.live = None
            self._changed(run_id)

    async def _run_model(
        self, run_id: str, row: dict[str, Any], items: list[packs.Item], settings: dict[str, Any]
    ) -> None:
        answered = {
            r["item_id"]
            for r in self._db.all("SELECT item_id FROM results WHERE run_model_id = ?", (row["id"],))
        }
        waiting = [(index, item) for index, item in enumerate(items) if item.id not in answered]
        if not waiting:
            self._db.update("run_models", row["id"], {"state": "done"})
            return
        self._check_stop()
        model = json.loads(row["model"])
        self._db.update(
            "run_models", row["id"], {"state": "running", "started_at": row["started_at"] or now()}
        )
        self.live = {
            "run_id": run_id,
            "run_model_id": row["id"],
            "model": {"name": model["name"], "quantization": model["quantization"]},
            "position": row["position"],
            "phase": "loading",
            "done": len(answered),
            "done_before": len(answered),  # answers saved earlier, so they don't distort the time estimate
            "total": len(items),
            "item": None,
            "output": "",
            "started_at": time.time(),
        }
        self._changed(run_id)
        try:
            loaded = await self._manager.load(
                row["model_id"] or "", LoadOptions(context=settings["context"]), owner="benchmark"
            )
        except EngineError as exc:
            self._check_stop()  # pausing stops the loading too, and that is not a failure
            self._fail_model(run_id, row["id"], str(exc))
            return
        report = loaded.report.as_dict()
        self._db.update(
            "run_models",
            row["id"],
            {"engine": report, "load_ms": report["load_ms"], "memory": report["memory"]},
        )
        try:
            await self._warm_up()
            await self._ask_all(run_id, row["id"], waiting, settings)
        except EngineError as exc:
            self._fail_model(run_id, row["id"], str(exc))
            return
        finally:
            self._db.update("run_models", row["id"], {"memory": self._manager.measure(loaded)})
        self._db.update("run_models", row["id"], {"state": "done", "finished_at": now()})
        self._changed(run_id)

    async def _warm_up(self) -> None:
        """One unrecorded answer, so first-use compilation doesn't count against the first question."""
        self._live(phase="warming up")
        request = Request(mode="raw", prompt="One, two, three,", options=GenerationOptions(max_tokens=8))
        async with aclosing(self._manager.generate(request, owner="benchmark")) as stream:
            async for _ in stream:
                pass
        self._check_stop()

    async def _ask_all(
        self, run_id: str, run_model_id: str, waiting: list[tuple[int, packs.Item]], settings: dict[str, Any]
    ) -> None:
        errors = 0
        for index, item in waiting:
            self._check_stop()
            self._live(
                phase="answering",
                output="",
                item={"index": index, "id": item.id, "category": item.category.name, "text": item.text},
            )
            try:
                await self._ask(run_id, run_model_id, item, settings)
                errors = 0
            except EngineError as exc:
                self._check_stop()
                errors += 1
                self._save_error(run_id, run_model_id, item, str(exc))
                current = self._manager.current
                if errors >= _MAX_CONSECUTIVE_ERRORS or current is None or not current.engine.alive():
                    raise

    async def _ask(self, run_id: str, run_model_id: str, item: packs.Item, settings: dict[str, Any]) -> None:
        assert self.live is not None
        options = GenerationOptions(
            max_tokens=item.category.max_tokens,
            temperature=settings["temperature"],
            seed=settings["seed"],
            stop=list(item.category.stop),
        )
        result: Completion | None = None
        pending, last_sent = "", 0.0
        request = Request(mode="raw", prompt=item.prompt, options=options)
        async with aclosing(self._manager.generate(request, owner="benchmark")) as stream:
            async for piece in stream:
                if isinstance(piece, Completion):
                    result = piece
                    continue
                self.live["output"] += piece
                pending += piece
                if time.monotonic() - last_sent > _TOKEN_INTERVAL:
                    self._events.publish("run.token", run_id=run_id, text=pending)
                    pending, last_sent = "", time.monotonic()
        self._check_stop()
        if result is None or result.finish == "cancelled":
            raise EngineError("The engine stopped without an answer.")
        verdict = grade(item.grader, result.text, item.expected)
        self._save(
            run_id,
            run_model_id,
            item,
            {
                "state": "ok",
                "output": result.text,
                "answer": verdict.answer,
                "passed": verdict.passed,
                "finish_reason": result.finish,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "ttft_ms": result.ttft_ms,
                "prompt_tps": result.prompt_tps,
                "gen_tps": result.gen_tps,
                "total_ms": result.total_ms,
            },
        )

    # -- saving and reporting -----------------------------------------------------------------------

    def _save(self, run_id: str, run_model_id: str, item: packs.Item, values: dict[str, Any]) -> None:
        self._db.insert(
            "results",
            {
                "run_model_id": run_model_id,
                "item_id": item.id,
                "category": item.category.id,
                "output": "",
                "expected": describe(item.grader, item.expected),
                "created_at": now(),
                **values,
            },
        )
        assert self.live is not None
        self.live["done"] += 1
        self._events.publish(
            "run.result",
            run_id=run_id,
            run_model_id=run_model_id,
            index=self.live["item"]["index"],
            passed=values.get("passed"),
            state=values["state"],
            gen_tps=values.get("gen_tps"),
            done=self.live["done"],
            total=self.live["total"],
        )

    def _save_error(self, run_id: str, run_model_id: str, item: packs.Item, message: str) -> None:
        self._save(run_id, run_model_id, item, {"state": "error", "error": message})

    def _fail_model(self, run_id: str, run_model_id: str, message: str) -> None:
        self._db.update(
            "run_models", run_model_id, {"state": "failed", "error": message, "finished_at": now()}
        )
        self._changed(run_id)

    def _live(self, **changes: Any) -> None:
        assert self.live is not None
        self.live.update(changes)
        self._events.publish("run.live", live=self.live)

    def _changed(self, run_id: str) -> None:
        self._events.publish("run.changed", run_id=run_id)

    def _check_stop(self) -> None:
        if self._stop_as is not None:
            raise _Interrupt
