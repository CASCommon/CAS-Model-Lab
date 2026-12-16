"""Ask two to four models the same thing, and let a person judge the answers.

The models run one after the other, so they never have to fit in memory together. In a blind comparison,
names, speeds and memory stay on this side of the API until there is a vote.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from contextlib import aclosing
from itertools import combinations
from typing import Any

from . import __version__
from .bench.stats import paired_p_value
from .db import Database, new_id, now
from .events import EventBus
from .hardware import Hardware
from .inference.base import Completion, EngineError, GenerationOptions, LoadOptions, LoadStopped, Request
from .inference.manager import BUSY, EngineBusy, InferenceManager, memory_used
from .models.library import Library, facts_of

log = logging.getLogger(__name__)

TIE = "tie"
_TOKEN_INTERVAL = 0.05


class ComparisonError(ValueError):
    """A problem to show the user as it is."""


class Comparisons:
    def __init__(
        self, db: Database, library: Library, manager: InferenceManager, hardware: Hardware, events: EventBus
    ):
        self._db = db
        self._library = library
        self._manager = manager
        self._hardware = hardware
        self._events = events
        self._task: asyncio.Task[None] | None = None
        self._active: str | None = None
        self._stopping = False
        self.live: dict[str, Any] | None = None  # what is going on, without secrets
        # A comparison that is still marked as running belongs to a session that ended without finishing it.
        db.execute("UPDATE comparisons SET state = 'stopped' WHERE state = 'running'")

    # -- starting and stopping ----------------------------------------------------------------------

    def create(
        self,
        *,
        model_ids: list[str],
        mode: str,
        prompt: str,
        system: str,
        context: int,
        options: GenerationOptions,
        blind: bool,
    ) -> str:
        if busy_with := self._manager.status()["busy_with"] or (self._active and "comparison"):
            raise EngineBusy(BUSY[busy_with])
        if not 2 <= len(model_ids) <= 4 or len(set(model_ids)) != len(model_ids):
            raise ComparisonError("Choose two to four different models.")
        models = [self._library.get(m) for m in model_ids]
        if None in models:
            raise ComparisonError("One of the chosen models is no longer in the library.")
        if not prompt.strip():
            raise ComparisonError("Write a prompt first.")
        without = [m["name"] for m in models if not m["has_chat_template"]]  # type: ignore[index]
        if mode == "chat" and without:
            raise ComparisonError(f"{without[0]} has no chat template. Use raw completion instead.")
        for model in models:
            if problem := self._manager.missing(model):  # type: ignore[arg-type]
                raise ComparisonError(f"{model['name']} can't run yet. {problem}")  # type: ignore[index]

        places, turns = list(range(len(models))), list(range(len(models)))
        if blind:
            random.SystemRandom().shuffle(places)
            random.SystemRandom().shuffle(turns)
        comparison_id = new_id("cmp")
        with self._db.transaction():
            self._db.insert(
                "comparisons",
                {
                    "id": comparison_id,
                    "mode": mode,
                    "system": system if mode == "chat" else "",
                    "prompt": prompt,
                    "settings": {"context": context, **options.as_dict()},
                    "blind": blind,
                    "state": "running",
                    "hardware_id": self._hardware.remember(self._db),
                    "app_version": __version__,
                    "created_at": now(),
                },
            )
            for model, position, turn in zip(models, places, turns, strict=True):
                self._db.insert(
                    "comparison_answers",
                    {
                        "id": new_id("a"),
                        "comparison_id": comparison_id,
                        "model_id": model["id"],  # type: ignore[index]
                        "position": position,
                        "turn": turn,
                        "state": "waiting",
                        "model": facts_of(model),  # type: ignore[arg-type]
                    },
                )
        self._active, self._stopping = comparison_id, False
        self._task = asyncio.create_task(self._run(comparison_id), name="comparison")
        return comparison_id

    def stop(self, comparison_id: str) -> None:
        if comparison_id == self._active:
            self._stopping = True
            self._manager.cancel()

    async def shutdown(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self, comparison_id: str) -> None:
        row = self._db.one("SELECT * FROM comparisons WHERE id = ?", (comparison_id,))
        assert row is not None
        state = "stopped"
        try:
            await self._manager.reserve("comparison", hidden=bool(row["blind"]))
            try:
                for answer in self._db.all(
                    "SELECT * FROM comparison_answers WHERE comparison_id = ? ORDER BY turn", (comparison_id,)
                ):
                    if self._stopping:
                        break
                    await self._answer(row, answer)
                else:
                    state = "stopped" if self._stopping else "done"
            finally:
                await asyncio.shield(self._manager.release())
        except Exception:
            log.exception("Comparison %s stopped", comparison_id)
        finally:
            self._db.update("comparisons", comparison_id, {"state": state, "finished_at": now()})
            self._active = self.live = None
            self._events.publish("comparison.live", live=None)
            self._changed(comparison_id)

    async def _answer(self, comparison: dict[str, Any], answer: dict[str, Any]) -> None:
        settings = json.loads(comparison["settings"])
        context = settings.pop("context")
        self._tell(comparison, answer, phase="loading")
        values: dict[str, Any] = {}
        loaded = None
        try:
            loaded = await self._manager.load(
                answer["model_id"] or "", LoadOptions(context=context), owner="comparison"
            )
            values["engine"] = loaded.report.as_dict()
            self._tell(comparison, answer, phase="answering")
            result = await self._generate(comparison, answer, GenerationOptions(**settings))
            if self._stopping or result.finish == "cancelled":
                return
            values |= {"state": "done", "output": result.text, "numbers": result.as_dict()}
            del values["numbers"]["text"]
        except LoadStopped:
            return
        except EngineError as exc:
            if self._stopping:
                return
            values |= {"state": "failed", "error": str(exc)}
        if loaded is not None:
            values["memory"] = self._manager.measure(loaded)
        self._db.update("comparison_answers", answer["id"], values)
        self._changed(comparison["id"])

    async def _generate(
        self, comparison: dict[str, Any], answer: dict[str, Any], options: GenerationOptions
    ) -> Completion:
        messages = [{"role": "user", "content": comparison["prompt"]}]
        if comparison["system"].strip():
            messages.insert(0, {"role": "system", "content": comparison["system"]})
        chat = comparison["mode"] == "chat"
        request = Request(
            mode=comparison["mode"],
            options=options,
            prompt="" if chat else comparison["prompt"],
            messages=messages if chat else [],
        )
        pending, last_sent = "", 0.0
        clock = asyncio.get_running_loop().time
        async with aclosing(self._manager.generate(request, owner="comparison")) as stream:
            async for piece in stream:
                if isinstance(piece, Completion):
                    return piece
                pending += piece
                if not comparison["blind"] and clock() - last_sent > _TOKEN_INTERVAL:
                    self._events.publish(
                        "comparison.text", id=comparison["id"], answer=answer["id"], text=pending
                    )
                    pending, last_sent = "", clock()
        raise EngineError("The engine stopped without an answer.")

    def _tell(self, comparison: dict[str, Any], answer: dict[str, Any], phase: str) -> None:
        """What is going on right now. A blind comparison only says how many answers are ready."""
        blind = bool(comparison["blind"])
        self.live = {
            "id": comparison["id"],
            "blind": blind,
            "done": answer["turn"],
            "phase": None if blind else phase,
            "answer": None if blind else answer["id"],
        }
        self._events.publish("comparison.live", live=self.live)

    def _changed(self, comparison_id: str) -> None:
        self._events.publish("comparison.changed", id=comparison_id)

    # -- reading ------------------------------------------------------------------------------------

    def get(self, comparison_id: str) -> dict[str, Any] | None:
        row = self._db.one("SELECT * FROM comparisons WHERE id = ?", (comparison_id,))
        if row is None:
            return None
        answers = self._db.all(
            "SELECT * FROM comparison_answers WHERE comparison_id = ? ORDER BY position", (comparison_id,)
        )
        hidden = _hidden(row, answers)
        return {
            **row,
            "settings": json.loads(row["settings"]),
            "blind": bool(row["blind"]),
            "hidden": hidden,
            "answers": [_masked(a, row["state"]) if hidden else _open(a) for a in answers],
        }

    def list(self) -> list[dict[str, Any]]:
        rows = self._db.all("SELECT * FROM comparisons ORDER BY created_at DESC")
        answers: dict[str, list[dict[str, Any]]] = {}
        for answer in self._db.all("SELECT * FROM comparison_answers ORDER BY position"):
            answers.setdefault(answer["comparison_id"], []).append(answer)
        out = []
        for row in rows:
            own = answers.get(row["id"], [])
            hidden = _hidden(row, own)
            out.append(
                {
                    **{k: row[k] for k in ("id", "mode", "state", "vote", "created_at")},
                    "prompt": row["prompt"][:200],
                    "blind": bool(row["blind"]),
                    "hidden": hidden,
                    "answers": [
                        {"id": a["id"], "state": a["state"], "model": None if hidden else _title(a["model"])}
                        for a in own
                    ],
                }
            )
        return out

    # -- judging ------------------------------------------------------------------------------------

    def vote(self, comparison_id: str, choice: str) -> None:
        """Save which answer is better. A blind vote is final, because the names are known afterwards."""
        row = self._db.one("SELECT * FROM comparisons WHERE id = ?", (comparison_id,))
        if row is None:
            raise ComparisonError("This comparison no longer exists.")
        if row["state"] == "running":
            raise ComparisonError("Wait until every model has answered.")
        if row["blind"] and row["vote"]:
            raise ComparisonError(
                "You have already voted. The names are known now, so the vote can't change."
            )
        ready = self._db.all(
            "SELECT id FROM comparison_answers WHERE comparison_id = ? AND state = 'done'", (comparison_id,)
        )
        if len(ready) < 2 or (choice != TIE and choice not in {a["id"] for a in ready}):
            raise ComparisonError("A vote needs at least two answers to choose from.")
        self._db.update("comparisons", comparison_id, {"vote": choice, "voted_at": now()})
        self._changed(comparison_id)

    def tally(self) -> list[dict[str, Any]]:
        """Who won against whom, from blind votes only. The chosen answer has won against all the others."""
        pairs: dict[tuple[str, str], dict[str, Any]] = {}
        votes = self._db.all("SELECT id, vote FROM comparisons WHERE blind = 1 AND vote IS NOT NULL")
        for vote in votes:
            answers = self._db.all(
                "SELECT id, model, output FROM comparison_answers WHERE comparison_id = ? AND state = 'done'",
                (vote["id"],),
            )
            named = sorted((_title(a["model"]), a) for a in answers)
            for (name_a, a), (name_b, b) in combinations(named, 2):
                if vote["vote"] not in (TIE, a["id"], b["id"]):
                    continue  # a third answer won, which says nothing about these two
                pair = pairs.setdefault(
                    (name_a, name_b), {"a": name_a, "b": name_b, "wins_a": 0, "wins_b": 0, "ties": 0}
                )
                pair[
                    "ties" if vote["vote"] == TIE else "wins_a" if vote["vote"] == a["id"] else "wins_b"
                ] += 1
        for pair in pairs.values():
            pair["p_value"] = paired_p_value(pair["wins_a"], pair["wins_b"])
        return sorted(pairs.values(), key=lambda p: -(p["wins_a"] + p["wins_b"] + p["ties"]))

    def longest_won(self) -> dict[str, int]:
        """How often the longest answer won a blind vote. People tend to prefer long answers, so show it."""
        won = total = 0
        votes = self._db.all(
            "SELECT id, vote FROM comparisons WHERE blind = 1 AND vote IS NOT NULL AND vote != ?", (TIE,)
        )
        for vote in votes:
            answers = self._db.all(
                "SELECT id FROM comparison_answers WHERE comparison_id = ? AND state = 'done' "
                "ORDER BY LENGTH(output) DESC",
                (vote["id"],),
            )
            total += 1
            won += bool(answers) and answers[0]["id"] == vote["vote"]
        return {"won": won, "total": total}

    def delete(self, comparison_id: str) -> None:
        if comparison_id == self._active:
            raise ComparisonError("Stop this comparison before deleting it.")
        self._db.execute("DELETE FROM comparisons WHERE id = ?", (comparison_id,))
        self._changed(comparison_id)


def _hidden(comparison: dict[str, Any], answers: list[dict[str, Any]]) -> bool:
    """Whether the names must stay secret. They don't have to when there is nothing left to vote on."""
    if not comparison["blind"] or comparison["vote"] is not None:
        return False
    return comparison["state"] == "running" or sum(a["state"] == "done" for a in answers) >= 2


def _masked(answer: dict[str, Any], state: str) -> dict[str, Any]:
    """An answer without anything that tells which model wrote it. The text only comes when all are done."""
    ready = state != "running"
    return {
        "id": answer["id"],
        "position": answer["position"],
        "state": answer["state"] if ready else "waiting",
        "output": answer["output"] if ready else "",
        "error": "This model could not answer." if ready and answer["state"] == "failed" else None,
    }


def _open(answer: dict[str, Any]) -> dict[str, Any]:
    model = json.loads(answer["model"])
    model.pop("location", None)
    memory = json.loads(answer["memory"] or "{}")
    return {
        **{k: answer[k] for k in ("id", "position", "state", "output", "error")},
        "model": model,
        "engine": json.loads(answer["engine"] or "null"),
        "memory": memory_used(memory),
        "numbers": json.loads(answer["numbers"] or "null"),
    }


def _title(model: str) -> str:
    facts = json.loads(model)
    return f"{facts['name']} {facts['quantization'] or ''}".strip()
