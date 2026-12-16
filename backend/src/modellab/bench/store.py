"""The benchmark packs on this computer.

Built-in packs stay in their files until a run uses one. From then on the database has its own copy, so that
an old run always finds its exact questions, whatever later versions of Model Lab bring.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

from ..db import Database, now
from . import pack as packs


class UnknownPack(LookupError):
    """No pack with this hash is installed."""


class PackStore:
    def __init__(self, db: Database):
        self._db = db
        self._folder = resources.files("modellab") / "packs"
        # File names and content hashes, written by scripts/make-public-packs.py to save the time here.
        index = json.loads((self._folder / "index.json").read_text(encoding="utf-8"))
        self._built_in: dict[str, str] = {sha256: name for name, sha256 in index.items()}
        self._parsed: dict[str, packs.Pack] = {}

    def get(self, sha256: str) -> packs.Pack:
        if sha256 not in self._parsed:
            if name := self._built_in.get(sha256):
                text = (self._folder / name).read_text(encoding="utf-8")
            else:
                row = self._db.one("SELECT data FROM packs WHERE sha256 = ?", (sha256,))
                if row is None:
                    raise UnknownPack("This benchmark pack is no longer installed.")
                text = row["data"]
            self._parsed[sha256] = packs.parse(json.loads(text))
        return self._parsed[sha256]

    def is_built_in(self, sha256: str) -> bool:
        return sha256 in self._built_in

    def offered(self) -> list[dict[str, Any]]:
        """What a new run can use: our own check, then the built-in benchmarks, then the user's packs."""
        rows = self._db.all(
            "SELECT sha256, origin FROM packs WHERE origin != 'built-in' ORDER BY created_at DESC"
        )
        built_in = sorted(self._built_in, key=lambda sha256: self.get(sha256).id != "cas-core-check")
        return [
            *({**self.get(sha256).summary(), "origin": "built-in"} for sha256 in built_in),
            *({**self.get(row["sha256"]).summary(), "origin": row["origin"]} for row in rows),
        ]

    def keep(self, pack: packs.Pack, origin: str | None = None) -> None:
        """Make sure the database has this pack."""
        if self._db.one("SELECT 1 FROM packs WHERE sha256 = ?", (pack.sha256,)) is None:
            self._db.insert(
                "packs",
                {
                    "sha256": pack.sha256,
                    "pack_id": pack.id,
                    "version": pack.version,
                    "name": pack.name,
                    "data": pack.raw,
                    "origin": origin or "built-in",
                    "created_at": now(),
                },
            )
        self._parsed[pack.sha256] = pack

    def remove(self, sha256: str) -> None:
        if self._db.one("SELECT 1 FROM runs WHERE pack_sha256 = ?", (sha256,)):
            raise packs.PackError("Runs in the history still use this benchmark. Delete those runs first.")
        self._db.execute("DELETE FROM packs WHERE sha256 = ? AND origin != 'built-in'", (sha256,))
        self._parsed.pop(sha256, None)
