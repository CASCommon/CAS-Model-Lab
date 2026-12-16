"""SQLite access and schema migrations."""

from __future__ import annotations

import json
import logging
import secrets
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class DatabaseTooNew(RuntimeError):
    """The database was written by a newer Model Lab than this one."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(5)}"


def _load_migrations() -> list[tuple[int, str]]:
    folder = resources.files("modellab") / "migrations"
    found = []
    for entry in folder.iterdir():
        if entry.name.endswith(".sql"):
            found.append((int(entry.name.split("_", 1)[0]), entry.read_text(encoding="utf-8")))
    return sorted(found)


class Database:
    """One connection behind a lock.

    Queries here are short and local, so a single writer is simpler and safer than a pool. The journal is
    write-ahead with full sync: a finished benchmark answer is on disk before the next one starts.
    """

    def __init__(self, path: Path, backups: Path | None = None):
        self.path = path
        self._backups = backups
        self._lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = FULL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    # -- schema -------------------------------------------------------------------------------------

    @property
    def schema_version(self) -> int:
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        migrations = _load_migrations()
        latest = migrations[-1][0]
        current = self.schema_version
        if current > latest:
            raise DatabaseTooNew(
                f"This database uses schema {current}, but this version of Model Lab only knows up to "
                f"{latest}. Install the newer version of Model Lab to open it."
            )
        pending = [(number, sql) for number, sql in migrations if number > current]
        if pending and current > 0 and self._backups is not None:
            self.backup(self._backups / f"modellab-schema{current}-{now().replace(':', '')}.db")
        for number, sql in pending:
            log.info("Applying database migration %d", number)
            try:
                self._conn.executescript(f"BEGIN IMMEDIATE;\n{sql}\nPRAGMA user_version = {number};\nCOMMIT;")
            except sqlite3.Error:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def backup(self, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, sqlite3.connect(target) as copy:
            self._conn.backup(copy)
        copy.close()
        return target

    # -- queries ------------------------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            if self._conn.in_transaction:  # nested use joins the outer transaction
                yield
                return
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def execute(self, sql: str, params: Iterable[Any] | dict[str, Any] = ()) -> int:
        with self._lock:
            return self._conn.execute(sql, params).rowcount

    def all(self, sql: str, params: Iterable[Any] | dict[str, Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: Iterable[Any] | dict[str, Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def insert(self, table: str, values: dict[str, Any], *, replace: bool = False) -> None:
        columns = ", ".join(values)
        marks = ", ".join(f":{name}" for name in values)
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        self.execute(f"{verb} INTO {table} ({columns}) VALUES ({marks})", _encode(values))

    def update(self, table: str, row_id: str, values: dict[str, Any]) -> int:
        assignments = ", ".join(f"{name} = :{name}" for name in values)
        return self.execute(
            f"UPDATE {table} SET {assignments} WHERE id = :_id", {**_encode(values), "_id": row_id}
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _encode(values: dict[str, Any]) -> dict[str, Any]:
    """Store dicts and lists as JSON and booleans as integers."""
    out = {}
    for key, value in values.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        elif isinstance(value, bool):
            value = int(value)
        elif isinstance(value, Path):
            value = str(value)
        out[key] = value
    return out
