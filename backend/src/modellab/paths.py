"""Where Model Lab keeps its own files.

Everything the app writes lives under one data folder, so it can be moved, backed up or deleted as a
unit. Imported models stay where the user keeps them; only downloads are placed in here by default.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

ENV_DATA_DIR = "MODELLAB_DATA_DIR"
_APP_ID = "com.commonadaptivesystems.modellab"  # the same as in app/src-tauri/tauri.conf.json


def default_data_dir() -> Path:
    """The folder that the installed app uses, so the command line sees the same library and results."""
    override = os.environ.get(ENV_DATA_DIR)
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / _APP_ID / "data"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / _APP_ID / "data"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / _APP_ID / "data"


@dataclass(frozen=True)
class AppPaths:
    root: Path

    @property
    def database(self) -> Path:
        return self.root / "modellab.db"

    @property
    def backups(self) -> Path:
        return self.root / "backups"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def runtimes(self) -> Path:
        return self.root / "runtimes"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def lock(self) -> Path:
        return self.root / "modellab.lock"

    def ensure(self) -> AppPaths:
        for folder in (self.root, self.backups, self.models, self.runtimes, self.logs):
            folder.mkdir(parents=True, exist_ok=True)
        return self


class AlreadyRunning(RuntimeError):
    """Another Model Lab process is using the same data folder."""


class DataDirLock:
    """Exclusive lock on the data folder.

    Two copies sharing one database would each believe the other's benchmark had crashed, so the second
    one must refuse to start. The operating system releases the lock if the process dies.
    """

    def __init__(self, path: Path):
        self._path = path
        self._file = None

    def acquire(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self._path, "a+b")  # held open for the life of the process
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise AlreadyRunning(
                f"CAS Model Lab is already running with the data folder {self._path.parent}."
            ) from exc
        self._file = handle

    def release(self) -> None:
        if self._file is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._file.close()
            self._file = None
