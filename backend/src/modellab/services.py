"""Builds the parts of the backend and connects them. Used by the API, the command line and the tests."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from pathlib import Path
from typing import Any

from .bench.drafts import Drafts
from .bench.engine import BenchEngine
from .bench.leaderboard import Leaderboard
from .bench.store import PackStore
from .compare import Comparisons
from .db import Database
from .events import EventBus
from .hardware import Hardware, HardwareMonitor
from .inference.manager import InferenceManager
from .models.downloads import DownloadManager, weight_files
from .models.library import Library, LibraryError
from .paths import AppPaths, DataDirLock
from .pytorch import TorchSupport
from .runtimes import LlamaRuntime
from .settings import SecretStore, Settings

log = logging.getLogger(__name__)


class Services:
    """Create inside a running event loop, then `await start()`."""

    def __init__(self, paths: AppPaths):
        self.paths = paths.ensure()
        self._lock = DataDirLock(paths.lock)
        self._lock.acquire()
        self.db = Database(paths.database, paths.backups)
        self.events = EventBus()
        self.settings = Settings(self.db, paths)
        self.secrets = SecretStore()
        self.pytorch = TorchSupport(paths, self.events)
        self.hardware = Hardware(self.pytorch.versions)
        self.monitor = HardwareMonitor(self.hardware, self.events)
        self.library = Library(self.db, self.hardware, self.secrets)
        self.runtime = LlamaRuntime(paths, self.settings, self.events)
        self.downloads = DownloadManager(
            self.db, self.events, lambda: self.secrets.get("huggingface"), self._import_download
        )
        self.inference = InferenceManager(
            self.library, self.hardware, self.monitor, self.runtime, self.pytorch, paths, self.events
        )
        self.packs = PackStore(self.db)
        self.bench = BenchEngine(
            self.db, self.packs, self.library, self.inference, self.hardware, self.events
        )
        self.leaderboard = Leaderboard(self.db, self.packs)
        self.drafts = Drafts(self.db, self.packs)
        self.comparisons = Comparisons(self.db, self.library, self.inference, self.hardware, self.events)
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        await asyncio.to_thread(self.hardware.snapshot)
        self._tasks = [
            asyncio.create_task(self.monitor.run(), name="hardware monitor"),
            asyncio.create_task(self.bench.work(), name="benchmark queue"),
        ]
        trim_logs(self.paths.logs)

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.comparisons.shutdown()
        await self.downloads.shutdown()
        await self.runtime.installer.shutdown()
        await self.pytorch.installer.shutdown()
        with contextlib.suppress(Exception):
            await self.inference.shutdown()
        self.db.close()
        self._lock.release()

    async def _import_download(self, download: dict[str, Any]) -> None:
        """Put a finished download into the library."""
        row = self.db.one("SELECT files FROM downloads WHERE id = ?", (download["id"],))
        for path in weight_files(Path(download["target_dir"]), json.loads(row["files"])):  # type: ignore[index]
            try:
                await asyncio.to_thread(self.library.add_path, path, source="download", managed=True)
            except LibraryError as exc:
                log.warning("Downloaded, but could not be imported: %s", exc)
                self.db.update("downloads", download["id"], {"error": f"Downloaded, but not imported: {exc}"})
        self.events.publish("library.changed")


def trim_logs(folder: Path, keep: int = 60) -> None:
    """Keep the newest engine logs."""
    files = sorted(folder.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[keep:]:
        with contextlib.suppress(OSError):
            old.unlink()
