"""Download and unpack the engines, llama.cpp and PyTorch.

Both come as archives whose SHA-256 is part of this program, so a broken or tampered file is never unpacked.
The work runs in a thread, reports its progress and can be stopped. A stopped or failed download continues
where it was the next time.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import tarfile
import threading
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

import httpx

from . import net
from .events import EventBus

log = logging.getLogger(__name__)

_CHUNK = 1 << 20
_ATTEMPTS = 6
_RETRY_BASE = 2.0  # seconds: 2, 4, 8, 16, 20
_REPORT_EVERY = 0.3


class InstallError(RuntimeError):
    """A problem to show the user as it is."""


class Stopped(Exception):
    """The user stopped the installation."""


@dataclass(frozen=True)
class File:
    url: str
    sha256: str
    size: int

    @property
    def name(self) -> str:
        return unquote(self.url.rsplit("/", 1)[-1])


class Job:
    """One running installation, as the working thread sees it."""

    def __init__(self, publish: Callable[..., None], total: int):
        self._publish = publish
        self._total = total
        self._last = 0.0
        self._done = 0
        self.stop = threading.Event()

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped

    def advance(self, amount: int) -> None:
        self._done += amount
        if time.monotonic() - self._last > _REPORT_EVERY:
            self._last = time.monotonic()
            self._publish(state="downloading", done=self._done, total=self._total)

    def unpacking(self, share: float) -> None:
        self._publish(state="unpacking", done=int(share * self._total), total=self._total)


class Installer:
    """Runs one installation at a time and keeps its state for the interface."""

    def __init__(self, engine: str, events: EventBus):
        self._engine = engine
        self._events = events
        self._task: asyncio.Task | None = None
        self._job: Job | None = None
        self.progress: dict[str, Any] | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, work: Callable[[Job], None], total: int, then: Callable[[], None]) -> None:
        """Run `work` in a thread. `then` runs afterwards in the event loop, if it went well."""
        if not self.running:
            self._task = asyncio.create_task(self._run(work, total, then), name=f"install {self._engine}")

    def stop(self) -> None:
        if self._job is not None:
            self._job.stop.set()

    async def shutdown(self) -> None:
        self.stop()
        if self.running:
            await asyncio.wait({self._task}, timeout=10)  # type: ignore[arg-type]

    async def _run(self, work: Callable[[Job], None], total: int, then: Callable[[], None]) -> None:
        loop = asyncio.get_running_loop()

        def publish(**data: Any) -> None:
            loop.call_soon_threadsafe(lambda: self._publish(**data))

        self._job = Job(publish, total)
        self._publish(state="downloading", done=0, total=total)
        outcome: dict[str, Any] = {"state": "done", "done": total}
        try:
            await asyncio.to_thread(work, self._job)
            then()
        except Stopped:
            outcome = {"state": "stopped", "done": 0}
        except InstallError as exc:
            outcome = {"state": "failed", "done": 0, "error": str(exc)}
        except (OSError, httpx.HTTPError, zipfile.BadZipFile, tarfile.TarError) as exc:
            log.exception("Installing %s failed", self._engine)
            outcome = {"state": "failed", "done": 0, "error": f"The installation stopped: {exc}"}
        finally:
            self._job = None
        # Progress reports that are still on their way from the thread must not arrive after the outcome.
        loop.call_soon(lambda: self._publish(total=total, **outcome))

    def _publish(self, **data: Any) -> None:
        self.progress = data if data["state"] != "done" else None
        self._events.publish("install.progress", engine=self._engine, **data)


def check_space(folder: Path, needed: int) -> None:
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise InstallError(
            f"This needs {needed / 1e9:.1f} GB while it installs, and the drive of {folder} has "
            f"{free / 1e9:.1f} GB free."
        )


def fetch_all(files: Sequence[File], folder: Path, job: Job) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    with net.client(timeout=httpx.Timeout(60, connect=20)) as http:
        return [fetch(http, file, folder, job) for file in files]


def fetch(http: httpx.Client, file: File, folder: Path, job: Job) -> Path:
    """Download one file, or continue it, and check it. Returns the finished file."""
    final = folder / file.name
    if final.exists():
        if _sha256(final, job) == file.sha256:
            job.advance(file.size)
            return final
        final.unlink()
    part = final.with_name(final.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    job.advance(have)
    for attempt in range(1, _ATTEMPTS + 1):
        job.check()
        try:
            _transfer(http, file, part, job)
            break
        except httpx.TransportError as exc:
            if attempt == _ATTEMPTS:
                raise InstallError(
                    f"The connection kept dropping while downloading {file.name}. "
                    "Try again to continue where it stopped."
                ) from exc
            log.info("Retrying %s after %s (attempt %d)", file.name, type(exc).__name__, attempt)
            if job.stop.wait(min(_RETRY_BASE**attempt, 20)):
                raise Stopped from exc
    if _sha256(part, job) != file.sha256:
        part.unlink()
        raise InstallError(f"{file.name} does not match its published hash, so it was not installed.")
    part.replace(final)
    return final


def _transfer(http: httpx.Client, file: File, part: Path, job: Job) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have >= file.size:
        return  # complete, or too long, which the hash will show
    headers = {"Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with http.stream("GET", file.url, headers=headers) as response:
        if response.status_code >= 500:
            raise httpx.RemoteProtocolError(f"server error {response.status_code}")
        if response.status_code not in (200, 206):
            raise InstallError(
                f"{response.url.host} answered with error {response.status_code} for {file.name}."
            )
        if response.status_code == 200 and have:  # the server starts over
            job.advance(-have)
            have = 0
        with open(part, "ab" if have else "wb") as out:
            for chunk in response.iter_bytes(_CHUNK):
                job.check()
                out.write(chunk)
                have += len(chunk)
                job.advance(len(chunk))
    if have < file.size:
        raise httpx.RemoteProtocolError(f"got {have} of {file.size} bytes")


def _sha256(path: Path, job: Job) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as data:
        while chunk := data.read(_CHUNK * 4):
            job.check()
            digest.update(chunk)
    return digest.hexdigest()


def unpack(archive: Path, target: Path) -> None:
    """Extract an archive, refusing any entry that would land outside the target folder."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                check_member(info.filename)
                zipped.extract(info, target)
    else:
        with tarfile.open(archive) as tar:
            for member in tar:
                check_member(member.name)
                tar.extract(member, target, filter="data")  # also refuses links that lead outside


def check_member(name: str) -> None:
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if name.startswith(("/", "\\")) or ".." in parts or (parts and ":" in parts[0]):
        raise InstallError(f"The package contains an unsafe path: {name}")


def long_path(path: Path) -> Path:
    """Lift the limit of 260 characters on Windows. Some license files in PyTorch have very long names."""
    if os.name != "nt" or str(path).startswith("\\\\"):
        return path
    return Path("\\\\?\\" + str(path.resolve()))
