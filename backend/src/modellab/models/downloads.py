"""Download model files: resumable, cancellable, and checked against the published hashes.

The work runs in a background thread per job. Partly downloaded files keep a `.part` suffix, so a stopped
download continues from where it was, even after a restart.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from .. import net
from ..db import Database, new_id, now
from ..events import EventBus
from . import hub
from .inspect import MANIFEST

log = logging.getLogger(__name__)

_CHUNK = 1 << 20
_PARALLEL_FILES = 3
_ATTEMPTS = 6
_RETRY_BASE = 2.0  # seconds: 2, 4, 8, 16, 20
_DISK_MARGIN = 2 * 1024**3


class DownloadStopped(Exception):
    """The user stopped the download."""


class DownloadFailed(RuntimeError):
    """A problem to show the user as it is."""


class _Job:
    def __init__(self, row: dict[str, Any]):
        self.id: str = row["id"]
        self.repo_id: str = row["repo_id"]
        self.revision: str = row["revision"]
        self.license: str | None = row["license"]
        self.target = Path(row["target_dir"])
        self.files = [hub.RemoteFile(**f) for f in json.loads(row["files"])]
        self.total: int = row["total_bytes"]
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._done: dict[str, int] = {}
        self._window: list[tuple[float, int]] = []

    def progress(self, path: str, size: int) -> None:
        with self._lock:
            self._done[path] = size

    @property
    def done(self) -> int:
        with self._lock:
            return sum(self._done.values())

    def speed(self) -> float:
        """Bytes per second over the last few seconds."""
        stamp, done = time.monotonic(), self.done
        self._window = [(t, d) for t, d in self._window if stamp - t < 6] + [(stamp, done)]
        first_t, first_d = self._window[0]
        return max(0.0, (done - first_d) / (stamp - first_t)) if stamp > first_t else 0.0


class DownloadManager:
    def __init__(
        self,
        db: Database,
        events: EventBus,
        get_token: Callable[[], str | None],
        on_finished: Callable[[dict[str, Any]], Any],
    ):
        self._db = db
        self._events = events
        self._get_token = get_token
        self._on_finished = on_finished
        self._jobs: dict[str, _Job] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._slot = asyncio.Semaphore(1)
        # Anything still marked active belongs to a session that ended without finishing it.
        db.execute(
            "UPDATE downloads SET state = 'stopped', error = ?, updated_at = ? "
            "WHERE state IN ('queued', 'running')",
            ("Model Lab closed before this finished.", now()),
        )

    def list(self) -> list[dict[str, Any]]:
        return [
            self._public(r) for r in self._db.all("SELECT * FROM downloads ORDER BY created_at DESC LIMIT 50")
        ]

    def get(self, download_id: str) -> dict[str, Any] | None:
        row = self._db.one("SELECT * FROM downloads WHERE id = ?", (download_id,))
        return self._public(row) if row else None

    def start(self, repo: hub.Repo, choice: hub.Choice, models_dir: Path) -> dict[str, Any]:
        target = _target_folder(models_dir, repo)
        same = self._db.one(
            "SELECT id FROM downloads WHERE target_dir = ? AND files = ? AND state != 'done'",
            (str(target), _dump(choice.files)),
        )
        if same:
            return self.resume(same["id"])
        download_id = new_id("dl")
        self._db.insert(
            "downloads",
            {
                "id": download_id,
                "repo_id": repo.repo_id,
                "revision": repo.revision,
                "license": repo.license,
                "target_dir": str(target),
                "files": _dump(choice.files),
                "total_bytes": choice.size,
                "state": "queued",
                "created_at": now(),
                "updated_at": now(),
            },
        )
        self._launch(download_id)
        return self._announce(download_id)

    def resume(self, download_id: str) -> dict[str, Any]:
        if download_id not in self._tasks:
            self._set(download_id, state="queued", error=None)
            self._launch(download_id)
        return self._announce(download_id)

    def stop(self, download_id: str) -> None:
        job = self._jobs.get(download_id)
        if job:
            job.stop.set()
        elif download_id in self._tasks:
            self._tasks[download_id].cancel()

    def remove(self, download_id: str) -> None:
        """Forget a download that is not running and delete its unfinished files."""
        row = self._db.one("SELECT * FROM downloads WHERE id = ?", (download_id,))
        if row is None or download_id in self._tasks:
            return
        if row["state"] != "done":
            target = Path(row["target_dir"])
            for file in json.loads(row["files"]):
                _part(target / file["path"]).unlink(missing_ok=True)
        self._db.execute("DELETE FROM downloads WHERE id = ?", (download_id,))

    async def shutdown(self) -> None:
        for job in self._jobs.values():
            job.stop.set()
        if self._tasks:
            await asyncio.wait(self._tasks.values(), timeout=10)

    # -- running ------------------------------------------------------------------------------------

    def _launch(self, download_id: str) -> None:
        task = asyncio.create_task(self._run(download_id), name=f"download {download_id}")
        self._tasks[download_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(download_id, None))

    async def _run(self, download_id: str) -> None:
        reporter: asyncio.Task | None = None
        try:
            async with self._slot:
                row = self._db.one("SELECT * FROM downloads WHERE id = ?", (download_id,))
                if row is None:
                    return
                job = self._jobs[download_id] = _Job(row)
                self._set(download_id, state="running", error=None)
                self._announce(download_id)
                reporter = asyncio.create_task(self._report(job))
                await asyncio.to_thread(_download, job, self._get_token())
                self._set(download_id, state="done", done_bytes=job.total)
                await self._on_finished(self.get(download_id))
        except (DownloadStopped, asyncio.CancelledError):
            self._set(download_id, state="stopped", done_bytes=self._bytes_so_far(download_id))
        except (DownloadFailed, hub.HubError) as exc:
            self._set(download_id, state="failed", error=str(exc), done_bytes=self._bytes_so_far(download_id))
        except Exception as exc:
            log.exception("Download %s failed", download_id)
            self._set(download_id, state="failed", error=f"Unexpected problem: {exc}")
        finally:
            if reporter:
                reporter.cancel()
            self._jobs.pop(download_id, None)
            self._announce(download_id)

    async def _report(self, job: _Job) -> None:
        while True:
            await asyncio.sleep(0.5)
            speed = job.speed()
            left = (job.total - job.done) / speed if speed > 0 else None
            self._events.publish(
                "download.progress", id=job.id, done_bytes=job.done, speed=speed, seconds_left=left
            )

    def _bytes_so_far(self, download_id: str) -> int:
        job = self._jobs.get(download_id)
        return job.done if job else 0

    def _set(self, download_id: str, **values: Any) -> None:
        self._db.update("downloads", download_id, {**values, "updated_at": now()})

    def _announce(self, download_id: str) -> dict[str, Any]:
        current = self.get(download_id)
        self._events.publish("download.changed", download=current)
        return current

    def _public(self, row: dict[str, Any]) -> dict[str, Any]:
        job = self._jobs.get(row["id"])
        files = json.loads(row["files"])
        return {
            **{k: v for k, v in row.items() if k != "files"},
            "file_count": len(files),
            "done_bytes": job.done if job else row["done_bytes"],
        }


def _dump(files: list[hub.RemoteFile]) -> str:
    return json.dumps([vars(f) for f in files], separators=(",", ":"))


def _target_folder(models_dir: Path, repo: hub.Repo) -> Path:
    owner, name = repo.repo_id.split("/")
    folder = models_dir / owner / name
    try:
        existing = json.loads((folder / MANIFEST).read_text(encoding="utf-8")).get("revision")
    except (OSError, ValueError, AttributeError):
        existing = None
    # A different revision goes beside the first one, so results always match the files they came from.
    return folder if existing in (None, repo.revision) else folder.with_name(f"{name}@{repo.revision[:8]}")


def _part(path: Path) -> Path:
    return path.with_name(path.name + ".part")


# -- runs in a worker thread --------------------------------------------------------------------------


def _download(job: _Job, token: str | None) -> None:
    try:
        job.target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DownloadFailed(f"Model Lab can't create {job.target}: {exc.strerror or exc}") from exc
    on_disk = 0
    for file in job.files:
        final = job.target / file.path
        for candidate in (final, _part(final)):
            if candidate.exists():
                on_disk += min(candidate.stat().st_size, file.size)
                break
    needed = job.total - on_disk
    free = shutil.disk_usage(job.target).free
    if needed + _DISK_MARGIN > free:
        raise DownloadFailed(
            f"Not enough space on this drive: {needed / 1e9:.1f} GB more is needed and "
            f"{free / 1e9:.1f} GB is free. Choose another models folder in Settings."
        )
    with (
        net.client(timeout=httpx.Timeout(60, connect=20)) as http,
        ThreadPoolExecutor(_PARALLEL_FILES) as pool,
    ):
        futures = [pool.submit(_fetch, http, job, file, token) for file in job.files]
        problem: BaseException | None = None
        for future in futures:
            try:
                future.result()
            except BaseException as exc:  # stop the other files, then report the first real cause
                if problem is None or isinstance(problem, DownloadStopped):
                    problem = exc
                job.stop.set()
        if problem is not None:
            raise problem
    _write_manifest(job)


def _fetch(http: httpx.Client, job: _Job, file: hub.RemoteFile, token: str | None) -> None:
    final = job.target / file.path
    part = _part(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists() and final.stat().st_size == file.size and _matches(final, file, job):
        job.progress(file.path, file.size)
        return
    url = hub.file_url(job.repo_id, job.revision, file.path)
    for attempt in range(1, _ATTEMPTS + 1):
        if job.stop.is_set():
            raise DownloadStopped
        try:
            _transfer(http, job, file, part, url, token)
            break
        except (httpx.TransportError, httpx.RemoteProtocolError) as exc:
            if attempt == _ATTEMPTS:
                raise DownloadFailed(
                    f"The connection kept dropping while downloading {file.path}. "
                    "Resume to continue where it stopped."
                ) from exc
            log.info("Retrying %s after %s (attempt %d)", file.path, type(exc).__name__, attempt)
            if job.stop.wait(min(_RETRY_BASE**attempt, 20)):
                raise DownloadStopped from exc
        except OSError as exc:
            raise DownloadFailed(f"Model Lab can't write {part}: {exc.strerror or exc}") from exc
    if not _matches(part, file, job):
        part.unlink(missing_ok=True)
        raise DownloadFailed(
            f"{file.path} does not match the hash published by Hugging Face, so it was deleted. "
            "Resume to try again."
        )
    part.replace(final)


def _transfer(
    http: httpx.Client, job: _Job, file: hub.RemoteFile, part: Path, url: str, token: str | None
) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have > file.size:
        part.unlink()
        have = 0
    job.progress(file.path, have)
    if have == file.size:
        part.touch()
        return
    headers = {**hub.auth_headers(token), "Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with http.stream("GET", url, headers=headers) as response:
        if response.status_code == 416:
            part.unlink(missing_ok=True)
            raise httpx.RemoteProtocolError("range refused")
        if response.status_code >= 500:
            raise httpx.RemoteProtocolError(f"server error {response.status_code}")
        hub.raise_for_access(response, job.repo_id, bool(token))
        resumed = response.status_code == 206 and have > 0
        if not resumed:
            have = 0
        with open(part, "ab" if resumed else "wb") as out:
            for chunk in response.iter_bytes(_CHUNK):
                if job.stop.is_set():
                    raise DownloadStopped
                out.write(chunk)
                have += len(chunk)
                job.progress(file.path, have)
    if have != file.size:
        raise httpx.RemoteProtocolError(f"got {have} of {file.size} bytes")


def _matches(path: Path, file: hub.RemoteFile, job: _Job) -> bool:
    """Check a finished file against the SHA-256 (large files) or git hash (small files)."""
    if file.sha256:
        digest = hashlib.sha256()
        expected = file.sha256
    elif file.git_sha1:
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {file.size}\0".encode())
        expected = file.git_sha1
    else:
        return path.stat().st_size == file.size
    with open(path, "rb") as data:
        while chunk := data.read(_CHUNK * 4):
            if job.stop.is_set():
                raise DownloadStopped
            digest.update(chunk)
    return digest.hexdigest() == expected


def _write_manifest(job: _Job) -> None:
    """Record where the files came from, next to the files. Several GGUF choices can share one folder."""
    path = job.target / MANIFEST
    try:
        files = json.loads(path.read_text(encoding="utf-8")).get("files", {})
    except (OSError, ValueError, AttributeError):
        files = {}
    files.update({f.path: {"size": f.size, "sha256": f.sha256, "git_sha1": f.git_sha1} for f in job.files})
    path.write_text(
        json.dumps(
            {
                "source": "huggingface",
                "repo_id": job.repo_id,
                "revision": job.revision,
                "license": job.license,
                "downloaded_at": now(),
                "files": files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def weight_files(target: Path, files: list[dict[str, Any]]) -> list[Path]:
    """The path or paths to import from a finished download."""
    ggufs = [f["path"] for f in files if f["path"].lower().endswith(".gguf")]
    return [target / sorted(ggufs)[0]] if ggufs else [target]
