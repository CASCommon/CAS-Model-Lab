"""PyTorch and Transformers, which run the original Hugging Face weights.

They take 3 GB, so the app comes without them and installs them on request. pytorch.json pins every package
with its hash. They go into a folder of their own, which only the process that runs the model can see.

When Model Lab runs from source, they can also be part of its Python environment (`uv sync --extra
transformers`). That one is then used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import shutil
import sys
import zipfile
from importlib import metadata, resources
from pathlib import Path
from typing import Any

from .events import EventBus
from .install import File, Installer, InstallError, Job, check_member, check_space, fetch_all, long_path
from .paths import AppPaths

log = logging.getLogger(__name__)

_PACKAGES = ("torch", "transformers")
# Thousands of small files that are only needed to compile extensions for PyTorch.
_SKIP = ("torch/include/", "torch/share/", "torch/test/")


class TorchSupport:
    def __init__(self, paths: AppPaths, events: EventBus):
        self._paths = paths
        manifest = json.loads((resources.files("modellab") / "pytorch.json").read_text(encoding="utf-8"))
        self._pinned = manifest["versions"]
        self._files = (
            [File(**f) for f in manifest["files"]] if _matches_this_computer(manifest["built_for"]) else []
        )
        self._unpacked: int = manifest["unpacked"]
        fingerprint = hashlib.sha256("".join(f.sha256 for f in self._files).encode()).hexdigest()[:8]
        self._folder = paths.runtimes / f"pytorch-{self._pinned['torch'].split('+')[0]}-{fingerprint}"
        self.installer = Installer("pytorch", events)

    @property
    def site(self) -> Path | None:
        """The folder to add to the import path, or None when it isn't installed or not needed."""
        return self._folder / "site" if (self._folder / "installed.json").is_file() else None

    def versions(self) -> dict[str, str | None]:
        """What is there, wherever it is."""
        found = {name: _version(name) for name in _PACKAGES}
        if all(found.values()) or self.site is None:
            return found
        here = {d.name: d.version for d in metadata.distributions(path=[str(self.site)])}
        return {name: here.get(name) for name in _PACKAGES}

    def status(self) -> dict[str, Any]:
        return {
            "origin": "environment" if all(map(_version, _PACKAGES)) else "installed" if self.site else None,
            "versions": self.versions(),
            "pinned": self._pinned,
            "recommended": {
                "download": self._download_size,
                "disk": self._unpacked,
                "disk_while_installing": self._download_size + self._unpacked,
            }
            if self._files
            else None,
            "progress": self.installer.progress,
        }

    @property
    def _download_size(self) -> int:
        return sum(f.size for f in self._files)

    # -- installing ---------------------------------------------------------------------------------

    def install(self, then: Any) -> None:
        if not self._files:
            raise InstallError("PyTorch can't be installed from here on this system. See the documentation.")
        self.installer.start(self._install, self._download_size, then)

    def _install(self, job: Job) -> None:
        downloads = self._paths.runtimes / ".downloads"
        downloads.mkdir(parents=True, exist_ok=True)
        present = sum(p.stat().st_size for p in downloads.iterdir() if p.is_file())
        check_space(downloads, self._download_size - min(present, self._download_size) + self._unpacked)
        wheels = fetch_all(self._files, downloads, job)

        staging = self._paths.runtimes / ".staging-pytorch"
        shutil.rmtree(long_path(staging), ignore_errors=True)
        site = staging / "site"
        site.mkdir(parents=True)
        for done, wheel in zip(_running_share(self._files), wheels, strict=True):
            job.unpacking(done)
            unpack_wheel(wheel, site, job)
        (staging / "installed.json").write_text(json.dumps({"versions": self._pinned}), encoding="utf-8")
        shutil.rmtree(long_path(self._folder), ignore_errors=True)
        staging.replace(self._folder)
        for wheel in wheels:
            wheel.unlink(missing_ok=True)
        self._remove_others()

    def _remove_others(self) -> None:
        """An update of Model Lab can bring another PyTorch. The one before would only take up space."""
        for old in self._paths.runtimes.glob("pytorch-*"):
            if old != self._folder:
                shutil.rmtree(long_path(old), ignore_errors=True)

    def remove(self) -> None:
        self._remove_others()
        shutil.rmtree(long_path(self._folder), ignore_errors=True)


def unpack_wheel(wheel: Path, site: Path, job: Job) -> None:
    """Put the importable part of a wheel into a folder. Its programs and headers stay out."""
    root = long_path(site)
    with zipfile.ZipFile(wheel) as zipped:
        for info in zipped.infolist():
            job.check()
            check_member(info.filename)
            if info.is_dir() or info.filename.startswith(_SKIP) or info.filename.endswith(".lib"):
                continue
            parts = info.filename.split("/")
            if parts[0].endswith(".data"):
                if parts[1] not in ("purelib", "platlib"):
                    continue
                parts = parts[2:]
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)


def _running_share(files: list[File]) -> list[float]:
    """How much of the unpacking is done before each file. PyTorch itself is nearly all of it."""
    total, before, shares = sum(f.size for f in files), 0, []
    for file in files:
        shares.append(before / total)
        before += file.size
    return shares


def _matches_this_computer(built_for: dict[str, str]) -> bool:
    return (
        sys.platform == built_for["platform"]
        and platform.machine().lower() in ("amd64", "x86_64")
        and f"{sys.version_info.major}.{sys.version_info.minor}" == built_for["python"]
    )


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
