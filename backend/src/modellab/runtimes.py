"""Find or install llama.cpp.

The version is pinned in runtimes.json together with the SHA-256 that GitHub publishes for each file, so
every installation runs the same engine and a tampered or broken download is never unpacked.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Any

from .events import EventBus
from .inference.base import VC_RUNTIME_HINT
from .install import File, Installer, InstallError, Job, check_space, fetch_all, unpack
from .paths import AppPaths
from .settings import Settings

log = logging.getLogger(__name__)

_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


class LlamaRuntime:
    def __init__(self, paths: AppPaths, settings: Settings, events: EventBus):
        self._paths = paths
        self._settings = settings
        manifest = resources.files("modellab") / "runtimes.json"
        self.pinned = json.loads(manifest.read_text(encoding="utf-8"))["llama.cpp"]
        self._versions: dict[tuple[str, float], str | None] = {}
        self.installer = Installer("llama.cpp", events)

    # -- finding ------------------------------------------------------------------------------------

    def find(self) -> tuple[Path, str] | None:
        """Return (server, where it came from). A path chosen in Settings wins."""
        chosen = self._settings.get("llama_server_path")
        if chosen and Path(chosen).is_file():
            return Path(chosen), "settings"
        installed = self._paths.runtimes.glob("llama.cpp-*/installed.json")
        for marker in sorted(installed, key=lambda m: m.stat().st_mtime, reverse=True):  # the newest wins
            if server := next(marker.parent.rglob(_EXE), None):
                return server, "installed"
        on_path = shutil.which("llama-server")
        return (Path(on_path), "path") if on_path else None

    def version(self, server: Path) -> str | None:
        """Ask the program itself. Cached until the file changes."""
        key = (str(server), server.stat().st_mtime)
        if key not in self._versions:
            self._versions[key] = _parse_version(_ask(server, "--version"))
        return self._versions[key]

    def graphics_cards(self, server: Path) -> list[str]:
        """The cards this build can really use, by its own account. Empty when it runs on the processor,
        which also happens when a CUDA library is missing or the driver is too old for it.
        """
        return re.findall(r"^\s+\S+: (.+) \(\d+ MiB, \d+ MiB free\)", _ask(server, "--list-devices"), re.M)

    def _is_recommended(self, server: Path, package_key: str | None) -> bool:
        wanted = {"build": self.pinned["build"], "package": package_key}
        for marker in self._paths.runtimes.glob("llama.cpp-*/installed.json"):
            if server.is_relative_to(marker.parent):
                return json.loads(marker.read_text(encoding="utf-8")) == wanted
        return False

    def status(self, llama_build: str) -> dict[str, Any]:
        found = self.find()
        package_key = self._package_key(llama_build)
        package = self.pinned["packages"].get(package_key) if package_key else None
        return {
            "installed": found is not None,
            "path": str(found[0]) if found else None,
            "origin": found[1] if found else None,
            "version": self.version(found[0]) if found else None,
            "pinned": {k: self.pinned[k] for k in ("release", "build", "source", "license")},
            "is_recommended": found is not None and self._is_recommended(found[0], package_key),
            "recommended": {
                "key": package_key,
                "label": package["label"],
                "download": sum(f["size"] for f in package["files"]),
            }
            if package
            else None,
            "progress": self.installer.progress,
        }

    def _package_key(self, llama_build: str) -> str | None:
        system = {"win32": "windows", "linux": "linux", "darwin": "macos"}.get(sys.platform)
        machine = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(
            platform.machine().lower()
        )
        for build in (llama_build, "cpu"):
            key = f"{system}-{machine}-{build}"
            if key in self.pinned["packages"]:
                return key
        return None

    # -- installing ---------------------------------------------------------------------------------

    def install(self, llama_build: str) -> None:
        key = self._package_key(llama_build)
        if key is None:
            raise InstallError(
                "There is no ready-made llama.cpp for this system. "
                "Build it yourself and choose llama-server in Settings."
            )
        files = [
            File(self.pinned["base_url"] + f["name"], f["sha256"], f["size"])
            for f in self.pinned["packages"][key]["files"]
        ]
        total = sum(f.size for f in files)
        self.installer.start(lambda job: self._install(job, key, files, total), total, lambda: None)

    def _install(self, job: Job, key: str, files: list[File], total: int) -> None:
        runtimes = self._paths.runtimes
        check_space(runtimes, total * 4)  # the CUDA libraries grow to three times their size
        archives = fetch_all(files, runtimes / ".downloads", job)
        staging = runtimes / ".staging-llama"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        for position, archive in enumerate(archives):
            job.unpacking(position / len(archives))
            unpack(archive, staging)
        server = next(staging.rglob(_EXE), None)
        if server is None:
            raise InstallError("The llama.cpp package doesn't contain llama-server.")
        # The CUDA DLLs come in their own archive and must sit beside the program.
        for dll in list(staging.rglob("*.dll")):
            if dll.parent != server.parent:
                dll.replace(server.parent / dll.name)
        if os.name != "nt":
            for program in server.parent.iterdir():
                if program.is_file() and program.name.startswith("llama-"):
                    program.chmod(0o755)
        (staging / "installed.json").write_text(
            json.dumps({"build": self.pinned["build"], "package": key}), encoding="utf-8"
        )
        target = runtimes / f"llama.cpp-{self.pinned['build']}-{key}"
        shutil.rmtree(target, ignore_errors=True)
        staging.replace(target)
        for archive in archives:
            archive.unlink(missing_ok=True)
        if self.version(next(target.rglob(_EXE))) is None:
            hint = " " + VC_RUNTIME_HINT if os.name == "nt" else ""
            raise InstallError(f"llama.cpp was unpacked but doesn't start.{hint}")


def _ask(server: Path, flag: str) -> str:
    """What llama-server prints for one of its informational flags."""
    try:
        done = subprocess.run(
            [str(server), flag],
            capture_output=True,
            timeout=60,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("llama-server %s failed: %s", flag, exc)
        return ""
    return (done.stdout + done.stderr).decode("utf-8", "replace")


def _parse_version(text: str) -> str | None:
    """`version: 1.1.1 (build 12977, commit 1579b02)`, or `version: 6500 (abc1234)` in older builds."""
    match = re.search(r"version:\s*(\S+)(?:\s*\((?:build\s+(\d+),\s*)?(?:commit\s+)?([0-9a-f]+)?)?", text)
    if not match:
        return None
    number, build, commit = match.groups()
    if build and int(build) > 1:
        return f"{number} (b{build})"
    return f"{number} ({commit})" if commit else number
