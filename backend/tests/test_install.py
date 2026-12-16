"""Installing the engines: llama.cpp and PyTorch."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata, resources
from pathlib import Path

import pytest
from conftest import until

from modellab import install, pytorch, runtimes
from modellab.install import File, InstallError
from modellab.services import Services

LLAMA_SERVER = """#!/bin/sh
case $1 in
  --version) echo 'version: 1.1.1 (build 12977, commit 1579b02)' ;;
  --list-devices) printf 'Available devices:\\n  CUDA0: GeForce RTX 5090 (32606 MiB, 31000 MiB free)\\n' ;;
esac
"""


class Packages:
    """A server that can continue a download, and can break a connection in the middle."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.ranges: list[str | None] = []
        self.break_after: int | None = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = outer.files.get(self.path.lstrip("/"))
                if body is None:
                    self.send_error(404)
                    return
                wanted = self.headers.get("Range")
                outer.ranges.append(wanted)
                start = int(re.findall(r"\d+", wanted)[0]) if wanted else 0
                self.send_response(206 if wanted else 200)
                self.send_header("Content-Length", str(len(body) - start))
                self.end_headers()
                if outer.break_after is not None:
                    self.wfile.write(body[start : start + outer.break_after])
                    outer.break_after = None
                    self.close_connection = True
                    return
                self.wfile.write(body[start:])

            def log_message(self, *_: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def add(self, name: str, body: bytes) -> File:
        self.files[name] = body
        return File(self.url + name, hashlib.sha256(body).hexdigest(), len(body))

    def close(self) -> None:
        self._server.shutdown()


@pytest.fixture
def packages():
    server = Packages()
    yield server
    server.close()


def zipped(files: dict[str, str]) -> bytes:
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return raw.getvalue()


def failure(installer: install.Installer):
    return lambda: (
        installer.progress and installer.progress["state"] == "failed" and installer.progress["error"]
    )


# -- llama.cpp ----------------------------------------------------------------------------------------


@pytest.fixture
def llama(lab: Services, packages: Packages, monkeypatch: pytest.MonkeyPatch):
    """The real installer, with a small package from the server above."""
    files = [
        packages.add("engine.zip", zipped({"build/bin/llama-server": LLAMA_SERVER})),
        packages.add("dlls.zip", zipped({"cublas64_13.dll": "dll"})),
    ]
    entries = [{"name": f.name, "size": f.size, "sha256": f.sha256} for f in files]
    package = {"label": "x", "files": entries}
    pinned = {**lab.runtime.pinned, "base_url": packages.url, "packages": {"test": package}}
    monkeypatch.setattr(lab.runtime, "pinned", pinned)
    monkeypatch.setattr(lab.runtime, "_package_key", lambda build: "test")
    monkeypatch.setattr(runtimes.shutil, "which", lambda name: None)
    return entries


@pytest.mark.skipif(os.name == "nt", reason="the stand-in is a shell script")
async def test_llama_is_installed(lab: Services, llama, monkeypatch: pytest.MonkeyPatch):
    assert lab.runtime.find() is None
    lab.runtime.install("cpu")
    server, origin = await until(lab.runtime.find)
    await until(lambda: not lab.runtime.installer.running)
    assert origin == "installed"
    assert lab.runtime.version(server) == "1.1.1 (b12977)"
    assert (server.parent / "cublas64_13.dll").exists()  # the DLLs end up beside the program
    assert lab.runtime.graphics_cards(server) == ["GeForce RTX 5090"]
    assert not any((lab.paths.runtimes / ".downloads").iterdir())
    status = lab.runtime.status("cpu")
    assert (status["is_recommended"], status["recommended"]["label"]) == (True, "x")
    monkeypatch.setattr(lab.runtime, "_package_key", lambda build: "another")  # after a driver update
    assert lab.runtime.status("cuda13")["is_recommended"] is False


async def test_a_tampered_package_is_not_installed(lab: Services, llama):
    llama[0]["sha256"] = "0" * 64
    lab.runtime.install("cpu")
    assert "does not match its published hash" in await until(failure(lab.runtime.installer))
    assert lab.runtime.find() is None


async def test_a_missing_package_is_explained(lab: Services, llama, packages: Packages):
    del packages.files["dlls.zip"]
    lab.runtime.install("cpu")
    assert "error 404 for dlls.zip" in await until(failure(lab.runtime.installer))


def test_the_newest_installation_is_used(lab: Services):
    for age, name in enumerate(("windows-x64-cuda13", "windows-x64-vulkan")):  # newest first
        folder = lab.paths.runtimes / f"llama.cpp-b12977-{name}"
        folder.mkdir(parents=True)
        (folder / runtimes._EXE).write_bytes(b"")
        (folder / "installed.json").write_text("{}")
        os.utime(folder / "installed.json", (1000 - age, 1000 - age))
    server, origin = lab.runtime.find()
    assert (server.parent.name, origin) == ("llama.cpp-b12977-windows-x64-cuda13", "installed")


# -- downloads ----------------------------------------------------------------------------------------


def job() -> install.Job:
    return install.Job(lambda **_: None, 1)


def test_a_download_continues_after_a_broken_connection(
    packages: Packages, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(install, "_RETRY_BASE", 0.01)
    file = packages.add("big.bin", os.urandom(3_000_000))
    packages.break_after = 2_500_000
    (path,) = install.fetch_all([file], tmp_path, job())
    assert path.read_bytes() == packages.files["big.bin"]
    assert packages.ranges == [None, f"bytes={2 * 1024**2}-"]  # what arrived in full pieces is kept


def test_a_stopped_download_continues_next_time(packages: Packages, tmp_path: Path):
    file = packages.add("big.bin", os.urandom(300_000))
    (tmp_path / "big.bin.part").write_bytes(packages.files["big.bin"][:120_000])
    stopped = job()
    stopped.stop.set()
    with pytest.raises(install.Stopped):
        install.fetch_all([file], tmp_path, stopped)
    (path,) = install.fetch_all([file], tmp_path, job())
    assert packages.ranges == ["bytes=120000-"]
    assert path.read_bytes() == packages.files["big.bin"]
    assert install.fetch_all([file], tmp_path, job()) == [path]  # finished files are only checked
    assert len(packages.ranges) == 1


@pytest.mark.parametrize("name", ["../evil.exe", "/abs/evil", "C:/evil", "a/../../evil", "..\\evil"])
def test_archives_cannot_write_elsewhere(tmp_path: Path, name: str):
    for kind in ("a.zip", "a.whl"):
        (tmp_path / kind).write_bytes(zipped({name: "x"}))
    (tmp_path / "out").mkdir()
    with pytest.raises(InstallError):
        install.unpack(tmp_path / "a.zip", tmp_path / "out")
    with pytest.raises(InstallError):
        pytorch.unpack_wheel(tmp_path / "a.whl", tmp_path / "out", job())


# -- PyTorch ------------------------------------------------------------------------------------------


@pytest.fixture
def torch(lab: Services, packages: Packages, monkeypatch: pytest.MonkeyPatch):
    """The real installer with two tiny wheels, on a computer whose Python has no PyTorch."""
    monkeypatch.setattr(pytorch, "_version", lambda name: None)
    monkeypatch.setattr(pytorch, "check_space", lambda folder, needed: None)
    for name, version in (("torch", "2.15.0"), ("transformers", "5.27.1")):
        wheel = zipped(
            {
                f"{name}/__init__.py": f"__version__ = '{version}'",
                f"{name}-{version}.dist-info/METADATA": f"Name: {name}\nVersion: {version}\n",
                f"{name}-{version}.data/purelib/{name}/extra.py": "",
                f"{name}-{version}.data/scripts/{name}.exe": "not needed",
                f"{name}/include/header.h": "not needed",
            }
        )
        lab.pytorch._files.append(packages.add(f"{name}-{version}-py3-none-any.whl", wheel))
    return lab.pytorch


async def test_pytorch_is_installed_used_and_removed(lab: Services, torch):
    del torch._files[:-2]  # only the two from above, on Windows as well
    assert torch.status()["origin"] is None and torch.site is None
    done = []
    torch.install(then=lambda: done.append(True))
    await until(lambda: done)
    assert torch.status()["origin"] == "installed"
    assert torch.versions() == {"torch": "2.15.0", "transformers": "5.27.1"}
    files = {p.relative_to(torch.site).as_posix() for p in torch.site.rglob("*") if p.is_file()}
    assert {"torch/__init__.py", "torch/extra.py"} <= files
    assert not any(f.startswith("torch") and f.endswith((".exe", ".h")) for f in files)
    torch.remove()
    assert torch.status()["origin"] is None
    assert not list(lab.paths.runtimes.glob("pytorch-*"))


def test_the_pinned_pytorch_matches_the_lock_file():
    """`scripts/pin-pytorch.py` has to run whenever uv.lock changes."""
    pinned = json.loads((resources.files("modellab") / "pytorch.json").read_text(encoding="utf-8"))
    lock = (Path(__file__).parent.parent / "uv.lock").read_text(encoding="utf-8")
    for file in pinned["files"]:
        assert file["sha256"] in lock, file["url"]
    for name in ("torch", "transformers"):
        assert f'name = "{name}"\nversion = "{pinned["versions"][name]}"' in lock


def test_versions_come_from_this_environment_first(lab: Services):
    try:
        here = metadata.version("torch")
    except metadata.PackageNotFoundError:
        here = None
    assert lab.pytorch.versions()["torch"] == here
