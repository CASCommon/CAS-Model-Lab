"""The command line, and the handshake between the desktop window and the backend."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest


def command(data: Path, *args: str) -> list[str]:
    return [sys.executable, "-m", "modellab", "--data-dir", str(data), *args]


def run(data: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PATH": str(data), "PYTHONUTF8": "1"}  # an empty PATH hides an installed llama.cpp
    return subprocess.run(command(data, *args), capture_output=True, text=True, encoding="utf-8", env=env)


def test_import_and_list(tmp_path: Path, gguf_file: Path):
    data = tmp_path / "data"
    added = run(data, "import", str(gguf_file.parent))
    assert (added.returncode, "Tiny-Test-Base" in added.stdout) == (0, True), added.stderr
    listed = run(data, "models")
    assert "Q4_K_M" in listed.stdout and "base" in listed.stdout
    missing = run(data, "import", str(tmp_path / "nope"))
    assert missing.returncode == 1 and "Nothing was found" in missing.stderr
    assert run(data, "bench", "unknown-model").returncode == 1


def test_doctor_says_what_is_missing(tmp_path: Path):
    report = run(tmp_path / "data", "doctor")
    assert report.returncode == 1, report.stderr
    assert "llama.cpp   not installed" in report.stdout
    assert "Data        " in report.stdout


def test_a_damaged_database_is_explained(tmp_path: Path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "modellab.db").write_bytes(b"this is not a database, just text" * 50)
    for args in (("models",), ("serve",)):
        refused = run(tmp_path / "data", *args)
        assert refused.returncode == 4
        assert f"can't use its data folder {tmp_path / 'data'}" in refused.stderr


@pytest.fixture
def managed(tmp_path: Path):
    """Started the way the desktop window does it: the key goes through stdin, the port comes back."""
    process = subprocess.Popen(
        command(tmp_path / "data", "serve", "--managed"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    process.stdin.write(json.dumps({"key": "from-the-window"}) + "\n")
    process.stdin.flush()
    yield process
    process.kill()
    process.wait()
    process.stdout.close()


def test_handshake_and_shutdown(managed: subprocess.Popen, tmp_path: Path):
    ready = json.loads(managed.stdout.readline())
    assert ready["event"] == "ready"
    address = f"http://127.0.0.1:{ready['port']}/api/status"
    with httpx.Client(trust_env=False) as http:
        assert http.get(address).status_code == 401
        answer = http.get(address, headers={"Authorization": "Bearer from-the-window"})
    assert answer.json()["data_dir"] == str(tmp_path / "data")

    second = subprocess.run(
        command(tmp_path / "data", "serve", "--managed"),
        input='{"key": "x"}\n',
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    told = json.loads(second.stdout)
    assert (told["event"], second.returncode) == ("error", 3)
    assert "already running" in told["message"]
    assert "already running" in run(tmp_path / "data", "models").stderr

    managed.stdin.close()  # the window is gone, for whatever reason
    assert managed.wait(20) == 0
