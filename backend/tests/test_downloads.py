"""Downloading, against a small local server that behaves like Hugging Face."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from conftest import until, write_safetensors

from modellab.models import downloads as downloads_module
from modellab.models import hub
from modellab.services import Services

COMMIT = "c" * 40


class FakeHub:
    def __init__(self, files: dict[str, bytes], **info):
        self.files = files
        self.info = info
        self.requests: list[tuple[str, str | None]] = []
        self.break_after: dict[str, int] = {}  # drop the connection once after this many bytes
        self.corrupt: set[str] = set()
        self.hold = threading.Event()
        self.hold.set()
        hub_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_GET(self):
                hub_self.requests.append((self.path, self.headers.get("Range")))
                if self.path.startswith("/api/models/"):
                    return self._send(200, json.dumps(hub_self.describe()).encode())
                name = self.path.split(f"/resolve/{COMMIT}/")[-1]
                data = hub_self.files.get(name)
                if data is None:
                    return self._send(404, b"{}")
                if name in hub_self.corrupt:
                    data = b"x" + data[1:]
                start = 0
                match = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range") or "")
                if match:
                    start = int(match.group(1))
                body = data[start:]
                self.send_response(206 if match else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                cut = hub_self.break_after.pop(name, None)
                if cut is not None:
                    self.wfile.write(body[:cut])
                    self.wfile.flush()
                    self.close_connection = True
                    self.connection.close()
                    return None
                for i in range(0, len(body), 65536):
                    hub_self.hold.wait(10)
                    self.wfile.write(body[i : i + 65536])
                return None

            def _send(self, code: int, body: bytes):
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def describe(self) -> dict:
        siblings = []
        for name, data in self.files.items():
            entry = {"rfilename": name, "size": len(data)}
            if len(data) > 1000:
                entry["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            else:
                entry["blobId"] = hashlib.sha1(
                    f"blob {len(data)}\0".encode() + data, usedforsecurity=False
                ).hexdigest()
            siblings.append(entry)
        return {
            "id": "acme/tiny-base",
            "sha": COMMIT,
            "siblings": siblings,
            "cardData": {"license": "mit"},
            **self.info,
        }

    def close(self):
        self.hold.set()
        self.server.shutdown()


@pytest.fixture
def weights(tmp_path: Path) -> bytes:
    path = tmp_path / "w.safetensors"
    write_safetensors(path, {"w": ("BF16", [1000, 1000], 2_000_000)})
    return path.read_bytes()


@pytest.fixture
def fake(weights: bytes, monkeypatch: pytest.MonkeyPatch):
    server = FakeHub(
        {
            "model.safetensors": weights,
            "config.json": b'{"architectures": ["LlamaForCausalLM"]}',
            "tokenizer.json": b"{}",
            "README.md": b"# tiny",
            "evil.py": b"print('no')",
            "pytorch_model.bin": b"p" * 5000,
            "onnx/model.onnx": b"o" * 9000,
            "../escape.json": b"{}",
        }
    )
    monkeypatch.setattr(hub, "HUB", server.url)
    monkeypatch.setattr(downloads_module, "_DISK_MARGIN", 0)
    yield server
    server.close()


def test_plan_takes_only_what_is_needed(fake: FakeHub):
    repo = hub.look_up("acme/tiny-base")
    assert repo.revision == COMMIT
    assert repo.license == "mit"
    (choice,) = repo.choices
    assert {f.path for f in choice.files} == {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "README.md",
    }
    assert repo.total_bytes > choice.size


def test_gguf_repository_groups_split_files(fake: FakeHub):
    fake.files = {
        "Tiny.Q4_K_M.gguf": b"g" * 2000,
        "Tiny.Q8_0-00001-of-00002.gguf": b"g" * 3000,
        "Tiny.Q8_0-00002-of-00002.gguf": b"g" * 3000,
        "mmproj-Tiny.gguf": b"g" * 2000,
        "README.md": b"# x",
    }
    repo = hub.look_up("acme/tiny-base")
    assert [(c.label, len(c.files)) for c in repo.choices] == [("Q4_K_M", 2), ("Q8_0", 3)]


def test_pickle_only_repository_is_refused(fake: FakeHub):
    fake.files = {"pytorch_model.bin": b"p" * 5000, "config.json": b"{}"}
    with pytest.raises(hub.HubError, match="pickle"):
        hub.look_up("acme/tiny-base")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Qwen/Qwen3-4B-Base", ("Qwen/Qwen3-4B-Base", "main")),
        (" https://huggingface.co/Qwen/Qwen3-4B-Base ", ("Qwen/Qwen3-4B-Base", "main")),
        ("https://huggingface.co/a/b/tree/v2?x=1", ("a/b", "v2")),
        ("a/b@abc123", ("a/b", "abc123")),
    ],
)
def test_references(text: str, expected: tuple[str, str]):
    assert hub.parse_reference(text) == expected


@pytest.mark.parametrize("text", ["", "justname", "a/../b", "a/b@../x", "https://example.com/a/b", "a/b c"])
def test_bad_references(text: str):
    with pytest.raises(hub.HubError):
        hub.parse_reference(text)


def files_in(folder: str) -> set[str]:
    root = Path(folder)
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def read(folder: str, name: str) -> bytes:
    return (Path(folder) / name).read_bytes()


async def start(lab: Services) -> str:
    repo = hub.look_up("acme/tiny-base")
    return lab.downloads.start(repo, repo.choices[0], lab.settings.models_dir)["id"]


async def test_download_verifies_imports_and_records_origin(lab: Services, fake: FakeHub, weights: bytes):
    download_id = await start(lab)
    await until(lambda: lab.downloads.get(download_id)["state"] == "done" and lab.library.list())
    (model,) = lab.library.list()
    assert (model["name"], model["repo_id"], model["revision"]) == ("tiny-base", "acme/tiny-base", COMMIT)
    assert (model["license"], model["param_count"], model["managed"]) == ("mit", 1_000_000, True)
    expected = {"model.safetensors", "config.json", "tokenizer.json", "README.md", ".modellab.json"}
    assert files_in(model["location"]) == expected  # no scripts, no pickles, no leftovers
    assert read(model["location"], "model.safetensors") == weights


async def test_dropped_connection_continues_where_it_stopped(
    lab: Services, fake: FakeHub, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(downloads_module, "_RETRY_BASE", 0.0)
    fake.break_after["model.safetensors"] = 1_500_000
    download_id = await start(lab)
    await until(lambda: lab.downloads.get(download_id)["state"] in ("done", "failed"), timeout=20)
    assert lab.downloads.get(download_id)["state"] == "done"
    ranges = [r for path, r in fake.requests if path.endswith("model.safetensors")]
    assert ranges[0] is None
    assert int(ranges[1].removeprefix("bytes=").removesuffix("-")) > 0


async def test_stop_and_resume(lab: Services, fake: FakeHub, weights: bytes):
    fake.hold.clear()
    download_id = await start(lab)
    await until(lambda: lab.downloads.get(download_id)["state"] == "running")
    lab.downloads.stop(download_id)
    fake.hold.set()
    await until(lambda: lab.downloads.get(download_id)["state"] == "stopped")
    assert lab.library.list() == []
    await until(lambda: download_id not in lab.downloads._tasks)
    lab.downloads.resume(download_id)
    await until(lambda: lab.downloads.get(download_id)["state"] == "done" and lab.library.list())


async def test_wrong_hash_is_never_kept(lab: Services, fake: FakeHub):
    fake.corrupt.add("model.safetensors")
    download_id = await start(lab)
    await until(lambda: lab.downloads.get(download_id)["state"] == "failed")
    assert "does not match the hash" in lab.downloads.get(download_id)["error"]
    kept = files_in(lab.downloads.get(download_id)["target_dir"])
    assert not {name for name in kept if name.startswith("model.safetensors")}
    assert lab.library.list() == []


async def test_full_disk_is_noticed_before_downloading(
    lab: Services, fake: FakeHub, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(downloads_module, "_DISK_MARGIN", 10**18)
    download_id = await start(lab)
    await until(lambda: lab.downloads.get(download_id)["state"] == "failed")
    assert "Not enough space" in lab.downloads.get(download_id)["error"]
    assert not any("/resolve/" in path and "model.safetensors" in path for path, _ in fake.requests)


async def test_only_managed_files_can_be_deleted(lab: Services, fake: FakeHub, gguf_file: Path):
    from modellab.models.library import LibraryError

    download_id = await start(lab)
    await until(lambda: lab.downloads.get(download_id)["state"] == "done" and lab.library.list())
    (downloaded,) = lab.library.list()
    own = lab.library.add_path(gguf_file)
    with pytest.raises(LibraryError, match="didn't download"):
        lab.library.remove(own["id"], delete_files=True)
    assert gguf_file.name in files_in(str(gguf_file.parent))
    lab.library.remove(downloaded["id"], delete_files=True)
    assert files_in(str(lab.settings.models_dir)) == set()
