"""The HTTP API: who may call it, and the main flows through it."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from conftest import ScriptedEngine
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from modellab.api import create_app
from modellab.paths import AppPaths

KEY = "test-key"
PORT = 18999
BASE = f"http://127.0.0.1:{PORT}"
AUTH = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture
def client(tmp_path: Path, scripted: type[ScriptedEngine]):
    interface = tmp_path / "dist"
    interface.mkdir()
    (interface / "index.html").write_text("<title>Model Lab</title>")
    app = create_app(AppPaths(tmp_path / "data"), KEY, PORT, interface)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        yield client


def wait_for_run(client: TestClient, run_id: str, states=("done",), timeout: float = 15) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["state"] in states:
            return run
        time.sleep(0.02)
    raise AssertionError(f"the run is still {run['state']}")


# -- access -------------------------------------------------------------------------------------------


def test_key_is_required(client: TestClient):
    assert client.get("/api/status").status_code == 200
    for bad in ("", "Bearer ", "Bearer wrong", f"Basic {KEY}"):
        assert client.get("/api/status", headers={"Authorization": bad}).status_code == 401


def test_other_hosts_are_refused(client: TestClient):
    """A web page could point its own domain at 127.0.0.1. The Host header gives it away."""
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 421
    assert client.get("/api/status", headers={"Host": f"localhost:{PORT}"}).status_code == 200


def test_only_the_app_may_call_from_a_page(client: TestClient):
    ask = {"Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "authorization"}
    good = client.options("/api/status", headers={"Origin": "http://tauri.localhost", **ask})
    assert good.headers.get("access-control-allow-origin") == "http://tauri.localhost"
    bad = client.options("/api/status", headers={"Origin": "https://evil.example", **ask})
    assert "access-control-allow-origin" not in bad.headers


def test_refused_calls_still_reach_the_app(client: TestClient):
    """Without these headers the browser would hide the reason from the interface."""
    answer = client.get("/api/status", headers={"Authorization": "", "Origin": "http://tauri.localhost"})
    assert answer.status_code == 401
    assert answer.headers["access-control-allow-origin"] == "http://tauri.localhost"


def test_event_feed_needs_the_key_and_a_known_origin(client: TestClient):
    good = ["modellab", f"key.{KEY}"]
    host = {"Host": f"127.0.0.1:{PORT}"}
    # The test client writes into the headers it is given, so every call gets its own copy.
    with client.websocket_connect("/api/events", subprotocols=good, headers=dict(host)) as socket:
        assert socket.accepted_subprotocol == "modellab"
    for protocols, headers in (
        (["modellab"], host),
        (["modellab", "key.wrong"], host),
        (good, {**host, "Origin": "https://evil.example"}),
        (good, {"Host": "evil.example"}),
    ):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/api/events", subprotocols=protocols, headers=dict(headers)
            ) as socket:
                socket.receive_text()


def test_the_web_framework_reports_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")  # would add exporters by itself
    app = create_app(AppPaths(tmp_path), KEY, PORT)
    switches = {name: value for name, value in app._telemetry.items() if isinstance(value, bool)}
    assert len(switches) >= 5 and not any(switches.values())


def test_interface_is_served_without_the_key(client: TestClient):
    answer = client.get("/", headers={"Authorization": ""})
    assert "Model Lab" in answer.text
    assert client.get("/../data/modellab.db").status_code == 404


# -- flows --------------------------------------------------------------------------------------------


def import_model(client: TestClient, path: Path) -> dict:
    found = client.post("/api/models/scan", json={"path": f'"{path.parent}"'}).json()
    answer = client.post("/api/models/import", json={"paths": [f["path"] for f in found]}).json()
    assert answer["failed"] == []
    return answer["imported"][0]


def test_import_change_and_remove(client: TestClient, gguf_file: Path):
    model = import_model(client, gguf_file)
    assert client.post("/api/models/scan", json={"path": str(gguf_file)}).json()[0]["imported"] is True
    assert client.get("/api/models/files").json() == {model["id"]: True}

    changed = client.patch(f"/api/models/{model['id']}", json={"variant_override": "instruct"}).json()
    assert (changed["variant"], changed["detected_variant"]) == ("instruct", "base")
    back = client.patch(f"/api/models/{model['id']}", json={"variant_override": "detected"}).json()
    assert back["variant"] == "base"

    assert import_model(client, gguf_file)["id"] == model["id"]  # importing again doesn't duplicate
    client.delete(f"/api/models/{model['id']}")
    assert client.get("/api/models").json() == []
    assert gguf_file.exists()


def test_errors_are_sentences(client: TestClient, tmp_path: Path):
    answer = client.post("/api/models/scan", json={"path": str(tmp_path / "nope")})
    assert answer.status_code == 400
    assert "Nothing was found" in answer.json()["detail"]
    answer = client.post("/api/models/scan", json={"path": "relative/path"})
    assert "full path" in answer.json()["detail"]
    assert client.get("/api/runs/run_nope").status_code == 404


def test_playground_stream(client: TestClient, gguf_file: Path, scripted: type[ScriptedEngine]):
    scripted.answer = staticmethod(lambda prompt: f"You said: {prompt} 👋")
    model = import_model(client, gguf_file)
    no_model = client.post("/api/engine/generate", json={"mode": "raw", "prompt": "x"})
    assert json.loads(no_model.text)["error"] == "Load a model first."

    status = client.post("/api/engine/load", json={"model_id": model["id"], "context": 2048}).json()
    assert status["state"] == "ready"
    for _ in range(2):  # a second request proves that the first one released the engine
        lines = client.post("/api/engine/generate", json={"mode": "raw", "prompt": "hi"}).text.splitlines()
        events = [json.loads(line) for line in lines]
        assert "".join(e.get("text", "") for e in events) == "You said: hi 👋"
        assert events[-1]["done"]["finish"] == "stop"
    assert client.post("/api/engine/unload").json()["state"] == "empty"


def test_stopping_a_load_is_not_an_error(client: TestClient, gguf_file: Path, scripted: type[ScriptedEngine]):
    scripted.load_delay = 60
    model = import_model(client, gguf_file)
    with ThreadPoolExecutor() as pool:
        loading = pool.submit(client.post, "/api/engine/load", json={"model_id": model["id"]})
        for _ in range(500):
            if client.get("/api/status").json()["engine"]["state"] == "loading":
                break
            time.sleep(0.01)
        client.post("/api/engine/cancel")
        answer = loading.result(timeout=10)
    assert (answer.status_code, answer.json()["state"]) == (200, "empty")


def test_benchmark_through_the_api(
    client: TestClient, gguf_file: Path, scripted: type[ScriptedEngine], tmp_path: Path
):
    scripted.answer = staticmethod(lambda prompt: " no")
    model = import_model(client, gguf_file)
    pack, *others = client.get("/api/packs").json()
    assert (pack["id"], {p["id"] for p in others}) == ("cas-core-check", {"gsm8k", "arc-challenge", "mmlu"})
    body = {"pack_sha256": pack["sha256"], "model_ids": [model["id"]]}
    run_id = client.post("/api/runs", json=body).json()["id"]
    run = wait_for_run(client, run_id)
    assert run["models"][0]["score"]["passed"] == 3  # the three logic questions whose answer is no
    question = client.get(f"/api/runs/{run_id}/questions/{run['models'][0]['marks'].index('1')}").json()
    assert (question["item_id"], question["category"]) == ("logic-02", "Logic")
    assert client.get(f"/api/runs/{run_id}/questions/60").status_code == 404
    assert question["answers"][0]["passed"] == 1
    assert question["expected"] == "no"

    listed = client.get("/api/runs").json()[0]
    assert (listed["state"], listed["models"][0]["answered"]) == ("done", 60)

    assert client.post(f"/api/runs/{run_id}/export", json={}).json()["run"]["id"] == run_id  # for a browser
    page = client.post(f"/api/runs/{run_id}/export", json={"format": "html"})
    assert page.headers["content-type"].startswith("text/html") and "CAS Core Check" in page.text
    target = tmp_path / "out.json"
    assert client.post(f"/api/runs/{run_id}/export", json={"path": str(target)}).json()["path"] == str(target)
    assert json.loads(target.read_text(encoding="utf-8"))["run"]["id"] == run_id
    wrong = client.post(f"/api/runs/{run_id}/export", json={"path": str(tmp_path / "out.exe")})
    assert wrong.status_code == 400

    client.delete(f"/api/models/{model['id']}")  # history survives without the model
    assert client.get(f"/api/runs/{run_id}").json()["models"][0]["model"]["name"] == "Tiny-Test-Base"
    client.delete(f"/api/runs/{run_id}")
    assert client.get("/api/runs").json() == []


def test_comparison_through_the_api(client: TestClient, gguf_file: Path):
    second = gguf_file.with_name("Other-Base.gguf")
    second.write_bytes(gguf_file.read_bytes() + b"\0")
    import_model(client, gguf_file)  # imports everything in the folder
    ids = [model["id"] for model in client.get("/api/models").json()]
    body = {"model_ids": ids, "mode": "raw", "prompt": "Once", "max_tokens": 8, "temperature": 0.5}
    comparison_id = client.post("/api/comparisons", json=body).json()["id"]
    end = time.monotonic() + 10
    while client.get(f"/api/comparisons/{comparison_id}").json()["state"] == "running":
        assert time.monotonic() < end
        time.sleep(0.02)
    result = client.get(f"/api/comparisons/{comparison_id}").json()
    assert result["hidden"] and result["settings"]["temperature"] == 0.5
    vote = {"choice": result["answers"][1]["id"]}
    assert not client.post(f"/api/comparisons/{comparison_id}/vote", json=vote).json()["hidden"]
    assert client.post(f"/api/comparisons/{comparison_id}/vote", json=vote).status_code == 400
    listed = client.get("/api/comparisons").json()
    assert listed["comparisons"][0]["vote"] == vote["choice"]
    assert listed["tally"][0]["wins_a"] + listed["tally"][0]["wins_b"] == 1
    client.delete(f"/api/comparisons/{comparison_id}")
    assert client.get("/api/comparisons").json()["comparisons"] == []


def test_the_editor_through_the_api(client: TestClient, tmp_path: Path):
    table = "question,answer\nCapital of Peru?,Lima\n"
    draft_id = client.post("/api/drafts/import", json={"name": "Capitals.csv", "text": table}).json()["id"]
    draft = client.get(f"/api/drafts/{draft_id}").json()
    assert (draft["data"]["name"], draft["problem"]) == ("Capitals", None)
    assert client.put(f"/api/drafts/{draft_id}", json={"data": {**draft["data"], "name": ""}}).json()[
        "problem"
    ]
    client.put(f"/api/drafts/{draft_id}", json={"data": draft["data"]})
    assert client.get("/api/drafts").json()[0]["questions"] == 1
    sha256 = client.post(f"/api/drafts/{draft_id}/publish").json()["sha256"]
    assert client.get("/api/packs").json()[-1]["sha256"] == sha256
    target = tmp_path / "capitals.json"
    client.post(f"/api/packs/{sha256}/export", json={"path": str(target)})
    assert json.loads(target.read_text(encoding="utf-8"))["items"][0]["expected"] == ["Lima"]
    assert client.delete(f"/api/packs/{sha256}").status_code == 200

    trial = {"grader": "text", "expected": ["Lima"], "output": " lima, the capital"}
    assert client.post("/api/grade", json=trial).json()["passed"] is True
    assert client.post("/api/grade", json={**trial, "grader": "exec"}).status_code == 400
    assert client.post("/api/grade", json={**trial, "expected": []}).status_code == 400


def test_leaderboard_through_the_api(client: TestClient, gguf_file: Path):
    assert client.get("/api/leaderboard").json()["chosen"] is None
    model = import_model(client, gguf_file)
    pack = client.get("/api/packs").json()[0]
    body = {"pack_sha256": pack["sha256"], "model_ids": [model["id"]], "per_category": 1}
    wait_for_run(client, client.post("/api/runs", json=body).json()["id"])
    board = client.get("/api/leaderboard", params={"pack": pack["sha256"], "per_category": 1}).json()
    assert [e["model"]["name"] for e in board["entries"]] == ["Tiny-Test-Base"]
    filtered = client.get("/api/leaderboard", params={"pack": pack["sha256"], "per_category": 1, "kind": "x"})
    assert filtered.json()["entries"] == []


def test_conversations_can_be_kept(client: TestClient, tmp_path: Path):
    body = {
        "model": "Tiny",
        "system": "Be brief.",
        "settings": {"temperature": 0.7},
        "turns": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    }
    text = client.post("/api/conversation/export", json=body).text
    assert text.startswith("# Conversation with Tiny") and "## You\n\nHi\n\n## Tiny\n\nHello" in text
    target = tmp_path / "talk.json"
    client.post("/api/conversation/export", json={**body, "format": "json", "path": str(target)})
    assert json.loads(target.read_text(encoding="utf-8"))["turns"] == body["turns"]


def test_files_only_go_where_they_belong(client: TestClient, tmp_path: Path):
    body = {"model": "x", "turns": [{"role": "user", "content": "Hi"}]}
    for path in ("talk.md", str(tmp_path / "talk.bat"), str(tmp_path / "missing" / "talk.md")):
        answer = client.post("/api/conversation/export", json={**body, "path": path})
        assert answer.status_code == 400, path


def test_settings(client: TestClient, tmp_path: Path):
    folder = tmp_path / "elsewhere" / "models"
    answer = client.patch("/api/settings", json={"models_dir": str(folder), "theme": "light"}).json()
    assert (answer["effective_models_dir"], answer["theme"]) == (str(folder), "light")
    assert folder.is_dir()
    assert client.patch("/api/settings", json={"llama_server_path": "/nope"}).status_code == 400
    assert client.patch("/api/settings", json={"theme": "neon"}).status_code == 422
    reset = client.patch("/api/settings", json={"models_dir": None}).json()
    assert reset["effective_models_dir"].endswith("models")
    assert reset["theme"] == "light"


def test_keys_are_never_returned(client: TestClient):
    client.put("/api/settings/hf-token", json={"token": "hf_secret"})
    settings = client.get("/api/settings")
    assert settings.json()["has_hf_token"] is True
    assert "hf_secret" not in settings.text
    client.put("/api/settings/hf-token", json={"token": ""})
    assert client.get("/api/settings").json()["has_hf_token"] is False


def test_external_servers_need_consent(client: TestClient):
    body = {"kind": "openai", "base_url": "https://8.8.8.8/v1", "name": "Cloud"}
    refused = client.post("/api/endpoints", json=body)
    assert refused.status_code == 400
    assert "outside your network" in refused.json()["detail"]
    allowed = client.post("/api/endpoints", json={**body, "external_ok": True}).json()
    assert (allowed["external"], allowed["base_url"]) == (True, "https://8.8.8.8")
    unencrypted = {**body, "base_url": "http://8.8.8.8", "key": "k", "external_ok": True}
    assert "encrypted" in client.post("/api/endpoints", json=unencrypted).json()["detail"]
    local = client.post("/api/endpoints", json={"kind": "ollama", "base_url": "192.168.1.20:11434"}).json()
    assert (local["external"], local["base_url"]) == (False, "http://192.168.1.20:11434")
