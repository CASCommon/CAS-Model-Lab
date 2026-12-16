"""Servers that run models for us: what is sent to them, and how their answers are read.

The stand-in server only exists in the tests. It records every request and plays back prepared answers.
Set MODELLAB_TEST_OLLAMA to the address of a running Ollama to check a real one as well.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from modellab.inference import base
from modellab.inference.base import Completion, EngineError, GenerationOptions, LoadOptions, Request
from modellab.inference.remote import OllamaEngine, OpenAIEngine, list_models
from modellab.models.library import Library, LibraryError
from modellab.services import Services

CHAT = [{"role": "user", "content": "Hi"}]


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Clients that hang up in the middle of an answer are part of the tests."""


class StandIn:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.gets: dict[str, Any] = {}
        self.posts: dict[str, tuple[int, list[str]]] = {}
        self.cut_off = False
        self.silent = False  # hang before the first byte of an answer instead of after the last line
        self.hang = threading.Event()
        self.hang.set()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                known = owner.gets.get(self.path)
                self._whole(200 if known is not None else 404, json.dumps(known or {"error": "unknown path"}))

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append({"path": self.path, "key": self.headers["Authorization"], **body})
                status, lines = owner.posts.get(self.path, (404, ['{"error": "unknown path"}']))
                if status != 200:
                    return self._whole(status, lines[0])
                if owner.silent:
                    owner.hang.wait(20)
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for line in lines:
                    self._chunk(line + "\n")
                owner.hang.wait(20)
                if owner.cut_off:
                    self.close_connection = True
                    return None
                return self._chunk("")

            def _whole(self, status: int, text: str) -> None:
                raw = text.encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _chunk(self, text: str) -> None:
                raw = text.encode()
                self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
                self.wfile.flush()

        self._server = QuietServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.hang.set()
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server():
    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


def sse(*events: dict[str, Any], done: bool = True) -> list[str]:
    return [f"data: {json.dumps(e)}\n" for e in events] + (["data: [DONE]\n"] if done else [])


def words(*texts: str, finish: str = "stop") -> tuple[int, list[str]]:
    """A completion in the shape of the OpenAI API."""
    return 200, sse(
        *({"choices": [{"text": t, "finish_reason": None}]} for t in texts),
        {"choices": [{"text": "", "finish_reason": finish}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": len(texts)}},
    )


async def ask(engine, request: Request, cancel: asyncio.Event | None = None) -> Completion:
    pieces, done = [], None
    async for piece in engine.generate(request, cancel or asyncio.Event()):
        if isinstance(piece, Completion):
            done = piece
        else:
            pieces.append(piece)
    assert done is not None and done.text == "".join(pieces)
    return done


def raw(prompt: str = "2 + 2 =", **options: Any) -> Request:
    return Request("raw", GenerationOptions(**options), prompt=prompt)


# -- OpenAI-compatible servers ------------------------------------------------------------------------


async def test_raw_prompts_are_sent_untouched(server: StandIn):
    server.posts["/v1/completions"] = words(" 4", ".")
    engine = OpenAIEngine("openai", server.address, "some-model", "secret", False)
    done = await ask(engine, raw("2 + 2 =", max_tokens=5, stop=["\n"]))
    await engine.unload()
    assert (done.text, done.finish, done.prompt_tokens, done.completion_tokens) == (" 4.", "stop", 7, 2)
    (sent,) = server.requests
    assert (sent["path"], sent["prompt"], sent["key"]) == ("/v1/completions", "2 + 2 =", "Bearer secret")
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"], sent["stop"]) == (0.0, 1.0, 5, ["\n"])


@pytest.mark.parametrize(
    ("kind", "told"), [("openai", False), ("lmstudio", True), ("llama_server", True)], ids=str
)
async def test_hidden_penalties_are_switched_off_where_possible(server: StandIn, kind: str, told: bool):
    """A repetition penalty changes even the most likely answer, so a server's own default must not apply."""
    server.posts["/v1/completions"] = words("x")
    server.gets["/v1/models"] = {"data": [{"id": "m"}]}
    engine = OpenAIEngine(kind, server.address, "m", None, False)
    report = await engine.load(LoadOptions())
    await ask(engine, raw())
    await ask(engine, raw(temperature=0.7))
    await ask(engine, raw(temperature=0.7, top_k=40, repeat_penalty=1.1))
    await engine.unload()
    greedy, sampled, changed = server.requests
    assert greedy["presence_penalty"] == greedy["frequency_penalty"] == 0.0
    assert greedy.get("repeat_penalty") == (1.0 if told else None)
    assert "top_k" not in greedy  # nothing is sampled, so there is nothing to limit
    assert (sampled.get("top_k"), sampled.get("min_p")) == ((0, 0.0) if told else (None, None))
    assert (changed["top_k"], changed["repeat_penalty"]) == (40, 1.1)
    assert any("switch them off" in note for note in report.notes) != told  # the user is told the rest


async def test_length_limit_and_missing_end_mark(server: StandIn):
    server.posts["/v1/completions"] = words("a", "b", finish="length")
    engine = OpenAIEngine("openai", server.address, "m", None, False)
    assert (await ask(engine, raw())).finish == "length"
    # some servers leave out the final [DONE]
    server.posts["/v1/completions"] = (200, words("a", "b")[1][:-1])
    assert (await ask(engine, raw())).text == "ab"
    await engine.unload()


async def test_reasoning_is_kept_and_marked(server: StandIn):
    deltas = [
        {"role": "assistant", "content": None},
        {"reasoning_content": "They said "},
        {"reasoning_content": "hi."},
        {"content": "Hello"},
        {"content": "!"},
    ]
    server.posts["/v1/chat/completions"] = (
        200,
        sse(*({"choices": [{"delta": d}]} for d in deltas), {"choices": [{"finish_reason": "stop"}]}),
    )
    engine = OpenAIEngine("lmstudio", server.address, "m", None, False)
    done = await ask(engine, Request("chat", GenerationOptions(), messages=CHAT))
    await engine.unload()
    assert done.text == "<think>\nThey said hi.\n</think>\n\nHello!"
    assert server.requests[0]["messages"] == CHAT


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (401, '{"error": {"message": "bad key"}}', "refused the API key"),
        (404, '{"error": "no such model"}', "no such model"),
        (500, "<html>oops</html>", "error 500"),
        (200, 'data: {"error": {"message": "out of memory"}}', "out of memory"),
        (200, "data: not json", "isn't an answer"),
        (200, ": nothing useful", "stopped answering"),
    ],
)
async def test_problems_are_explained(server: StandIn, status: int, body: str, message: str):
    server.posts["/v1/completions"] = (status, [body])
    engine = OpenAIEngine("openai", server.address, "m", None, False)
    with pytest.raises(EngineError, match=message):
        await ask(engine, raw())
    await engine.unload()


async def test_lost_connections_are_explained(server: StandIn):
    server.posts["/v1/completions"] = (200, words("a", "b")[1][:1])
    server.cut_off = True
    engine = OpenAIEngine("openai", server.address, "m", None, False)
    with pytest.raises(EngineError, match="was lost"):
        await ask(engine, raw())
    await engine.unload()
    server.stop()
    gone = OpenAIEngine("openai", server.address, "m", None, False)
    with pytest.raises(EngineError, match="Nothing"):
        await ask(gone, raw())
    with pytest.raises(EngineError, match="Nothing usable answered"):
        await gone.load(LoadOptions())
    await gone.unload()


@pytest.mark.parametrize("silent", [False, True])
async def test_stopping_does_not_wait_for_the_server(server: StandIn, silent: bool):
    server.posts["/v1/completions"] = (200, words("a", "b")[1][:2])
    server.hang.clear()  # the server goes quiet in the middle of its answer
    server.silent = silent  # or before it, as Ollama does while it reads a long prompt
    engine = OpenAIEngine("openai", server.address, "m", None, False)
    cancel = asyncio.Event()
    asyncio.get_running_loop().call_later(0.3, cancel.set)
    async with asyncio.timeout(5):
        done = await ask(engine, raw(), cancel)
    await engine.unload()
    assert (done.text, done.finish) == ("" if silent else "ab", "cancelled")


async def test_a_dead_program_is_noticed_even_if_its_connection_stays_open(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(base, "_ALIVE_SECONDS", 0.05)

    async def silence():
        await asyncio.sleep(60)
        yield "never"

    states = iter([True, True, False])
    async with asyncio.timeout(5):
        with pytest.raises(ConnectionError):
            await base.next_or_cancel(silence(), asyncio.Event(), lambda: next(states))


# -- Ollama -------------------------------------------------------------------------------------------


def ollama(server: StandIn) -> OllamaEngine:
    server.gets["/api/version"] = {"version": "0.40.22"}
    server.gets["/api/ps"] = {"models": [{"name": "tiny:latest", "context_length": 2048, "size_vram": 5}]}
    return OllamaEngine("ollama", server.address, "tiny:latest", None, False)


def lines(*events: dict[str, Any]) -> tuple[int, list[str]]:
    end = {
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 9,
        "eval_count": 3,
        "eval_duration": 10**8,
    }
    return 200, [json.dumps(e) for e in (*events, end)]


async def test_ollama(server: StandIn):
    server.posts["/api/generate"] = lines({"response": " Ro"}, {"response": "me"})
    engine = ollama(server)
    report = await engine.load(LoadOptions(context=2048))
    assert (report.version, report.settings["context"], report.memory) == ("0.40.22", 2048, {})
    done = await ask(engine, raw("The capital of Italy is", stop=["\n"]))
    assert (done.text, done.prompt_tps, done.timing) == (" Rome", None, "engine")
    assert done.gen_tps == pytest.approx(30)
    load, sent = server.requests
    assert "prompt" not in load
    assert (sent["raw"], sent["prompt"]) == (True, "The capital of Italy is")
    neutral = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0}
    neutral |= {"presence_penalty": 0.0, "frequency_penalty": 0.0, "num_ctx": 2048, "stop": ["\n"]}
    assert neutral.items() <= sent["options"].items()

    server.posts["/api/chat"] = lines({"message": {"thinking": "Hm."}}, {"message": {"content": "Hello"}})
    chat = await ask(engine, Request("chat", GenerationOptions(), messages=CHAT))
    assert chat.text == "<think>\nHm.\n</think>\n\nHello"

    server.posts["/api/generate"] = (404, ['{"error": "model \'tiny:latest\' not found"}'])
    with pytest.raises(EngineError, match="not found"):
        await engine.load(LoadOptions())
    await engine.unload()


@pytest.mark.skipif(not os.environ.get("MODELLAB_TEST_OLLAMA"), reason="no Ollama to test with")
async def test_real_ollama():
    address = os.environ["MODELLAB_TEST_OLLAMA"]
    offered = await list_models("ollama", address, None, False)
    assert offered[0]["param_count"] > 0 and offered[0]["context_length"] > 0
    engine = OllamaEngine("ollama", address, offered[0]["location"], None, False)
    report = await engine.load(LoadOptions(context=1024))
    assert report.version and report.settings["context"] == 1024
    prompt = "Q: What is the capital of France?\nA: Paris\n\nQ: What is the capital of Italy?\nA:"
    first = await ask(engine, raw(prompt, max_tokens=8, stop=["\n"]))
    again = await ask(engine, raw(prompt, max_tokens=8, stop=["\n"]))
    assert "Rome" in first.text
    assert first.text == again.text
    assert first.gen_tps > 0 and first.prompt_tokens > 15
    await engine.unload()


# -- what servers offer -------------------------------------------------------------------------------


async def test_lists_and_their_facts(server: StandIn):
    server.gets["/v1/models"] = {
        "data": [{"id": "gemma", "meta": {"n_params": 5, "n_ctx_train": 8192, "size": 4}}, {"object": "odd"}]
    }
    found = await list_models("llama_server", server.address, None, False)
    assert found == [
        {"location": "gemma", "name": "gemma", "param_count": 5, "context_length": 8192, "size_bytes": 4}
    ]

    server.gets["/api/v0/models"] = {
        "data": [
            {
                "id": "qwen",
                "type": "llm",
                "arch": "qwen3",
                "quantization": "Q4_K_M",
                "max_context_length": 4096,
            },
            {"id": "embedder", "type": "embeddings"},
        ]
    }
    (model,) = await list_models("lmstudio", server.address, None, False)
    assert (model["location"], model["quantization"], model["context_length"]) == ("qwen", "Q4_K_M", 4096)

    server.gets["/api/tags"] = {
        "models": [{"name": "tiny:latest", "size": 9, "details": {"quantization_level": "Q8_0"}}]
    }
    info = {"general.architecture": "llama", "general.parameter_count": 7, "llama.context_length": 512}
    server.posts["/api/show"] = (200, [json.dumps({"model_info": info})])
    (model,) = await list_models("ollama", server.address, None, False)
    assert (model["param_count"], model["context_length"], model["architecture"]) == (7, 512, "llama")


async def test_addresses_that_are_not_servers(server: StandIn):
    with pytest.raises(EngineError, match="doesn't look like an OpenAI"):
        await list_models("openai", server.address, None, False)
    with pytest.raises(EngineError, match="doesn't look like Ollama"):
        await list_models("ollama", server.address, None, False)
    server.stop()
    with pytest.raises(EngineError, match="Nothing answered"):
        await list_models("openai", server.address, None, False)


async def test_from_the_library_to_an_answer(lab: Services, server: StandIn):
    server.gets["/v1/models"] = {"data": [{"id": "qwen3-4b-base"}]}
    server.posts["/v1/completions"] = words(" yes")
    library: Library = lab.library
    point = library.add_endpoint(
        name="Mine", kind="openai", base_url=f"{server.address}/v1/", key=None, external_ok=False
    )
    (offered,) = await list_models(point["kind"], point["base_url"], None, point["external"])
    model = library.add_remote(point["id"], offered)
    assert (model["format"], model["variant"]) == ("remote", "base")
    await lab.inference.load(model["id"], LoadOptions())
    pieces = [p async for p in lab.inference.generate(raw())]
    assert pieces[0] == " yes"
    with pytest.raises(LibraryError, match="outside your network"):
        library.add_endpoint(name="", kind="openai", base_url="https://8.8.8.8", key=None, external_ok=False)
