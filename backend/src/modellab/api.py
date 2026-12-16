"""The local HTTP API behind the interface.

It listens on 127.0.0.1 only. Every call needs the key that the app creates at launch, and the Host and
Origin headers are checked, so neither another program's web page nor a DNS trick can reach it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import webbrowser
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, conversation, procs, render
from .bench import pages, report
from .bench.engine import RunError
from .bench.grade import GRADERS
from .bench.pack import PackError
from .bench.store import UnknownPack
from .compare import ComparisonError
from .inference import base as engine
from .inference.manager import BUSY, EngineBusy
from .inference.remote import list_models
from .install import InstallError
from .models import discover, hub
from .models.inspect import Found, InspectError, scan
from .models.library import LibraryError
from .paths import AppPaths
from .services import Services
from .settings import SettingsError

# Where the desktop window's pages come from: Windows, then macOS and Linux, then the Vite dev server.
APP_ORIGINS = [
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
    "http://localhost:1420",
]

# FastAPI can report requests and errors to OpenTelemetry, and an environment variable is enough to make it
# send them somewhere. Model Lab promises not to, so every part of it is off.
NO_TELEMETRY = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}

_USER_ERRORS = (
    LibraryError, InspectError, hub.HubError, RunError, PackError, UnknownPack, ComparisonError,
    render.RenderError, SettingsError, InstallError,
)  # fmt: skip

_FILE_TYPES = {
    "json": "application/json",
    "csv": "text/csv; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "pdf": "application/pdf",
    "png": "image/png",
    "md": "text/markdown; charset=utf-8",
}

# What the interface may open outside the app. It sends a name and never an address.
_PAGES = {
    "cpp_runtime": "https://aka.ms/vc14/vc_redist.x64.exe",  # Microsoft's permanent link to the newest one
    "nvidia_driver": "https://www.nvidia.com/en-us/drivers/",
    "website": "https://www.commonadaptivesystems.com",
}


class Paths(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=200)
    source: Literal["local", "hugging_face", "lm_studio", "ollama"] = "local"
    names: dict[str, str] = {}


class PathIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class ModelChange(BaseModel):
    name: str | None = None
    variant_override: Literal["base", "instruct", "detected"] | None = None


class DownloadIn(BaseModel):
    reference: str = Field(min_length=3, max_length=300)
    choice: str


class EndpointIn(BaseModel):
    name: str = ""
    kind: Literal["openai", "ollama", "lmstudio", "llama_server"]
    base_url: str = Field(min_length=1, max_length=500)
    key: str | None = Field(default=None, max_length=1000)
    external_ok: bool = False


class RemoteModels(BaseModel):
    locations: list[str] = Field(min_length=1, max_length=100)


class LoadIn(BaseModel):
    model_id: str
    context: int = Field(default=4096, ge=256, le=1_048_576)
    gpu_layers: int | None = Field(default=None, ge=0, le=1000)
    device: str | None = Field(default=None, pattern=r"^(cpu|cuda:\d+)$")


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Options(BaseModel):
    max_tokens: int = Field(default=256, ge=1, le=32_768)
    temperature: float = Field(default=0.0, ge=0, le=5)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=0, ge=0, le=1000)
    min_p: float = Field(default=0.0, ge=0, le=1)
    repeat_penalty: float = Field(default=1.0, ge=0.5, le=3)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    stop: list[str] = Field(default=[], max_length=4)

    def options(self) -> engine.GenerationOptions:
        return engine.GenerationOptions(**self.model_dump(include=set(Options.model_fields)))


class GenerateIn(Options):
    mode: Literal["raw", "chat"]
    prompt: str = ""
    messages: list[Message] = []


class ComparisonIn(Options):
    model_ids: list[str] = Field(min_length=2, max_length=4)
    mode: Literal["raw", "chat"]
    prompt: str = Field(min_length=1, max_length=100_000)
    system: str = Field(default="", max_length=20_000)
    context: int = Field(default=4096, ge=512, le=1_048_576)
    blind: bool = True


class VoteIn(BaseModel):
    choice: str


class DraftIn(BaseModel):
    pack_sha256: str | None = None


class DraftFile(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str


class DraftData(BaseModel):
    data: dict[str, Any]


class TrialIn(BaseModel):
    """A possible answer, to see how a question would be graded."""

    grader: str
    expected: Any
    output: str = Field(max_length=20_000)


class RunIn(BaseModel):
    pack_sha256: str
    model_ids: list[str] = Field(min_length=1, max_length=20)
    name: str = ""
    context: int = Field(default=4096, ge=512, le=1_048_576)
    per_category: int | None = Field(default=None, ge=1, le=1000)


class SaveIn(BaseModel):
    """Where a file goes. The desktop app asks the user for a place. A browser gets the file itself."""

    path: str | None = Field(default=None, min_length=1, max_length=4096)


class RunExport(SaveIn):
    format: Literal["json", "csv", "html", "pdf", "png"] = "json"
    paper: Literal["letter", "a4"] = "a4"


class ConversationExport(SaveIn):
    format: Literal["md", "json"] = "md"
    model: str
    system: str = ""
    settings: dict[str, float | int | str | list[str]] = {}
    turns: list[Message] = Field(min_length=1)

    def turns_as_dicts(self) -> list[dict[str, str]]:
        return [turn.model_dump() for turn in self.turns]


class SettingsIn(BaseModel):
    theme: Literal["dark", "light", "system"] | None = None
    models_dir: str | None = None
    llama_server_path: str | None = None
    default_context: int | None = None


class TokenIn(BaseModel):
    token: str = Field(max_length=500)


def create_app(paths: AppPaths, token: str, port: int, interface: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.lab = Services(paths)
            await app.state.lab.start()
        except Exception as exc:
            app.state.startup_problem = exc  # the server only logs it, and the user has to be told
            raise
        try:
            yield
        finally:
            await app.state.lab.stop()

    app = FastAPI(
        title="CAS Model Lab",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        telemetry=NO_TELEMETRY,
    )
    own_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {*APP_ORIGINS, *(f"http://{h}" for h in own_hosts)}

    def lab() -> Services:
        return app.state.lab

    def allowed(candidate: str | None) -> bool:
        return candidate is not None and hmac.compare_digest(candidate.encode(), token.encode())

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        if request.headers.get("host") not in own_hosts:
            return JSONResponse({"detail": "Wrong host."}, 421)
        if request.url.path.startswith("/api/") and request.method != "OPTIONS":
            scheme, _, key = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not allowed(key):
                return JSONResponse({"detail": "Missing or wrong key."}, 401)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # Added after the guard so that it wraps it: refused calls need these headers too.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(origins),
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    async def user_error(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, 409 if isinstance(exc, EngineBusy) else 400)

    for kind in (*_USER_ERRORS, engine.EngineError):
        app.add_exception_handler(kind, user_error)

    # -- overview and hardware ----------------------------------------------------------------------

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        snapshot = lab().hardware.snapshot()
        return {
            "version": __version__,
            "data_dir": str(paths.root),
            "hardware": snapshot,
            "engine": lab().inference.status(),
            "live": lab().bench.live,
            "comparison": lab().comparisons.live,
            "runtime": await asyncio.to_thread(lab().runtime.status, snapshot["advice"]["llama_build"]),
            "pytorch": lab().pytorch.status(),
            "key_store": {"persistent": lab().secrets.persistent, "name": lab().secrets.backend},
        }

    @app.get("/api/hardware/history")
    async def hardware_history() -> list[dict[str, Any]]:
        return list(lab().monitor.history)

    @app.post("/api/hardware/refresh")
    async def hardware_refresh() -> dict[str, Any]:
        return await asyncio.to_thread(lab().hardware.snapshot, True)

    # -- library ------------------------------------------------------------------------------------

    @app.get("/api/models")
    async def models(context: int = 4096) -> list[dict[str, Any]]:
        return [{**m, "fit": lab().library.fit(m, context)} for m in lab().library.list()]

    @app.get("/api/models/files")
    async def model_files() -> dict[str, bool]:
        return await asyncio.to_thread(lab().library.check_files)

    @app.post("/api/models/scan")
    async def model_scan(body: PathIn) -> list[dict[str, Any]]:
        found = await asyncio.to_thread(_scan_typed_path, body.path)
        known = {m["location"] for m in lab().library.list()}
        return [{**f.as_dict(), "imported": f.path in known} for f in found]

    @app.get("/api/models/discover")
    async def model_discover() -> list[dict[str, Any]]:
        places = await asyncio.to_thread(discover.discover)
        known = {m["location"] for m in lab().library.list()}
        for place in places:
            for item in place["items"]:
                item["imported"] = item["path"] in known
        return places

    @app.post("/api/models/import")
    async def model_import(body: Paths) -> dict[str, Any]:
        imported, failed = [], []
        for path in body.paths:
            try:
                model = await asyncio.to_thread(
                    lab().library.add_path, Path(path), source=body.source, name=body.names.get(path)
                )
                imported.append(model)
            except LibraryError as exc:
                failed.append({"path": path, "error": str(exc)})
        lab().events.publish("library.changed")
        return {"imported": imported, "failed": failed}

    @app.patch("/api/models/{model_id}")
    async def model_change(model_id: str, body: ModelChange) -> dict[str, Any]:
        changes: dict[str, Any] = {}
        if body.name is not None:
            changes["name"] = body.name
        if body.variant_override is not None:
            changes["variant_override"] = (
                None if body.variant_override == "detected" else body.variant_override
            )
        model = lab().library.update(model_id, changes)
        lab().events.publish("library.changed")
        return model

    @app.delete("/api/models/{model_id}")
    async def model_remove(model_id: str, delete_files: bool = False) -> dict[str, bool]:
        current = lab().inference.current
        if current and current.model["id"] == model_id:
            await lab().inference.unload()
        await asyncio.to_thread(lab().library.remove, model_id, delete_files=delete_files)
        lab().events.publish("library.changed")
        return {"ok": True}

    # -- Hugging Face -------------------------------------------------------------------------------

    @app.get("/api/hub")
    async def hub_look_up(reference: str) -> dict[str, Any]:
        repo = await asyncio.to_thread(hub.look_up, reference, lab().secrets.get("huggingface"))
        return repo.as_dict()

    @app.get("/api/downloads")
    async def downloads() -> list[dict[str, Any]]:
        return lab().downloads.list()

    @app.post("/api/downloads")
    async def download_start(body: DownloadIn) -> dict[str, Any]:
        repo = await asyncio.to_thread(hub.look_up, body.reference, lab().secrets.get("huggingface"))
        choice = next((c for c in repo.choices if c.key == body.choice), None)
        if choice is None:
            raise hub.HubError("That file is no longer in the repository. Look it up again.")
        return lab().downloads.start(repo, choice, lab().settings.models_dir)

    @app.post("/api/downloads/{download_id}/{action}")
    async def download_control(download_id: str, action: Literal["stop", "resume"]) -> dict[str, bool]:
        _found(lab().downloads.get(download_id))
        getattr(lab().downloads, action)(download_id)
        return {"ok": True}

    @app.delete("/api/downloads/{download_id}")
    async def download_remove(download_id: str) -> dict[str, bool]:
        await asyncio.to_thread(lab().downloads.remove, download_id)
        return {"ok": True}

    # -- servers ------------------------------------------------------------------------------------

    @app.get("/api/endpoints")
    async def endpoints() -> list[dict[str, Any]]:
        return lab().library.endpoints()

    @app.post("/api/endpoints")
    async def endpoint_add(body: EndpointIn) -> dict[str, Any]:
        return await asyncio.to_thread(lambda: lab().library.add_endpoint(**body.model_dump()))

    @app.delete("/api/endpoints/{endpoint_id}")
    async def endpoint_remove(endpoint_id: str) -> dict[str, bool]:
        lab().library.remove_endpoint(endpoint_id)
        lab().events.publish("library.changed")
        return {"ok": True}

    async def offered(endpoint_id: str) -> list[dict[str, Any]]:
        point = _found(lab().library.endpoint(endpoint_id))
        key = lab().library.endpoint_key(endpoint_id)
        return await list_models(point["kind"], point["base_url"], key, point["external"])

    @app.get("/api/endpoints/{endpoint_id}/models")
    async def endpoint_models(endpoint_id: str) -> list[dict[str, Any]]:
        known = {m["location"] for m in lab().library.list() if m["endpoint_id"] == endpoint_id}
        return [{**m, "imported": m["location"] in known} for m in await offered(endpoint_id)]

    @app.post("/api/endpoints/{endpoint_id}/models")
    async def endpoint_import(endpoint_id: str, body: RemoteModels) -> list[dict[str, Any]]:
        rows = {m["location"]: m for m in await offered(endpoint_id)}
        missing = [name for name in body.locations if name not in rows]
        if missing:
            raise LibraryError(f"The server no longer offers {missing[0]}.")
        added = [lab().library.add_remote(endpoint_id, rows[name]) for name in body.locations]
        lab().events.publish("library.changed")
        return added

    # -- inference ----------------------------------------------------------------------------------

    @app.post("/api/engine/load")
    async def engine_load(body: LoadIn) -> dict[str, Any]:
        options = engine.LoadOptions(context=body.context, gpu_layers=body.gpu_layers, device=body.device)
        with contextlib.suppress(engine.LoadStopped):  # the user's own choice, so the status is the answer
            await lab().inference.load(body.model_id, options)
        return lab().inference.status()

    @app.post("/api/engine/unload")
    async def engine_unload() -> dict[str, Any]:
        await lab().inference.unload()
        return lab().inference.status()

    @app.post("/api/engine/cancel")
    async def engine_cancel() -> dict[str, bool]:
        if lab().inference.status()["busy_with"] is None:
            lab().inference.cancel()
        return {"ok": True}

    @app.post("/api/engine/generate")
    async def engine_generate(body: GenerateIn) -> StreamingResponse:
        """Stream JSON lines: {"text"} pieces, then one {"done"} or {"error"}."""
        ask = engine.Request(
            mode=body.mode,
            prompt=body.prompt,
            messages=[m.model_dump() for m in body.messages],
            options=body.options(),
        )

        async def lines() -> AsyncIterator[str]:
            try:
                async with aclosing(lab().inference.generate(ask)) as stream:
                    async for piece in stream:
                        payload = {"text": piece} if isinstance(piece, str) else {"done": piece.as_dict()}
                        yield json.dumps(payload, ensure_ascii=False) + "\n"
            except engine.EngineError as exc:
                yield json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/api/engine/render")
    async def engine_render(body: GenerateIn) -> dict[str, str | None]:
        return {"prompt": await lab().inference.render([m.model_dump() for m in body.messages])}

    @app.post("/api/conversation/export")
    async def conversation_export(body: ConversationExport) -> Response:
        text = conversation.as_text(
            body.format, body.model, body.system, body.settings, body.turns_as_dicts()
        )
        return await deliver(text.encode("utf-8"), body.format, body.path)

    async def deliver(content: bytes, kind: str, path: str | None) -> Response:
        """Write a file to the place the user picked in the system's save dialog, or send it to a browser."""
        if path is None:
            return Response(content, media_type=_FILE_TYPES[kind])
        target = Path(path)
        if not target.is_absolute() or target.suffix.lower() != f".{kind}":
            raise RunError(f"Choose a file name that ends in .{kind}.")
        try:
            await asyncio.to_thread(target.write_bytes, content)
        except OSError as exc:
            raise RunError(f"The file could not be written: {exc.strerror or exc}") from exc
        return JSONResponse({"path": str(target)})

    # -- comparisons --------------------------------------------------------------------------------

    @app.get("/api/comparisons")
    async def comparison_list() -> dict[str, Any]:
        side_by_side = lab().comparisons
        return {
            "comparisons": side_by_side.list(),
            "tally": side_by_side.tally(),
            "longest_won": side_by_side.longest_won(),
        }

    @app.post("/api/comparisons")
    async def comparison_start(body: ComparisonIn) -> dict[str, str]:
        wanted = body.model_dump(include={"model_ids", "mode", "prompt", "system", "context", "blind"})
        return {"id": lab().comparisons.create(options=body.options(), **wanted)}

    @app.get("/api/comparisons/{comparison_id}")
    async def comparison_get(comparison_id: str) -> dict[str, Any]:
        return _found(lab().comparisons.get(comparison_id))

    @app.post("/api/comparisons/{comparison_id}/stop")
    async def comparison_stop(comparison_id: str) -> dict[str, bool]:
        lab().comparisons.stop(comparison_id)
        return {"ok": True}

    @app.post("/api/comparisons/{comparison_id}/vote")
    async def comparison_vote(comparison_id: str, body: VoteIn) -> dict[str, Any]:
        lab().comparisons.vote(comparison_id, body.choice)
        return _found(lab().comparisons.get(comparison_id))

    @app.delete("/api/comparisons/{comparison_id}")
    async def comparison_delete(comparison_id: str) -> dict[str, bool]:
        lab().comparisons.delete(comparison_id)
        return {"ok": True}

    # -- benchmarks and their editor ----------------------------------------------------------------

    @app.get("/api/packs")
    async def pack_list() -> list[dict[str, Any]]:
        return await asyncio.to_thread(lab().packs.offered)

    @app.post("/api/packs/{sha256}/export")
    async def pack_export(sha256: str, body: SaveIn) -> Response:
        pack = await asyncio.to_thread(lab().packs.get, sha256)
        text = json.dumps(pack.raw, ensure_ascii=False, indent=1)
        return await deliver(text.encode("utf-8"), "json", body.path)

    @app.delete("/api/packs/{sha256}")
    async def pack_delete(sha256: str) -> dict[str, bool]:
        lab().packs.remove(sha256)
        return {"ok": True}

    @app.get("/api/drafts")
    async def draft_list() -> list[dict[str, Any]]:
        return await asyncio.to_thread(lab().drafts.list)

    @app.post("/api/drafts")
    async def draft_create(body: DraftIn) -> dict[str, str]:
        return {"id": await asyncio.to_thread(lab().drafts.create, body.pack_sha256)}

    @app.post("/api/drafts/import")
    async def draft_import(body: DraftFile) -> dict[str, str]:
        return {"id": await asyncio.to_thread(lab().drafts.import_file, body.name, body.text)}

    @app.get("/api/drafts/{draft_id}")
    async def draft_get(draft_id: str) -> dict[str, Any]:
        return _found(await asyncio.to_thread(lab().drafts.get, draft_id))

    @app.put("/api/drafts/{draft_id}")
    async def draft_save(draft_id: str, body: DraftData) -> dict[str, str | None]:
        return {"problem": await asyncio.to_thread(lab().drafts.save, draft_id, body.data)}

    @app.post("/api/drafts/{draft_id}/publish")
    async def draft_publish(draft_id: str) -> dict[str, str]:
        return {"sha256": (await asyncio.to_thread(lab().drafts.publish, draft_id)).sha256}

    @app.delete("/api/drafts/{draft_id}")
    async def draft_delete(draft_id: str) -> dict[str, bool]:
        lab().drafts.delete(draft_id)
        return {"ok": True}

    @app.post("/api/grade")
    async def grade_trial(body: TrialIn) -> dict[str, Any]:
        """How one answer would be graded, for the editor."""
        if body.grader not in GRADERS:
            raise PackError("Choose how the answer is checked.")
        if problem := GRADERS[body.grader].check(body.expected):
            raise PackError(f"The expected answer is missing or wrong: {problem}")
        verdict = GRADERS[body.grader].grade(body.output, body.expected)
        return {"passed": verdict.passed, "answer": verdict.answer}

    # -- runs ---------------------------------------------------------------------------------------

    @app.get("/api/leaderboard")
    async def leaderboard(request: Request, pack: str | None = None, per_category: int | None = None) -> Any:
        return await asyncio.to_thread(
            lab().leaderboard.build, pack, per_category, dict(request.query_params)
        )

    @app.get("/api/runs")
    async def run_list() -> list[dict[str, Any]]:
        return report.run_list(lab().db)

    @app.post("/api/runs")
    async def run_create(body: RunIn) -> dict[str, str]:
        return {"id": lab().bench.create(**body.model_dump())}

    @app.get("/api/runs/{run_id}")
    async def run_get(run_id: str) -> dict[str, Any]:
        return _found(await asyncio.to_thread(report.run_detail, lab().db, lab().packs, run_id))

    @app.get("/api/runs/{run_id}/questions/{index}")
    async def run_question(run_id: str, index: int) -> dict[str, Any]:
        return _found(await asyncio.to_thread(report.question_detail, lab().db, lab().packs, run_id, index))

    @app.post("/api/runs/{run_id}/export")
    async def run_export(run_id: str, body: RunExport) -> Response:
        content = await asyncio.to_thread(_export, run_id, body.format, body.paper)
        return await deliver(content, body.format, body.path)

    @app.post("/api/runs/{run_id}/{action}")
    async def run_control(run_id: str, action: Literal["pause", "resume", "cancel"]) -> dict[str, bool]:
        getattr(lab().bench, action)(run_id)
        return {"ok": True}

    @app.delete("/api/runs/{run_id}")
    async def run_delete(run_id: str) -> dict[str, bool]:
        lab().bench.delete(run_id)
        return {"ok": True}

    def _export(run_id: str, kind: str, paper: str) -> bytes:
        db, packs = lab().db, lab().packs
        if kind == "csv":
            return _found(report.export_csv(db, run_id)).encode("utf-8")
        if kind == "json":
            data = _found(report.export_json(db, packs, run_id))
            return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        detail = _found(report.run_detail(db, packs, run_id))
        if not any(m["score"]["total"] for m in detail["models"]):
            raise RunError("This run has no answers yet, so there is nothing to report.")
        if kind == "png":
            return render.picture(pages.card_page(detail), *pages.CARD_SIZE)
        page = pages.report_page(detail, report.answers_by_question(db, packs, run_id))
        return render.pdf(page, paper) if kind == "pdf" else page.encode("utf-8")

    # -- settings -----------------------------------------------------------------------------------

    @app.get("/api/settings")
    async def settings_get() -> dict[str, Any]:
        return {
            **lab().settings.all(),
            "effective_models_dir": str(lab().settings.models_dir),
            "has_hf_token": bool(lab().secrets.get("huggingface")),
        }

    @app.patch("/api/settings")
    async def settings_change(body: SettingsIn) -> dict[str, Any]:
        await asyncio.to_thread(lab().settings.update, body.model_dump(exclude_unset=True))
        return await settings_get()

    @app.put("/api/settings/hf-token")
    async def hf_token_set(body: TokenIn) -> dict[str, bool]:
        if not body.token.strip():
            lab().secrets.delete("huggingface")
            return {"saved": False, "persistent": False}
        return {"saved": True, "persistent": lab().secrets.set("huggingface", body.token.strip())}

    # -- engines ------------------------------------------------------------------------------------

    @app.post("/api/install/{engine}")
    async def install(engine: Literal["llama.cpp", "pytorch"]) -> dict[str, bool]:
        if engine == "pytorch":
            lab().pytorch.install(then=lambda: lab().hardware.snapshot(refresh=True))
        else:
            lab().runtime.install(lab().hardware.snapshot()["advice"]["llama_build"])
        return {"ok": True}

    @app.post("/api/install/{engine}/stop")
    async def install_stop(engine: Literal["llama.cpp", "pytorch"]) -> dict[str, bool]:
        (lab().pytorch if engine == "pytorch" else lab().runtime).installer.stop()
        return {"ok": True}

    @app.delete("/api/install/pytorch")
    async def pytorch_remove() -> dict[str, bool]:
        if busy_with := lab().inference.status()["busy_with"]:
            raise EngineBusy(BUSY[busy_with])
        await lab().inference.unload()  # a running model keeps the files open
        await asyncio.to_thread(lab().pytorch.remove)
        await asyncio.to_thread(lab().hardware.snapshot, True)
        return {"ok": True}

    @app.post("/api/open/{what}")
    async def open_outside(
        what: Literal["data", "logs", "models", "cpp_runtime", "nvidia_driver", "website"],
    ) -> dict[str, bool]:
        """Open one of the app's folders, or an official page, with the system's own programs."""
        if what in _PAGES:
            return {"ok": await asyncio.to_thread(webbrowser.open, _PAGES[what])}
        folders = {"data": paths.root, "logs": paths.logs, "models": lab().settings.models_dir}
        await asyncio.to_thread(procs.show_folder, folders[what])
        return {"ok": True}

    # -- events -------------------------------------------------------------------------------------

    @app.websocket("/api/events")
    async def events(socket: WebSocket) -> None:
        # Browsers can't set headers on a WebSocket, so the key arrives as a subprotocol, not in the address.
        offered_protocols = socket.scope.get("subprotocols") or []
        key = next((p.removeprefix("key.") for p in offered_protocols if p.startswith("key.")), None)
        origin = socket.headers.get("origin")
        if (
            not allowed(key)
            or socket.headers.get("host") not in own_hosts
            or (origin and origin not in origins)
        ):
            await socket.close(4401)
            return
        await socket.accept(subprotocol="modellab")
        async with lab().events.subscribe() as queue:
            reader = asyncio.create_task(_drain(socket))
            try:
                while not reader.done() and lab().events.is_listening(queue):
                    waiting = asyncio.create_task(queue.get())
                    await asyncio.wait({waiting, reader}, return_when=asyncio.FIRST_COMPLETED)
                    if not waiting.done():
                        waiting.cancel()
                        break
                    await socket.send_text(json.dumps(waiting.result(), ensure_ascii=False))
            except (WebSocketDisconnect, RuntimeError):
                pass
            finally:
                reader.cancel()

    if interface is not None:
        app.mount("/", StaticFiles(directory=interface, html=True), name="interface")
    return app


def _scan_typed_path(text: str) -> list[Found]:
    path = Path(text.strip().strip('"')).expanduser()  # Explorer's “Copy as path” adds quotes
    if not path.is_absolute():
        raise LibraryError("Enter the full path, for example D:\\Models or \\\\nas\\models.")
    try:
        return scan(path)
    except OSError as exc:  # no permission, or a network drive that went away in the middle
        raise LibraryError(f"{path} can't be read: {exc.strerror or exc}") from exc


async def _drain(socket: WebSocket) -> None:
    """The client sends nothing. Reading is how a closed connection is noticed."""
    try:
        while True:
            await socket.receive_text()
    except (WebSocketDisconnect, RuntimeError):
        return


def _found(value: Any) -> Any:
    if value is None:
        raise HTTPException(404, "This no longer exists.")
    return value
