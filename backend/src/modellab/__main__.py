"""Command line: `python -m modellab serve` for the app, plus a few commands for checking a setup."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import os
import secrets
import signal
import sqlite3
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

from . import __version__
from .db import DatabaseTooNew
from .paths import AlreadyRunning, AppPaths, default_data_dir

log = logging.getLogger("modellab")


def main(argv: list[str] | None = None) -> int:
    if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(
            encoding="utf-8", errors="replace"
        )  # old Windows consoles default to a code page
    parser = argparse.ArgumentParser(prog="modellab", description="CAS Model Lab evaluation backend")
    parser.add_argument("--data-dir", type=Path, default=None, help="where Model Lab keeps its files")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the local API for the desktop app or a browser")
    serve.add_argument("--port", type=int, default=0, help="0 picks a free port")
    serve.add_argument(
        "--interface", type=Path, default=None, help="folder with the built interface to serve"
    )
    serve.add_argument("--open", action="store_true", help="open the interface in the default browser")
    serve.add_argument(
        "--managed", action="store_true", help="started by the desktop app: read the key from stdin"
    )

    commands.add_parser("doctor", help="check hardware, llama.cpp and PyTorch")
    install = commands.add_parser("install", help="download llama.cpp or PyTorch for this computer")
    install.add_argument("engine", choices=["llama.cpp", "pytorch"])
    importer = commands.add_parser("import", help="add a model file or folder to the library")
    importer.add_argument("path", type=Path)
    commands.add_parser("models", help="list the library")
    bench = commands.add_parser("bench", help="run a benchmark on one or more models")
    bench.add_argument("models", nargs="+", help="model ids or names from `modellab models`")
    bench.add_argument(
        "--per-category", type=int, default=None, help="ask only the first N questions of each kind"
    )
    bench.add_argument(
        "--pack", default="cas-core-check", help="cas-core-check, gsm8k, arc-challenge or mmlu"
    )
    bench.add_argument("--context", type=int, default=4096)

    args = parser.parse_args(argv)
    paths = AppPaths((args.data_dir or default_data_dir()).resolve()).ensure()
    _set_up_logging(paths, to_console=args.command == "serve" and not args.managed)
    try:
        if args.command == "serve":
            return _serve(args, paths)
        return asyncio.run(_offline_command(args, paths))
    except (AlreadyRunning, DatabaseTooNew) as exc:
        return _refuse(args, str(exc), 3)
    except (OSError, sqlite3.Error) as exc:
        log.exception("Model Lab could not start")
        return _refuse(args, f"Model Lab can't use its data folder {paths.root}: {exc}", 4)


def _refuse(args: argparse.Namespace, message: str, code: int) -> int:
    """Say why nothing started, where the user will see it: in the window, or in the console."""
    if getattr(args, "managed", False):
        _say(event="error", message=message)
    else:
        print(message, file=sys.stderr)
    return code


def _set_up_logging(paths: AppPaths, to_console: bool) -> None:
    file = logging.handlers.RotatingFileHandler(
        paths.logs / "modellab.log.txt", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    handlers: list[logging.Handler] = [file]
    if to_console:
        console = logging.StreamHandler()
        # The server's own messages and the details of errors are only in the file.
        console.addFilter(lambda record: not record.name.startswith("uvicorn") and not record.exc_info)
        handlers.append(console)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    for noisy in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# -- serve --------------------------------------------------------------------------------------------


def _say(**data: Any) -> None:
    """One JSON line on stdout: how the desktop app learns the port."""
    print(json.dumps(data, ensure_ascii=False), flush=True)


def _serve(args: argparse.Namespace, paths: AppPaths) -> int:
    import uvicorn

    from .api import create_app
    from .procs import free_port, take_stdin

    pipe = take_stdin() if args.managed else None
    if pipe:
        # Through stdin rather than an argument, because other programs can read process arguments.
        token = json.loads(pipe.readline())["key"]
    else:
        token = secrets.token_urlsafe(32)
    port = args.port or free_port()
    interface = args.interface.resolve() if args.interface else None
    if interface is not None and not (interface / "index.html").is_file():
        print(f"There is no built interface in {interface}.", file=sys.stderr)
        return 2

    class Server(uvicorn.Server):
        async def startup(self, sockets: Any = None) -> None:
            await super().startup(sockets)
            if self.started:
                announce()

    def announce() -> None:
        address = f"http://127.0.0.1:{port}/"
        if args.managed:
            _say(event="ready", port=port, version=__version__)
            return
        # The key travels in the fragment, which browsers never send to any server.
        link = f"{address}#key={token}" if interface else address
        print(f"CAS Model Lab {__version__} is running at {link}\nPress Ctrl+C to stop.", flush=True)
        if args.open and interface:
            webbrowser.open(link)

    app = create_app(paths, token, port, interface)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
        server_header=False,
        ws="websockets-sansio",
        timeout_graceful_shutdown=5,
    )
    server = Server(config)

    async def run() -> None:
        loop = asyncio.get_running_loop()

        def stop() -> None:
            server.should_exit = True

        if pipe:
            # The app holds the other end of this pipe. When it closes, for any reason, we close too.
            def watch() -> None:
                while pipe.read(1):
                    pass
                loop.call_soon_threadsafe(stop)

            threading.Thread(target=watch, daemon=True).start()
        await server.serve()

    code = 0
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    except SystemExit as exc:  # how uvicorn ends when the start failed or the port is taken
        code = int(exc.code or 1)
    problem = getattr(app.state, "startup_problem", None)
    if problem is not None:
        raise problem
    return code


# -- other commands -----------------------------------------------------------------------------------


async def _offline_command(args: argparse.Namespace, paths: AppPaths) -> int:
    from .services import Services

    lab = Services(paths)
    await lab.start()
    if os.name != "nt":
        main_task = asyncio.current_task()
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, main_task.cancel)  # type: ignore[union-attr]
    try:
        if args.command == "doctor":
            return await _doctor(lab)
        if args.command == "install":
            return await _install(lab, args.engine)
        if args.command == "import":
            return _import(lab, args.path)
        if args.command == "models":
            for model in lab.library.list():
                size = f"{(model['size_bytes'] or 0) / 1e9:.1f} GB"
                print(
                    "  ".join(
                        (model["id"], model["name"], model["quantization"] or "?", size, model["variant"])
                    )
                )
            return 0
        return await _bench(lab, args)
    finally:
        await lab.stop()


async def _doctor(lab: Any) -> int:
    from .inference.base import VC_RUNTIME_HINT, EngineError
    from .inference.probe import probe_torch

    facts = lab.hardware.snapshot()
    print(f"CAS Model Lab {__version__}")
    print(f"System      {facts['os']}, {facts['cpu']['name']}, {facts['ram_total'] / 1024**3:.0f} GB RAM")
    for gpu in facts["gpus"]:
        cuda = f", driver {gpu['driver']}, CUDA {gpu['cuda_driver']}" if gpu["driver"] else ""
        print(f"GPU         {gpu['name']}, {gpu['vram_total'] / 1024**3:.0f} GB{cuda}")
    if not facts["gpus"]:
        print("GPU         none found")
    print(f"Advice      {facts['advice']['headline']}")
    for note in facts["advice"]["notes"]:
        print(f"            {note}")
    if facts["cpp_runtime"]:
        runtime = facts["cpp_runtime"]
        remedy = "" if runtime["ok"] else f". {VC_RUNTIME_HINT}"
        print(f"C++ runtime {runtime['version'] or 'missing'}{remedy}")
    healthy = await _check_llama(lab, facts["advice"])
    if facts["packages"]["torch"]:
        try:
            result = await asyncio.to_thread(probe_torch, lab.pytorch.site)
            # Without an NVIDIA card there is nothing wrong when PyTorch can't use one.
            fine = result["gpu"] or not facts["advice"]["device"].startswith("cuda")
            how = result["summary"] if result["gpu"] or not fine else "runs on the processor"
            print(f"PyTorch     {result['torch']}, Transformers {result['transformers']}, {how}")
            healthy = healthy and fine
        except EngineError as exc:
            print(f"PyTorch     {exc}")
            healthy = False
    else:
        print("PyTorch     not installed (only needed for Hugging Face weights)")
    keys = lab.secrets.backend if lab.secrets.persistent else "none, keys last until the app closes"
    print(f"Key store   {keys}")
    print(f"Data        {lab.paths.root}")
    return 0 if healthy else 1


async def _check_llama(lab: Any, advice: dict[str, Any]) -> bool:
    from .inference.base import VC_RUNTIME_HINT

    runtime = await asyncio.to_thread(lab.runtime.status, advice["llama_build"])
    if not runtime["installed"]:
        print("llama.cpp   not installed")
        return False
    if runtime["version"] is None:
        print(f"llama.cpp   does not start{'. ' + VC_RUNTIME_HINT if os.name == 'nt' else ''}")
        print(f"            {runtime['path']}")
        return False
    cards = await asyncio.to_thread(lab.runtime.graphics_cards, Path(runtime["path"]))
    use = f"can use the {' and the '.join(cards)}" if cards else "runs on the processor"
    print(f"llama.cpp   {runtime['version']}, {use}")
    print(f"            {runtime['path']}")
    if cards or advice["device"] == "cpu":
        return True
    remedy = "Check the graphics driver." if runtime["is_recommended"] else "Install the recommended version."
    print(f"            It can't use the graphics card. {remedy}")
    return False


async def _install(lab: Any, engine: str) -> int:
    from .install import InstallError

    if engine == "pytorch":
        status = lab.pytorch.status()
        ready, source = status["origin"] is not None, "PyPI and pytorch.org"
        label = "PyTorch and Transformers"
    else:
        build = lab.hardware.snapshot()["advice"]["llama_build"]
        status = await asyncio.to_thread(lab.runtime.status, build)
        ready, source = status["installed"], "its official GitHub release"
        label = f"llama.cpp for {status['recommended']['label']}" if status["recommended"] else "llama.cpp"
    if ready:
        print(f"{engine} is already here.")
        return 0
    if status["recommended"]:
        print(f"{label}, {status['recommended']['download'] / 1e6:,.0f} MB from {source}.")
    async with lab.events.subscribe() as queue:
        try:
            if engine == "pytorch":
                lab.pytorch.install(then=lambda: None)
            else:
                lab.runtime.install(build)
        except InstallError as exc:
            print(exc, file=sys.stderr)
            return 1
        shown = ""
        while True:
            event = await queue.get()
            if event["type"] != "install.progress":
                continue
            line = f"  {event['state']}, {min(100, int(event['done'] / event['total'] * 10) * 10)}%"
            if event["state"] in ("downloading", "unpacking") and line != shown:
                shown = line
                print(line, flush=True)
            elif event["state"] == "failed":
                print(event["error"], file=sys.stderr)
                return 1
            elif event["state"] == "done":
                print("Installed.")
                return 0


def _import(lab: Any, path: Path) -> int:
    from .models.inspect import InspectError, scan
    from .models.library import LibraryError

    try:
        for found in scan(path):
            model = lab.library.add_path(Path(found.path))
            print(f"{model['id']}  {model['name']}  {model['quantization'] or '?'}")
    except (InspectError, LibraryError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


async def _bench(lab: Any, args: argparse.Namespace) -> int:
    from .bench import report

    library = lab.library.list()
    chosen = []
    for wanted in args.models:
        matches = [m for m in library if wanted in (m["id"], m["name"])]
        if len(matches) != 1:
            problem = "more than one model has this name, use its id" if matches else "no such model"
            print(f"{wanted}: {problem}", file=sys.stderr)
            return 1
        chosen.append(matches[0]["id"])
    offered = lab.packs.offered()
    pack = next((p for p in offered if args.pack in (p["id"], p["sha256"])), None)
    if pack is None:
        print(f"{args.pack}: choose one of {', '.join(p['id'] for p in offered)}", file=sys.stderr)
        return 1
    async with lab.events.subscribe() as queue:
        run_id = lab.bench.create(
            pack_sha256=pack["sha256"], model_ids=chosen, context=args.context, per_category=args.per_category
        )
        while True:
            event = await queue.get()
            if event["type"] == "run.result":
                mark = "error" if event["state"] == "error" else "right" if event["passed"] else "wrong"
                print(f"  {event['done']:>5} of {event['total']}  {mark}", flush=True)
            elif event["type"] == "run.changed":
                state = lab.db.one("SELECT state FROM runs WHERE id = ?", (run_id,))["state"]
                if state in ("done", "failed", "cancelled", "paused"):
                    break
    detail = report.run_detail(lab.db, lab.packs, run_id)
    print(f"\nRun {run_id}: {detail['state']}")
    for model in detail["models"]:
        score, speed = model["score"], model["speed"]
        if model["error"]:
            print(f"  {model['model']['name']}: failed. {model['error']}")
            continue
        print(
            f"  {model['model']['name']} {model['model']['quantization']}: "
            f"{score['passed']}/{score['total']} right, "
            f"95% range {score['low']:.0%} to {score['high']:.0%}, {speed['gen_tps'] or 0:.1f} tokens/s"
        )
    for model in detail["models"]:
        for note in model["engine"]["notes"] if model["engine"] else []:
            print(f"  {model['model']['name']}: {note}")
    for note in detail["differences"]:
        print(f"  Note: {note}")
    return 0 if detail["state"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
