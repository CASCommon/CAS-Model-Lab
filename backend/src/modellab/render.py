"""Turn a page into a PDF or a picture with a browser that is already on this computer.

Windows comes with Edge. It runs without a window, with an empty profile of its own and without the internet,
and it only gets the page that Model Lab wrote. It is asked through its DevTools connection, because that is
the one way that gives exact picture sizes.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil
from websockets.exceptions import WebSocketException
from websockets.sync.client import ClientConnection, connect

from . import procs

log = logging.getLogger(__name__)

PAPER = {"letter": (8.5, 11.0), "a4": (8.27, 11.69)}  # inches
# Chrome refuses to start as root on Linux with its sandbox on. That is the case in containers.
_NEEDED_FOR_ROOT = ["--no-sandbox"] if hasattr(os, "geteuid") and os.geteuid() == 0 else []
_FOOTER = (
    '<div style="width: 100%; padding: 0 0.6in; font: 8px sans-serif; color: #6d6078; text-align: right">'
    'Page <span class="pageNumber"></span> of <span class="totalPages"></span></div>'
)
_INSTEAD = "Save the report as a web page instead. Any browser can open it and print it as a PDF."
_STEP_SECONDS = 30
_PRINT_SECONDS = 120  # a report can have hundreds of pages


class RenderError(RuntimeError):
    """A problem to show the user as it is."""


def find_browser() -> Path | None:
    """Edge, Chrome or Chromium. None if there is none."""
    if sys.platform == "win32":
        places = [os.environ.get(name) for name in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
        for program in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            for place in filter(None, places):
                if (path := Path(place, program)).is_file():
                    return path
        return None
    if sys.platform == "darwin":
        for name in ("Google Chrome", "Microsoft Edge", "Chromium"):
            if (path := Path(f"/Applications/{name}.app/Contents/MacOS/{name}")).is_file():
                return path
        return None
    names = ("google-chrome", "microsoft-edge", "chromium", "chromium-browser")
    return next((Path(found) for name in names if (found := shutil.which(name))), None)


def pdf(html: str, paper: str) -> bytes:
    width, height = PAPER[paper]
    return _ask(
        html,
        "Page.printToPDF",
        {
            "paperWidth": width,
            "paperHeight": height,
            "printBackground": True,
            "preferCSSPageSize": False,
            "marginTop": 0.6,
            "marginBottom": 0.75,
            "marginLeft": 0.6,
            "marginRight": 0.6,
            "displayHeaderFooter": True,
            "headerTemplate": "<span></span>",
            "footerTemplate": _FOOTER,
        },
    )


def picture(html: str, width: int, height: int) -> bytes:
    """A PNG at twice the given size, so that it stays sharp on good screens."""
    return _ask(
        html,
        "Page.captureScreenshot",
        {"format": "png", "clip": {"x": 0, "y": 0, "width": width, "height": height, "scale": 1}},
        size=(width, height),
    )


def _ask(html: str, method: str, options: dict[str, Any], size: tuple[int, int] = (1000, 1300)) -> bytes:
    browser = find_browser()
    if browser is None:
        raise RenderError(f"This needs Microsoft Edge or Google Chrome, and neither was found. {_INSTEAD}")
    with tempfile.TemporaryDirectory(prefix="modellab-", ignore_cleanup_errors=True) as folder:
        command = [
            str(browser), "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={folder}",
            "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync",
            "--disable-gpu", "--disable-background-networking", "--disable-component-update",
            "--disable-default-apps", "--disable-component-extensions-with-background-pages",
            "--disable-breakpad",  # a crash report could contain parts of the page
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--mute-audio", "--hide-scrollbars",
            *_NEEDED_FOR_ROOT, "about:blank",
        ]  # fmt: skip
        silent = {name: subprocess.DEVNULL for name in ("stdin", "stdout", "stderr")}
        process = None
        try:
            process = procs.spawn(command, **silent)
            return _drive(Path(folder), process, html, method, options, size)
        except (OSError, WebSocketException, TimeoutError, KeyError) as exc:
            log.exception("%s could not render a page", browser)
            name = {"msedge": "Microsoft Edge", "chrome": "Google Chrome"}.get(browser.stem, browser.stem)
            raise RenderError(f"{name} could not create the file. {_INSTEAD}") from exc
        finally:
            if process and process.poll() != 0:  # 0 means that it closed itself as asked, with all its parts
                procs.stop(process)
                _end_helpers(Path(folder))


def _end_helpers(folder: Path) -> None:
    """A browser is several processes. After a crash some can stay, and they would keep the folder in use."""
    for other in psutil.process_iter():
        with contextlib.suppress(psutil.Error, OSError):
            if any(folder.name in part for part in other.cmdline()):
                other.kill()
                other.wait(5)


def _drive(
    folder: Path,
    process: subprocess.Popen,
    html: str,
    method: str,
    options: dict[str, Any],
    size: tuple[int, int],
) -> bytes:
    port, path = _address(folder, process)
    with connect(
        f"ws://127.0.0.1:{port}{path}", max_size=None, open_timeout=_STEP_SECONDS, proxy=None
    ) as socket:
        page = _Session(socket)
        target = page.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        page.session = page.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        page.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": size[0], "height": size[1], "deviceScaleFactor": 2, "mobile": False},
        )
        page.call("Emulation.setScriptExecutionDisabled", {"value": True})
        frame = page.call("Page.getFrameTree")["frameTree"]["frame"]["id"]
        page.call("Page.setDocumentContent", {"frameId": frame, "html": html})
        page.call(
            "Runtime.evaluate", {"expression": "document.fonts.ready.then(() => 1)", "awaitPromise": True}
        )
        data = base64.b64decode(page.call(method, options, _PRINT_SECONDS)["data"])
        page.session = None
        with contextlib.suppress(WebSocketException, OSError, KeyError):
            page.call("Browser.close")
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(5)  # or else its files are still in use when the folder is deleted
    return data


def _address(folder: Path, process: subprocess.Popen) -> tuple[int, str]:
    """The browser picks a free port and writes it into its profile."""
    end = time.monotonic() + _STEP_SECONDS
    while time.monotonic() < end:
        with contextlib.suppress(OSError, ValueError):
            port, path = (folder / "DevToolsActivePort").read_text(encoding="utf-8").split("\n")[:2]
            return int(port), path.strip()
        if process.poll() is not None:
            raise OSError(f"the browser ended with code {process.returncode}")
        time.sleep(0.05)
    raise TimeoutError("the browser didn't open its DevTools connection")


class _Session:
    """Sends one command at a time and waits for its answer."""

    def __init__(self, socket: ClientConnection):
        self._socket = socket
        self._count = 0
        self.session: str | None = None

    def call(
        self, method: str, options: dict[str, Any] | None = None, seconds: float = _STEP_SECONDS
    ) -> dict[str, Any]:
        self._count += 1
        message = {"id": self._count, "method": method, "params": options or {}}
        if self.session:
            message["sessionId"] = self.session
        self._socket.send(json.dumps(message))
        while True:
            answer = json.loads(self._socket.recv(timeout=seconds))
            if answer.get("id") == self._count:
                if "error" in answer:
                    raise OSError(f"{method}: {answer['error'].get('message')}")
                return answer["result"]
