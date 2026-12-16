"""Build the files of a release: the Windows installer, the portable edition and their checksums.

    cd backend
    uv run python ../scripts/build-release.py

Runs on Windows, and on Linux with the Rust target x86_64-pc-windows-gnu, mingw-w64 and makensis. It needs
Node.js, Rust and uv. Everything else is fetched from its official source and checked against a hash.
The files end up in `release/<version>`.
"""

from __future__ import annotations

import argparse
import compileall
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import unquote

import httpx
from packaging.markers import Marker

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
TAURI = APP / "src-tauri"
BACKEND = ROOT / "backend"
BUILD = ROOT / "build"

# The Python that uv installs, too: https://github.com/astral-sh/python-build-standalone/releases
PYTHON_VERSION = "3.13.18"
PYTHON_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20261211/"
    "cpython-3.13.18%2B20261211-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
)
PYTHON_SHA256 = "4a00e4412e88a7fd2ca85331432f975f1da007e125b304a36c5b21a7a443bdfc"

# Parts of Python that the app never uses: the Tk windows, the test suite, headers, and the tools that install
# packages.
UNUSED = (
    "Scripts", "include", "libs", "tcl", "pythonw.exe", "BUILD",
    "Lib/ensurepip", "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo", "Lib/turtle.py", "Lib/test",
    "Lib/lib2to3", "Lib/pydoc_data", "Lib/site-packages/pip*",
    "DLLs/_tkinter.pyd", "DLLs/tcl*.dll", "DLLs/tk*.dll", "DLLs/_test*.pyd", "DLLs/_ctypes_test.pyd",
)  # fmt: skip

PORTABLE_NOTE = """Everything CAS Model Lab saves goes into this folder: settings, results, logs and models.
Keep this folder beside the program. Without it, the program uses your Windows profile instead.
"""


def run(*command: str | Path, cwd: Path = ROOT, **env: str) -> None:
    print("$", " ".join(str(c) for c in command), flush=True)
    program = shutil.which(str(command[0])) or str(command[0])  # npm is a .cmd file on Windows
    subprocess.run([program, *map(str, command[1:])], cwd=cwd, env={**os.environ, **env}, check=True)


def version() -> str:
    """All five places have to agree."""
    found = {
        "app/package.json": json.loads((APP / "package.json").read_text(encoding="utf-8"))["version"],
        "tauri.conf.json": json.loads((TAURI / "tauri.conf.json").read_text(encoding="utf-8"))["version"],
        "Cargo.toml": _find(TAURI / "Cargo.toml", r'^version = "([^"]+)"'),
        "pyproject.toml": _find(BACKEND / "pyproject.toml", r'^version = "([^"]+)"'),
        "__init__.py": _find(BACKEND / "src" / "modellab" / "__init__.py", r'__version__ = "([^"]+)"'),
    }
    if len(set(found.values())) != 1:
        sys.exit(f"The version numbers differ: {found}")
    return found["tauri.conf.json"]


def _find(path: Path, pattern: str) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.M)
    if not match:
        sys.exit(f"No version in {path}")
    return match.group(1)


def fetch(url: str, sha256: str) -> Path:
    target = BUILD / "downloads" / unquote(url.rsplit("/", 1)[-1])
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", target.name, flush=True)
        target.write_bytes(httpx.get(url, follow_redirects=True, timeout=120).raise_for_status().content)
    if hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
        target.unlink()
        sys.exit(f"{target.name} has the wrong hash.")
    return target


def windows_requirements(target: Path) -> set[str]:
    """Write what the lock file says for Windows, and return the names.

    The conditions are resolved here. uv calls the processor x86_64 when it installs for another system, and
    Windows calls it AMD64, so it would skip everything.
    """
    exported = subprocess.run(
        [
            "uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--format", "requirements-txt",
            "--quiet",
        ],
        cwd=BACKEND, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    windows = {
        "sys_platform": "win32",
        "platform_machine": "AMD64",
        "os_name": "nt",
        "platform_system": "Windows",
    }
    kept, names = [], set()
    for entry in re.split(r"\n(?=[a-z0-9])", exported):
        lines = [line.strip(" \\") for line in entry.splitlines() if not line.lstrip().startswith("#")]
        first, *hashes = lines or [""]
        requirement, _, marker = first.partition(" ; ")
        if requirement and (not marker or Marker(marker).evaluate(windows)):
            kept.append(" ".join([requirement, *hashes]))
            names.add(requirement.split("==")[0])
    target.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return names


def bundle_python() -> Path:
    """Python for Windows with the backend and everything it needs, ready to run."""
    home = BUILD / "python"
    shutil.rmtree(home, ignore_errors=True)
    with tarfile.open(fetch(PYTHON_URL, PYTHON_SHA256)) as tar:
        tar.extractall(BUILD, filter="data")  # its only folder is called python
    for pattern in UNUSED:
        for path in home.glob(pattern):
            shutil.rmtree(path) if path.is_dir() else path.unlink()

    packages = home / "Lib" / "site-packages"
    requirements = BUILD / "requirements.txt"
    names = windows_requirements(requirements)
    run(
        "uv", "pip", "install", "--quiet", "--require-hashes", "--no-deps", "--only-binary", ":all:",
        "--target", packages, "--python-platform", "x86_64-pc-windows-msvc",
        "--python-version", PYTHON_VERSION, "-r", requirements,
    )  # fmt: skip
    present = {re.sub(r"[-_.]+", "-", p.name.split("-")[0]).lower() for p in packages.glob("*.dist-info")}
    if missing := names - present:
        sys.exit(f"These packages were not installed: {', '.join(sorted(missing))}")
    for leftover in ("bin", "Scripts"):
        shutil.rmtree(packages / leftover, ignore_errors=True)
    for leftover in ("example.py", "README.txt"):  # from nvidia-ml-py and from Python itself
        (packages / leftover).unlink(missing_ok=True)
    shutil.copytree(
        BACKEND / "src" / "modellab", packages / "modellab", ignore=shutil.ignore_patterns("__pycache__")
    )
    # Compiled here, because the app starts faster that way and must not write beside the program. The files
    # are not compared with their sources at run time: unpacking changes the dates.
    unchecked = py_compile.PycInvalidationMode.UNCHECKED_HASH
    compileall.compile_dir(home / "Lib", quiet=1, stripdir=str(home), invalidation_mode=unchecked)
    size = sum(p.stat().st_size for p in home.rglob("*") if p.is_file())
    print(f"Python with all packages: {size / 1e6:.0f} MB")
    return home


def build_program(target: str) -> Path:
    """The desktop program and the installer, by Tauri's own tools. Returns the folder of the results."""
    run("npm", "ci", "--no-audit", "--no-fund", cwd=APP)
    run(sys.executable, ROOT / "scripts" / "collect-licenses.py")
    config = {
        "build": {"beforeBuildCommand": "npm run build"},
        "bundle": {
            "resources": {
                "../../build/python/": "python/",
                "../../LICENSE": "LICENSE.txt",
                "../../NOTICE": "NOTICE.txt",
                "../../THIRD_PARTY_LICENSES.txt": "THIRD_PARTY_LICENSES.txt",
            }
        },
    }
    if target.endswith("gnu"):
        # Microsoft's linker builds the WebView2 loader into the program. With the other one it is a file
        # beside it.
        shutil.copy2(_webview_loader(), BUILD / "WebView2Loader.dll")
        config["bundle"]["resources"]["../../build/WebView2Loader.dll"] = "WebView2Loader.dll"
    options = ("--target", target, "--bundles", "nsis", "--config", json.dumps(config))
    run("npm", "run", "tauri", "--", "build", *options, cwd=APP)
    return Path(os.environ.get("CARGO_TARGET_DIR", TAURI / "target")) / target / "release"


def _webview_loader() -> Path:
    """Microsoft's WebView2Loader.dll, as it comes with the Rust package that uses it."""
    metadata = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--manifest-path", str(TAURI / "Cargo.toml")],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    package = next(p for p in json.loads(metadata)["packages"] if p["name"] == "webview2-com-sys")
    return Path(package["manifest_path"]).parent / "x64" / "WebView2Loader.dll"


def pack_portable(output: Path, python: Path, target_zip: Path) -> None:
    folder = "CAS Model Lab"
    files = {f"{folder}/CAS Model Lab.exe": output / "cas-model-lab.exe"}
    if (loader := BUILD / "WebView2Loader.dll").exists():
        files[f"{folder}/WebView2Loader.dll"] = loader
    for name, source in (("LICENSE.txt", "LICENSE"), ("NOTICE.txt", "NOTICE")):
        files[f"{folder}/{name}"] = ROOT / source
    files[f"{folder}/THIRD_PARTY_LICENSES.txt"] = ROOT / "THIRD_PARTY_LICENSES.txt"
    for path in sorted(python.rglob("*")):
        if path.is_file():
            files[f"{folder}/python/{path.relative_to(python).as_posix()}"] = path
    with zipfile.ZipFile(target_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
        for name, path in files.items():
            out.write(path, name)
        out.writestr(f"{folder}/data/What is this folder.txt", PORTABLE_NOTE.replace("\n", "\r\n"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    default = "x86_64-pc-windows-msvc" if os.name == "nt" else "x86_64-pc-windows-gnu"
    parser.add_argument("--target", default=default, help=f"Rust target (default: {default})")
    args = parser.parse_args()

    number = version()
    BUILD.mkdir(exist_ok=True)
    (BUILD / "WebView2Loader.dll").unlink(missing_ok=True)
    python = bundle_python()
    output = build_program(args.target)

    release = ROOT / "release" / number
    shutil.rmtree(release, ignore_errors=True)
    release.mkdir(parents=True)
    installer = next((output / "bundle" / "nsis").glob(f"*{number}*-setup.exe"))
    shutil.copy2(installer, release / f"CAS-Model-Lab-{number}-setup.exe")
    pack_portable(output, python, release / f"CAS-Model-Lab-{number}-portable.zip")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(release.iterdir())]
    (release / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    for path in sorted(release.iterdir()):
        print(f"{path.stat().st_size / 1e6:8.1f} MB  {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
