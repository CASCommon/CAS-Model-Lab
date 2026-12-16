"""Write THIRD_PARTY_LICENSES.txt: the license texts of everything in the Windows editions.

`build-release.py` runs it, so a release always has the right list. To refresh the file alone, build a release
first, because the list of Python packages comes from `build/python`:  python scripts/collect-licenses.py
"""

from __future__ import annotations

import email
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
PACKAGES = ROOT / "build" / "python" / "Lib" / "site-packages"
LICENSES = ROOT / "scripts" / "licenses"
TARGET = "x86_64-pc-windows-msvc"
LICENSE_FILE = re.compile(r"^(licen[sc]e|copying|notice|unlicense|ofl)", re.I)
# In the page that ships. The Tauri command line, Vite and the test tools are not.
NPM = [
    "react",
    "react-dom",
    "scheduler",
    "@tanstack/react-query",
    "@tanstack/query-core",
    "@tauri-apps/api",
    "@tauri-apps/plugin-dialog",
    "@fontsource-variable/schibsted-grotesk",
    "@fontsource/ibm-plex-mono",
]


def texts(folder: Path) -> list[str]:
    files = sorted(p for p in folder.iterdir() if p.is_file() and LICENSE_FILE.match(p.name))
    return [p.read_text(encoding="utf-8", errors="replace").strip() for p in files]


def npm_parts() -> list[tuple[str, str, list[str]]]:
    parts = []
    for name in NPM:
        folder = APP / "node_modules" / name
        info = json.loads((folder / "package.json").read_text(encoding="utf-8"))
        parts.append((f"{name} {info['version']}", str(info.get("license", "")), texts(folder)))
    return parts


def cargo(command: str, *args: str) -> str:
    call = ["cargo", command, "--manifest-path", str(APP / "src-tauri" / "Cargo.toml"), *args]
    return subprocess.run(call, capture_output=True, text=True, check=True).stdout


def rust_parts() -> list[tuple[str, str, list[str]]]:
    tree = cargo("tree", "--target", TARGET, "--edges", "normal", "--prefix", "none", "--format", "{p}")
    used = {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
    metadata = json.loads(cargo("metadata", "--format-version", "1", "--filter-platform", TARGET))
    parts = []
    for package in sorted(metadata["packages"], key=lambda p: (p["name"], p["version"])):
        if (package["name"], f"v{package['version']}") in used and package["name"] != "cas-model-lab":
            folder = Path(package["manifest_path"]).parent
            parts.append(
                (f"{package['name']} {package['version']}", package["license"] or "see text", texts(folder))
            )
    return parts


def stored(folder: str, license_ids: dict[str, str]) -> list[tuple[str, str, list[str]]]:
    """Parts whose license texts are kept in this repository."""
    return [
        (name, license_id, [(LICENSES / folder / f"{file}.txt").read_text(encoding="utf-8").strip()])
        for (name, license_id), file in zip(license_ids.items(), FILES[folder], strict=True)
    ]


FILES = {
    "benchmarks": ["ARC-Challenge", "GSM8K", "MMLU"],
    "python": ["cpython", "openssl-3", "libffi", "zlib", "liblzma", "bzip2", "expat", "mpdecimal", "sqlite"],
    ".": ["WebView2Loader"],
}


def python_parts() -> list[tuple[str, str, list[str]]]:
    parts = []
    for info in sorted(PACKAGES.glob("*.dist-info")):
        facts = email.message_from_string((info / "METADATA").read_text(encoding="utf-8"))
        license_id = facts["License-Expression"] or facts["License"] or ""
        if not license_id or "\n" in license_id:
            stated = [c.split(" :: ")[-1] for c in facts.get_all("Classifier", []) if c.startswith("License")]
            license_id = stated[0] if stated else "see text"
        found = [text for folder in (info, info / "licenses") if folder.is_dir() for text in texts(folder)]
        if not found and facts["Name"] == "nvidia-ml-py":  # the first comment of its only module
            comment = (PACKAGES / "pynvml.py").read_text(encoding="utf-8").split("#####")[1]
            found = ["\n".join(line.removeprefix("#").strip() for line in comment.strip().splitlines())]
        parts.append((f"{facts['Name']} {facts['Version']}", license_id, found))
    return parts


def main() -> None:
    parts = [
        *npm_parts(),
        *rust_parts(),
        *stored(".", {"WebView2Loader.dll 1.0.3800.47, by Microsoft": "BSD-3-Clause"}),
        *stored(
            "python",
            {
                "Python 3.13, by the Python Software Foundation": "Python-2.0",
                "OpenSSL 3": "Apache-2.0",
                "libffi": "MIT",
                "zlib": "Zlib",
                "liblzma": "0BSD",
                "bzip2": "bzip2-1.0.6",
                "Expat": "MIT",
                "mpdecimal": "BSD-2-Clause",
                "SQLite": "public domain",
            },
        ),
        *python_parts(),
        *stored("benchmarks", {"ARC-Challenge": "CC-BY-SA-4.0", "GSM8K": "MIT", "MMLU": "MIT"}),
    ]
    users: dict[str, list[str]] = defaultdict(list)
    bodies: dict[str, str] = {}
    lines = [
        "Software and benchmarks by others that are part of CAS Model Lab",
        "",
        "The list is followed by the license texts. Identical texts are printed once.",
        "",
    ]
    for name, license_id, found in parts:
        lines.append(f"{name}: {license_id}")
        for body in found:
            key = hashlib.sha256(re.sub(r"\s+", " ", body).encode()).hexdigest()
            bodies[key] = body
            users[key].append(name)
    for key, body in bodies.items():
        lines += ["", "=" * 100, "Used by: " + ", ".join(dict.fromkeys(users[key])), "=" * 100, "", body]
    target = ROOT / "THIRD_PARTY_LICENSES.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(parts)} parts, {len(bodies)} texts, {target.stat().st_size // 1024} KB")
    missing = [name for name, _, found in parts if not found]
    if missing:
        print("No license file in the package, only its stated license:", ", ".join(missing))


if __name__ == "__main__":
    main()
