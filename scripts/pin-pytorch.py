"""Write backend/src/modellab/pytorch.json: every package the app downloads to run Hugging Face weights.

The versions come from backend/uv.lock, so the app installs exactly what the tests ran with. Run it after the
lock file changes:

    uv run --with packaging --with httpx python scripts/pin-pytorch.py
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import httpx
from packaging.markers import Marker, default_environment
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "backend" / "src" / "modellab" / "pytorch.json"
PYTHON = "3.13"
PLATFORM = "win_amd64"
# Measured after unpacking, without the parts the app leaves out. Rounded up.
UNPACKED = 3_300_000_000

ENVIRONMENT = {
    **default_environment(),
    "sys_platform": "win32",
    "os_name": "nt",
    "platform_system": "Windows",
    "platform_machine": "AMD64",
    "python_version": PYTHON,
    "python_full_version": f"{PYTHON}.0",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
}


def needed(entry: dict) -> bool:
    return "marker" not in entry or Marker(entry["marker"]).evaluate(ENVIRONMENT)


class Lock:
    def __init__(self, path: Path):
        self.packages: dict[str, list[dict]] = {}
        for package in tomllib.loads(path.read_text(encoding="utf-8"))["package"]:
            self.packages.setdefault(package["name"], []).append(package)

    def pick(self, entry: dict) -> dict:
        found = self.packages[entry["name"]]
        if "version" in entry:
            found = [p for p in found if p["version"] == entry["version"]]
        usable = [
            p
            for p in found
            if not p.get("resolution-markers")
            or any(Marker(m).evaluate(ENVIRONMENT) for m in p["resolution-markers"])
        ]
        assert len(usable) == 1, f"{entry['name']}: {[p['version'] for p in usable]}"
        return usable[0]

    def closure(self, entries: list[dict]) -> dict[str, dict]:
        """These packages and everything they need."""
        seen: dict[str, dict] = {}
        waiting = [e for e in entries if needed(e)]
        while waiting:
            entry = waiting.pop()
            package = self.pick(entry)
            extras = [d for x in entry.get("extra", []) for d in package["optional-dependencies"].get(x, [])]
            if package["name"] not in seen or extras:
                seen[package["name"]] = package
                waiting += [d for d in [*package.get("dependencies", []), *extras] if needed(d)]
        return seen


def wheel_for(package: dict) -> dict:
    major_minor = tuple(int(n) for n in PYTHON.split("."))
    tags = [
        *cpython_tags(major_minor, platforms=[PLATFORM]),
        *compatible_tags(major_minor, interpreter="cp" + PYTHON.replace(".", ""), platforms=[PLATFORM]),
    ]
    order = {tag: n for n, tag in enumerate(tags)}
    ranked = []
    for wheel in package["wheels"]:
        name = httpx.URL(wheel["url"]).path.rsplit("/", 1)[-1]
        ranks = [order[t] for t in parse_wheel_filename(name)[3] if t in order]
        if ranks:
            ranked.append((min(ranks), wheel))
    assert ranked, f"{package['name']} has no wheel for {PLATFORM}"
    return min(ranked, key=lambda r: r[0])[1]


def main() -> None:
    lock = Lock(ROOT / "backend" / "uv.lock")
    own = lock.packages["modellab"][0]
    base = lock.closure(own["dependencies"])
    extra = lock.closure(own["optional-dependencies"]["transformers"])
    files = []
    with httpx.Client(follow_redirects=True, timeout=60) as http:
        for name in sorted(extra.keys() - base.keys()):
            wheel = wheel_for(extra[name])
            size = wheel.get("size")
            if not size:
                size = int(http.head(wheel["url"]).raise_for_status().headers["content-length"])
            algorithm, digest = wheel["hash"].split(":")
            assert algorithm == "sha256"
            files.append({"url": wheel["url"], "sha256": digest, "size": size})
            print(f"{name} {extra[name]['version']}: {size / 1e6:.1f} MB")
    files.sort(key=lambda f: f["size"])  # small ones first, so a problem shows before the long download
    manifest = {
        "built_for": {"platform": "win32", "python": PYTHON},
        "versions": {name: extra[name]["version"] for name in ("torch", "transformers")},
        "unpacked": UNPACKED,
        "files": files,
    }
    TARGET.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
