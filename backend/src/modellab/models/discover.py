"""Look for models other programs have already downloaded, so nothing is stored twice."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .inspect import Found, InspectError, scan


def discover() -> list[dict[str, Any]]:
    places = [
        ("hugging_face", "Hugging Face cache", _hf_cache(), _scan_hf_cache),
        ("lm_studio", "LM Studio", _lm_studio(), _scan_folder),
        ("ollama", "Ollama", _ollama(), _scan_ollama),
    ]
    out = []
    for key, label, root, scanner in places:
        if root is None or not root.is_dir():
            continue
        try:
            items = scanner(root)
        except OSError:
            items = []
        out.append({"key": key, "label": label, "root": str(root), "items": [i.as_dict() for i in items]})
    return out


def _hf_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME")
    return (Path(home) if home else Path.home() / ".cache" / "huggingface") / "hub"


def _scan_hf_cache(root: Path) -> list[Found]:
    found: list[Found] = []
    for repo in sorted(root.glob("models--*")):
        snapshot = _current_snapshot(repo)
        if snapshot is None:
            continue
        try:
            found.extend(scan(snapshot, max_depth=2))
        except InspectError:
            continue
    return found


def _current_snapshot(repo: Path) -> Path | None:
    try:
        commit = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
        if commit and (repo / "snapshots" / commit).is_dir():
            return repo / "snapshots" / commit
    except OSError:
        pass
    snapshots = [p for p in (repo / "snapshots").glob("*") if p.is_dir()]
    return max(snapshots, key=lambda p: p.stat().st_mtime, default=None)


def _lm_studio() -> Path | None:
    pointer = Path.home() / ".lmstudio-home-pointer"
    homes = []
    if pointer.is_file():
        homes.append(Path(pointer.read_text(encoding="utf-8").strip()))
    homes += [Path.home() / ".lmstudio", Path.home() / ".cache" / "lm-studio"]
    return next((h / "models" for h in homes if (h / "models").is_dir()), None)


def _scan_folder(root: Path) -> list[Found]:
    try:
        return scan(root, max_depth=4)
    except InspectError:
        return []


def _ollama() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def _scan_ollama(root: Path) -> list[Found]:
    """Ollama stores plain GGUF files under their hash. The manifest says which model each belongs to."""
    found = []
    manifests = root / "manifests"
    for manifest in sorted(p for p in manifests.rglob("*") if p.is_file()):
        try:
            layers = json.loads(manifest.read_text(encoding="utf-8")).get("layers", [])
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            continue
        weights = [la for la in layers if la.get("mediaType") == "application/vnd.ollama.image.model"]
        if len(weights) != 1:
            continue
        digest = str(weights[0].get("digest", ""))
        blob = root / "blobs" / digest.replace(":", "-")
        if not digest.startswith("sha256:") or not blob.is_file():
            continue
        parts = manifest.relative_to(manifests).parts  # registry / namespace / model / tag
        owner = "" if len(parts) < 4 or parts[-3] == "library" else f"{parts[-3]}/"
        found.append(Found(str(blob), f"{owner}{parts[-2]}:{parts[-1]}", "gguf", blob.stat().st_size))
    return found
