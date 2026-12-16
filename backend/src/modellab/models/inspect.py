"""Find model files on disk and describe them.

Nothing here executes anything from a model repository, and nothing loads weights. Pickle checkpoints are
refused outright because opening one can run code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import gguf, safetensors_meta
from .classify import classify
from .estimate import Shape, shape_from_config

MANIFEST = ".modellab.json"

_PICKLES = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_SPLIT = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)
_QUANT_SUFFIX = re.compile(
    r"[-._ ](?:i1[-.])?(?:UD-)?(?:IQ\d\w*|Q\d\w*|[BF]F?(?:16|32)|MXFP4\w*|NVFP4\w*|TQ\d\w*|F8_E4M3)$", re.I
)
_SKIP_FOLDERS = {"node_modules", ".git", "__pycache__", "$RECYCLE.BIN", "System Volume Information"}


class InspectError(ValueError):
    """Why a path can't be used as a model. The message is shown to the user as it is."""


@dataclass
class ModelFacts:
    name: str
    format: str
    location: str
    size_bytes: int
    files: list[str]
    architecture: str | None = None
    param_count: int | None = None
    quantization: str | None = None
    context_length: int | None = None
    license: str | None = None
    tokenizer: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    has_chat_template: bool = False
    variant: str = "unknown"
    variant_reason: str = ""
    fingerprint: str | None = None
    shape: dict[str, int] | None = None
    issues: list[dict[str, str]] = field(default_factory=list)

    def warn(self, text: str) -> None:
        self.issues.append({"level": "warning", "text": text})


@dataclass(frozen=True)
class Found:
    path: str
    name: str
    format: str
    size_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# -- finding ------------------------------------------------------------------------------------------


def scan(root: Path, max_depth: int = 6, limit: int = 500) -> list[Found]:
    """List every model at or below a path. Works on local folders, mapped drives and UNC paths."""
    if not root.exists():
        raise InspectError(
            f"Nothing was found at {root}. If it is on a network drive, check that it is connected."
        )
    if root.is_file():
        if root.suffix.lower() == ".gguf":
            return [_found_gguf(root)]
        if root.suffix.lower() == ".safetensors":
            return scan(root.parent, max_depth=0)
        if root.suffix.lower() in _PICKLES:
            raise InspectError(
                f"{root.name} is a pickle checkpoint. Opening one can run hidden code, so Model Lab only "
                "reads safetensors and GGUF. Convert it to safetensors first."
            )
        raise InspectError(f"{root.name} is not a GGUF or safetensors model.")

    found: list[Found] = []
    pickles = False
    base_depth = len(root.parts)
    for folder, subfolders, names in os.walk(root, followlinks=False):
        here = Path(folder)
        subfolders[:] = sorted(d for d in subfolders if d not in _SKIP_FOLDERS)
        if len(here.parts) - base_depth >= max_depth:
            subfolders.clear()
        lower = {name.lower(): name for name in names}
        if "config.json" in lower and any(n.endswith(".safetensors") for n in lower):
            size = sum((here / n).stat().st_size for n in names if n.lower().endswith(".safetensors"))
            found.append(Found(str(here), _folder_name(here)[0], "safetensors", size))
        pickles = pickles or any(n.endswith(_PICKLES) for n in lower)
        for name in sorted(names):
            if not name.lower().endswith(".gguf") or "mmproj" in name.lower():
                continue
            split = _SPLIT.match(name)
            if split and int(split["part"]) != 1:
                continue
            found.append(_found_gguf(here / name))
        if len(found) >= limit:
            break
    if not found:
        hint = " It only holds pickle checkpoints, which can run hidden code when opened." if pickles else ""
        raise InspectError(f"No GGUF or safetensors models were found in {root}.{hint}")
    return found


def _found_gguf(path: Path) -> Found:
    parts = gguf_parts(path)
    return Found(str(path), _gguf_name(path), "gguf", sum(p.stat().st_size for p in parts if p.exists()))


def gguf_parts(path: Path) -> list[Path]:
    """Every file of a split GGUF, in order, or just the one file."""
    split = _SPLIT.match(path.name)
    if not split:
        return [path]
    total = int(split["total"])
    return [path.with_name(f"{split['stem']}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]


def _gguf_name(path: Path) -> str:
    split = _SPLIT.match(path.name)
    stem = split["stem"] if split else path.stem
    return _QUANT_SUFFIX.sub("", stem) or stem


def _folder_name(folder: Path) -> tuple[str, str | None, str | None]:
    """Return (display name, repository id, revision) for a model folder."""
    parts = folder.parts
    for i, part in enumerate(parts):
        if part.startswith("models--") and i + 2 < len(parts) and parts[i + 1] == "snapshots":
            repo = part.removeprefix("models--").replace("--", "/", 1)
            return repo.split("/")[-1], repo, parts[i + 2]
    manifest = _manifest(folder)
    if manifest.get("repo_id"):
        return manifest["repo_id"].split("/")[-1], manifest["repo_id"], manifest.get("revision")
    return folder.name, None, _revision_from_local_dir(folder)


def _manifest(folder: Path) -> dict[str, Any]:
    """The note Model Lab leaves with its own downloads. GGUF files can sit one or two folders below it."""
    for place in (folder, *list(folder.parents)[:2]):
        manifest = read_json(place / MANIFEST)
        if manifest:
            return manifest
    return {}


def _revision_from_local_dir(folder: Path) -> str | None:
    """`hf download --local-dir` records the commit next to the files."""
    note = folder / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        first = note.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    return first if re.fullmatch(r"[0-9a-f]{40}", first) else None


# -- describing ---------------------------------------------------------------------------------------


def inspect(path: Path) -> ModelFacts:
    if path.is_file() and path.suffix.lower() == ".gguf":
        return _inspect_gguf(path)
    if path.is_file() and _starts_with_gguf_magic(path):  # Ollama blobs have no extension
        return _inspect_gguf(path)
    if path.is_dir():
        return _inspect_folder(path)
    raise InspectError(f"Nothing usable was found at {path}.")


def _inspect_gguf(path: Path) -> ModelFacts:
    parts = gguf_parts(path)
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise InspectError(f"{len(missing)} of {len(parts)} parts are missing, starting with {missing[0]}.")
    try:
        headers = [gguf.read_header(p) for p in parts]
    except gguf.GGUFError as exc:
        raise InspectError(f"{path.name}: {exc}") from exc
    head = headers[0]
    for part, header in zip(parts, headers, strict=True):
        if header.data_end and part.stat().st_size < header.data_end:
            raise InspectError(
                f"{part.name} should be at least {header.data_end:,} bytes but is {part.stat().st_size:,}. "
                "The download is probably incomplete."
            )
    if head.metadata.get("general.type") in ("adapter", "mmproj"):
        raise InspectError(
            f"{path.name} is an add-on file ({head.metadata['general.type']}), not a full model."
        )
    if not head.architecture:
        raise InspectError(f"{path.name} doesn't say which architecture it uses.")

    folder_name, repo_id, revision = _folder_name(path.parent)
    vocab = head.array_lengths.get("tokenizer.ggml.tokens")
    tokenizer = " ".join(
        str(v)
        for v in (head.metadata.get("tokenizer.ggml.model"), head.metadata.get("tokenizer.ggml.pre"))
        if v
    )
    template = bool(head.metadata.get("tokenizer.chat_template"))
    name = (
        _gguf_name(path) if path.suffix.lower() == ".gguf" else head.metadata.get("general.name") or path.name
    )
    facts = ModelFacts(
        name=name,
        format="gguf",
        location=str(path),
        size_bytes=sum(p.stat().st_size for p in parts),
        files=[p.name for p in parts],
        architecture=head.architecture,
        param_count=sum(h.param_count for h in headers),
        quantization=head.quantization,
        context_length=_as_int(head.arch("context_length")),
        license=_text(head.metadata.get("general.license")) or _license_from_folder(path.parent),
        tokenizer=f"{tokenizer}, {vocab:,} tokens" if vocab else tokenizer or None,
        repo_id=repo_id,
        revision=revision,
        has_chat_template=template,
        fingerprint=fingerprint(parts),
    )
    shape = _gguf_shape(head)
    facts.shape = asdict(shape) if shape else None
    facts.variant, facts.variant_reason = classify(
        [name, _text(head.metadata.get("general.name")), repo_id, folder_name], template
    )
    return facts


def _gguf_shape(head: gguf.GGUFHeader) -> Shape | None:
    layers = _as_int(head.arch("block_count"))
    heads = head.arch("attention.head_count")
    kv_heads = head.arch("attention.head_count_kv", heads)
    width = _as_int(head.arch("embedding_length"))
    # Hybrid models list a value per layer. The largest gives a safe upper bound.
    heads = max(heads) if isinstance(heads, list) and heads else heads
    kv_heads = max(kv_heads) if isinstance(kv_heads, list) and kv_heads else kv_heads
    if not (layers and isinstance(heads, int) and heads > 0 and isinstance(kv_heads, int) and width):
        return None
    head_dim = _as_int(head.arch("attention.key_length")) or width // heads
    return Shape(layers, max(kv_heads, 1), head_dim)


def _inspect_folder(folder: Path) -> ModelFacts:
    if (folder / "adapter_config.json").exists() and not (folder / "config.json").exists():
        raise InspectError(
            f"{folder.name} is a LoRA adapter, not a full model. Merge it into its base model first."
        )
    config = read_json(folder / "config.json")
    if not config:
        raise InspectError(f"{folder} has no readable config.json.")

    index = read_json(folder / "model.safetensors.index.json")
    if index.get("weight_map"):
        names = sorted(set(index["weight_map"].values()))
        if any(not isinstance(n, str) or Path(n).name != n for n in names):
            raise InspectError("The weight index points outside the model folder.")
    elif (folder / "model.safetensors").exists():
        names = ["model.safetensors"]
    else:
        names = sorted(p.name for p in folder.glob("*.safetensors"))
    if not names:
        raise InspectError(f"{folder} has no safetensors weights.")
    weights = [folder / n for n in names]
    missing = [p.name for p in weights if not p.exists()]
    if missing:
        raise InspectError(
            f"{len(missing)} of {len(weights)} weight files are missing, starting with {missing[0]}."
        )

    total = safetensors_meta.SafetensorsSummary()
    try:
        for weight in weights:
            total.add(safetensors_meta.read_summary(weight))
    except safetensors_meta.SafetensorsError as exc:
        raise InspectError(str(exc)) from exc

    name, repo_id, revision = _folder_name(folder)
    tokenizer_config = read_json(folder / "tokenizer_config.json")
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    template = bool(tokenizer_config.get("chat_template")) or any(
        (folder / n).exists() for n in ("chat_template.jinja", "chat_template.json")
    )
    architectures = config.get("architectures") or []
    facts = ModelFacts(
        name=name,
        format="safetensors",
        location=str(folder),
        size_bytes=total.size_bytes,
        files=names,
        architecture=_text(architectures[0]) if architectures else _text(config.get("model_type")),
        param_count=None if total.packed else total.float_params,
        quantization=_folder_quantization(config, total.main_dtype),
        context_length=_context(config) or _context(text_config),
        license=_license_from_folder(folder),
        tokenizer=_folder_tokenizer(tokenizer_config, config, text_config),
        repo_id=repo_id,
        revision=revision,
        has_chat_template=template,
        fingerprint=fingerprint(weights),
    )
    shape = shape_from_config(config)
    facts.shape = asdict(shape) if shape else None
    facts.variant, facts.variant_reason = classify([repo_id, name], template)
    if total.packed:
        facts.warn(
            "These weights are stored in packed form, so the parameter count can't be read from the files."
        )
    if config.get("auto_map") or tokenizer_config.get("auto_map"):
        facts.warn(
            "This repository includes its own Python code. Model Lab never runs it, so the model only loads "
            "if Transformers supports the architecture by itself."
        )
    if not any(
        (folder / n).exists() for n in ("tokenizer.json", "tokenizer.model", "vocab.json", "tekken.json")
    ):
        facts.warn("No tokenizer files were found, so the model can't be loaded yet.")
    return facts


def _folder_quantization(config: dict[str, Any], dtype: str | None) -> str | None:
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        return dtype
    method = str(quant.get("quant_method") or "quantized")
    bits = quant.get("bits") or (4 if quant.get("load_in_4bit") else 8 if quant.get("load_in_8bit") else None)
    return f"{method} {bits}-bit" if bits else method


def _folder_tokenizer(tokenizer_config: dict, config: dict, text_config: dict) -> str | None:
    name = _text(tokenizer_config.get("tokenizer_class"))
    vocab = _as_int(config.get("vocab_size") or text_config.get("vocab_size"))
    if name and vocab:
        return f"{name}, {vocab:,} tokens"
    return name or (f"{vocab:,} tokens" if vocab else None)


def _context(config: dict[str, Any]) -> int | None:
    for key in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length"):
        value = _as_int(config.get(key))
        if value:
            return value
    return None


# -- license ------------------------------------------------------------------------------------------


def _license_from_folder(folder: Path) -> str | None:
    manifest = _manifest(folder)
    if manifest.get("license"):
        return _text(manifest["license"])
    front = read_front_matter(folder / "README.md")
    stated = front.get("license")
    if stated and stated != "other":
        return stated
    if front.get("license_name"):
        return front["license_name"]
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
        try:
            head = (folder / name).read_text(encoding="utf-8", errors="replace")[:1500]
        except OSError:
            continue
        if "Apache License" in head and "Version 2.0" in head:
            return "apache-2.0"
        if "MIT License" in head or "Permission is hereby granted, free of charge" in head:
            return "mit"
        return "see LICENSE file"
    return stated


def read_front_matter(path: Path) -> dict[str, str]:
    """Read simple `key: value` lines from a model card header."""
    try:
        with open(path, encoding="utf-8", errors="replace") as file:
            text = file.read(65536)
    except OSError:
        return {}
    match = re.match(r"﻿?---\s*\n(.*?)\n---", text, re.S)
    if not match:
        return {}
    values = {}
    for line in match.group(1).splitlines():
        pair = re.match(r"([A-Za-z_]+):\s*(\S.*)$", line)
        if pair:
            values[pair.group(1)] = pair.group(2).strip().strip("\"'")
    return values


# -- helpers ------------------------------------------------------------------------------------------


def fingerprint(files: list[Path]) -> str:
    """Identify weight files from their sizes and their first and last megabyte.

    Hashing 8 GB on every import would be slow on a NAS. This catches a swapped, re-quantized or truncated
    file. Downloads made by Model Lab are also verified against their full SHA-256.
    """
    digest = hashlib.sha256()
    window = 1 << 20
    for path in files:
        size = path.stat().st_size
        digest.update(f"{size}\n".encode())
        with open(path, "rb") as file:
            digest.update(file.read(window))
            if size > window:
                file.seek(max(window, size - window))
                digest.update(file.read(window))
    return f"quick-sha256:{digest.hexdigest()}"


def read_json(path: Path) -> dict[str, Any]:
    try:
        if path.stat().st_size > 64 * 1024 * 1024:
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _starts_with_gguf_magic(path: Path) -> bool:
    try:
        with open(path, "rb") as file:
            return file.read(4) == gguf.MAGIC
    except OSError:
        return False


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _text(value: Any) -> str | None:
    return value.strip()[:200] if isinstance(value, str) and value.strip() else None
