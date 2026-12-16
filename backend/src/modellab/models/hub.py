"""Work out exactly what to download from a Hugging Face repository.

Repositories often hold much more than the model. SmolLM3-3B-Base is a 6 GB model in a 42 GB repository,
because it also carries ONNX exports. Model Lab lists the weights, configuration, tokenizer and license,
and never downloads scripts or pickle checkpoints.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

import httpx

from .. import net
from .inspect import _QUANT_SUFFIX, _SPLIT

HUB = "https://huggingface.co"

_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
_KEEP = re.compile(
    r"^(README\.md|(LICENSE|LICENCE|NOTICE|COPYING)[\w.-]*|[\w.-]+\.(json|jinja|model|tiktoken)|merges\.txt|vocab\.txt)$",
    re.I,
)


class HubError(RuntimeError):
    """A problem to show the user as it is."""


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int
    sha256: str | None  # large files
    git_sha1: str | None  # small files, hashed the way git does it


@dataclass
class Choice:
    """One thing the user can download from a repository."""

    key: str
    label: str
    format: str
    files: list[RemoteFile]

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


@dataclass
class Repo:
    repo_id: str
    revision: str
    license: str | None
    gated: bool
    custom_code: bool
    base_model: str | None
    param_count: int | None
    total_bytes: int
    choices: list[Choice] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for choice, raw in zip(self.choices, out["choices"], strict=True):
            raw["size"] = choice.size
            raw["files"] = [{"path": f.path, "size": f.size} for f in choice.files]
        return out


def parse_reference(text: str) -> tuple[str, str]:
    """Accept `owner/name`, `owner/name@revision` or a huggingface.co address."""
    text = text.strip()
    revision = "main"
    match = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/(.+)$", text)
    if match:
        parts = match.group(1).split("?")[0].split("#")[0].strip("/").split("/")
        text = "/".join(parts[:2])
        if len(parts) >= 4 and parts[2] in ("tree", "blob"):
            revision = parts[3]
    elif "@" in text:
        text, revision = text.split("@", 1)
    if not _REPO.match(text) or ".." in text or not re.fullmatch(r"[\w./-]+", revision) or ".." in revision:
        raise HubError("Enter a repository as owner/name, for example Qwen/Qwen3-4B-Base.")
    return text, revision


def look_up(reference: str, token: str | None = None, *, http: httpx.Client | None = None) -> Repo:
    repo_id, revision = parse_reference(reference)
    owned = http is None
    http = http or net.client()
    try:
        info = _get_json(http, f"/api/models/{repo_id}/revision/{revision}?blobs=true", repo_id, token)
        files = {f.path: f for f in map(_remote_file, info.get("siblings", [])) if _safe(f.path)}
        card = info.get("cardData") or {}
        stated = card.get("license")
        if isinstance(stated, list):
            stated = ", ".join(map(str, stated))
        if stated in (None, "other"):
            stated = card.get("license_name") or stated
        base = card.get("base_model")
        repo = Repo(
            repo_id=info.get("id") or repo_id,
            revision=info["sha"],
            license=stated,
            gated=bool(info.get("gated")),
            custom_code="custom_code" in (info.get("tags") or []),
            base_model=base[0]
            if isinstance(base, list) and base
            else base
            if isinstance(base, str)
            else None,
            param_count=(info.get("safetensors") or {}).get("total"),
            total_bytes=sum(f.size for f in files.values()),
        )
        extras = [f for p, f in files.items() if "/" not in p and _KEEP.match(p) and f.size < 200_000_000]
        weights = _safetensors_weights(http, repo, files, token)
        if weights and "config.json" in files:
            repo.choices.append(Choice("safetensors", "Original weights", "safetensors", weights + extras))
        notes = [f for f in extras if re.match(r"(?i)(readme|licen[sc]e|notice)", f.path)]
        repo.choices.extend(_gguf_choices(files, notes))
    except httpx.HTTPError as exc:
        raise HubError(
            f"Hugging Face could not be reached ({type(exc).__name__}). Check your connection."
        ) from exc
    finally:
        if owned:
            http.close()
    if not repo.choices:
        pickles = any(p.endswith((".bin", ".pt", ".pth", ".ckpt")) for p in files)
        raise HubError(
            f"{repo.repo_id} only has pickle checkpoints, which can run hidden code when opened. "
            "Look for a safetensors or GGUF version."
            if pickles
            else f"{repo.repo_id} has no safetensors or GGUF weights."
        )
    return repo


def file_url(repo_id: str, revision: str, path: str) -> str:
    return f"{HUB}/{repo_id}/resolve/{revision}/{path}"


def auth_headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _get_json(http: httpx.Client, path: str, repo_id: str, token: str | None) -> dict[str, Any]:
    response = http.get(HUB + path, headers=auth_headers(token))
    raise_for_access(response, repo_id, bool(token))
    return response.json()


def raise_for_access(response: httpx.Response, repo_id: str, has_token: bool) -> None:
    code = response.status_code
    if code in (401, 404):
        hint = "" if has_token else " If it is private, add a Hugging Face token in Settings."
        raise HubError(f"Hugging Face has no public repository or file there for {repo_id}.{hint}")
    if code == 403:
        raise HubError(
            f"{repo_id} is gated. Accept its terms on huggingface.co, then add your access token in Settings."
        )
    if code == 429:
        raise HubError("Hugging Face is limiting requests right now. Try again in a few minutes.")
    if code >= 400:
        raise HubError(f"Hugging Face answered with error {code}. Try again later.")


def _remote_file(raw: dict[str, Any]) -> RemoteFile:
    lfs = raw.get("lfs") or {}
    return RemoteFile(
        path=str(raw.get("rfilename", "")),
        size=int(lfs.get("size") or raw.get("size") or 0),
        sha256=lfs.get("sha256"),
        git_sha1=None if lfs else raw.get("blobId"),
    )


def _safe(path: str) -> bool:
    """Reject names that could land outside the target folder or that Windows can't store."""
    parts = PurePosixPath(path).parts
    return (
        bool(parts)
        and not path.startswith("/")
        and not any(
            p in ("..", ".") or re.search(r'[<>:"\\|?*\x00-\x1f]', p) or p.endswith((".", " ")) for p in parts
        )
    )


def _safetensors_weights(
    http: httpx.Client, repo: Repo, files: dict[str, RemoteFile], token: str | None
) -> list[RemoteFile]:
    if "model.safetensors.index.json" in files:
        response = http.get(
            file_url(repo.repo_id, repo.revision, "model.safetensors.index.json"), headers=auth_headers(token)
        )
        raise_for_access(response, repo.repo_id, bool(token))
        names = sorted(set(response.json().get("weight_map", {}).values()))
        missing = [n for n in names if n not in files]
        if missing:
            raise HubError(f"{repo.repo_id} lists a weight file that is not there: {missing[0]}.")
        return [files[n] for n in names]
    if "model.safetensors" in files:
        return [files["model.safetensors"]]
    return [f for p, f in sorted(files.items()) if "/" not in p and p.endswith(".safetensors")]


def _gguf_choices(files: dict[str, RemoteFile], notes: list[RemoteFile]) -> list[Choice]:
    groups: dict[str, list[RemoteFile]] = defaultdict(list)
    for path, file in files.items():
        name = PurePosixPath(path).name
        if not name.lower().endswith(".gguf") or re.search(r"mmproj|imatrix", name, re.I):
            continue
        split = _SPLIT.match(name)
        groups[f"{PurePosixPath(path).parent}/{split['stem']}" if split else path].append(file)
    choices = []
    for key, members in groups.items():
        members.sort(key=lambda f: f.path)
        stem = PurePosixPath(key).name.removesuffix(".gguf")
        quant = _QUANT_SUFFIX.search(stem)
        label = quant.group(0).lstrip("-._ ").upper() if quant else stem
        choices.append(Choice(key, label, "gguf", members + notes))
    return sorted(choices, key=lambda c: c.size)
