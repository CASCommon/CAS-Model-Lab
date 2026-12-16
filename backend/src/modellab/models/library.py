"""The model library: what has been imported, and where each model comes from."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .. import net
from ..db import Database, new_id, now
from ..hardware import Hardware
from ..settings import SecretStore
from .estimate import Shape, fit
from .inspect import InspectError, ModelFacts, inspect

log = logging.getLogger(__name__)


_FACTS = (
    "id", "name", "format", "source", "location", "repo_id", "revision", "architecture", "param_count",
    "quantization", "context_length", "license", "tokenizer", "size_bytes", "variant", "variant_reason",
    "has_chat_template", "fingerprint",
)  # fmt: skip


class LibraryError(ValueError):
    """A problem to show the user as it is."""


def facts_of(model: dict[str, Any]) -> dict[str, Any]:
    """What a result keeps about its model, so that it stays readable after the model is gone."""
    return {k: model[k] for k in _FACTS}


class Library:
    def __init__(self, db: Database, hardware: Hardware, secrets: SecretStore):
        self._db = db
        self._hardware = hardware
        self._secrets = secrets

    # -- models -------------------------------------------------------------------------------------

    def list(self) -> list[dict[str, Any]]:
        return [_model(r) for r in self._db.all("SELECT * FROM models ORDER BY created_at DESC")]

    def get(self, model_id: str) -> dict[str, Any] | None:
        row = self._db.one("SELECT * FROM models WHERE id = ?", (model_id,))
        return _model(row) if row else None

    def add_path(
        self, path: Path, *, source: str = "local", managed: bool = False, name: str | None = None
    ) -> dict:
        """Import a model file or folder by reference. The files are read, never copied or changed."""
        path = Path(os.path.abspath(path))
        try:
            facts = inspect(path)
        except InspectError as exc:
            raise LibraryError(str(exc)) from exc
        except OSError as exc:
            raise LibraryError(f"{path} can't be read: {exc.strerror or exc}") from exc
        if name:
            facts.name = name
        return self._save(facts, source=source, managed=managed)

    def _save(self, facts: ModelFacts, *, source: str, managed: bool) -> dict[str, Any]:
        values = {
            "name": facts.name,
            "format": facts.format,
            "source": source,
            "repo_id": facts.repo_id,
            "revision": facts.revision,
            "architecture": facts.architecture,
            "param_count": facts.param_count,
            "quantization": facts.quantization,
            "context_length": facts.context_length,
            "license": facts.license,
            "tokenizer": facts.tokenizer,
            "size_bytes": facts.size_bytes,
            "variant": facts.variant,
            "variant_reason": facts.variant_reason,
            "has_chat_template": facts.has_chat_template,
            "fingerprint": facts.fingerprint,
            "details": {"files": facts.files, "shape": facts.shape},
            "issues": facts.issues,
            "updated_at": now(),
        }
        existing = self._db.one(
            "SELECT id FROM models WHERE location = ? AND endpoint_id IS NULL", (facts.location,)
        )
        if existing:  # importing again refreshes the facts and keeps the user's own choices
            self._db.update("models", existing["id"], values)
            return self.get(existing["id"])  # type: ignore[return-value]
        model_id = new_id("m")
        self._db.insert(
            "models",
            {"id": model_id, "location": facts.location, "managed": managed, "created_at": now(), **values},
        )
        return self.get(model_id)  # type: ignore[return-value]

    def update(self, model_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        allowed = {k: v for k, v in changes.items() if k in ("name", "variant_override")}
        if "name" in allowed:
            allowed["name"] = str(allowed["name"]).strip()[:120]
            if not allowed["name"]:
                raise LibraryError("A model needs a name.")
        if allowed.get("variant_override") not in (None, "base", "instruct"):
            raise LibraryError("Choose base or instruct.")
        if allowed:
            self._db.update("models", model_id, {**allowed, "updated_at": now()})
        return self._require(model_id)

    def remove(self, model_id: str, *, delete_files: bool = False) -> None:
        """Forget a model. Files are only ever deleted when Model Lab downloaded them itself."""
        model = self._require(model_id)
        if delete_files:
            if not model["managed"]:
                raise LibraryError("Model Lab didn't download these files, so it won't delete them.")
            self._delete_files(model)
        self._db.execute("DELETE FROM models WHERE id = ?", (model_id,))

    def _delete_files(self, model: dict[str, Any]) -> None:
        location = Path(model["location"])
        folder = location if model["format"] == "safetensors" else location.parent
        shared = [
            m for m in self.list() if m["id"] != model["id"] and Path(m["location"]).is_relative_to(folder)
        ]
        try:
            if model["format"] == "gguf":
                for name in model["details"]["files"]:
                    (folder / name).unlink(missing_ok=True)
            if not shared and (model["format"] == "safetensors" or not any(folder.rglob("*.gguf"))):
                shutil.rmtree(folder)
        except OSError as exc:
            raise LibraryError(f"The files could not be deleted: {exc.strerror or exc}") from exc

    def _require(self, model_id: str) -> dict[str, Any]:
        model = self.get(model_id)
        if model is None:
            raise LibraryError("This model is no longer in the library.")
        return model

    def fit(self, model: dict[str, Any], context: int) -> dict[str, Any] | None:
        """Whether a model fits this computer. None for models that run elsewhere."""
        if model["format"] == "remote" or not model["size_bytes"]:
            return None
        hardware = self._hardware.snapshot()
        shape = model["details"].get("shape")
        return fit(
            weights=model["size_bytes"],
            shape=Shape(**shape) if shape else None,
            model_context=model["context_length"],
            wanted_context=context,
            can_split=model["format"] == "gguf",
            gpus=hardware["gpus"],
            ram_total=hardware["ram_total"],
        )

    def check_files(self) -> dict[str, bool]:
        """Which models still have their files. Can be slow for a sleeping NAS, so run it in a thread."""
        return {m["id"]: os.path.exists(m["location"]) for m in self.list() if m["format"] != "remote"}

    # -- servers ------------------------------------------------------------------------------------

    def endpoints(self) -> list[dict[str, Any]]:
        return [_endpoint(r) for r in self._db.all("SELECT * FROM endpoints ORDER BY created_at")]

    def endpoint(self, endpoint_id: str | None) -> dict[str, Any] | None:
        row = self._db.one("SELECT * FROM endpoints WHERE id = ?", (endpoint_id,))
        return _endpoint(row) if row else None

    def endpoint_key(self, endpoint_id: str) -> str | None:
        return self._secrets.get(f"endpoint:{endpoint_id}")

    def add_endpoint(
        self, *, name: str, kind: str, base_url: str, key: str | None, external_ok: bool
    ) -> dict:
        base_url = clean_address(base_url)
        external = net.is_external(base_url)
        if external and not external_ok:
            raise LibraryError(
                "This address is outside your network. "
                "Prompts and answers would be sent there, so you need to allow it."
            )
        if external and key and base_url.startswith("http://"):
            raise LibraryError(
                "This address isn't encrypted, so the key would be readable on the way. Use https."
            )
        endpoint_id = new_id("ep")
        if key:
            self._secrets.set(f"endpoint:{endpoint_id}", key)
        self._db.insert(
            "endpoints",
            {
                "id": endpoint_id,
                "name": name.strip()[:80] or base_url,
                "kind": kind,
                "base_url": base_url,
                "external": external,
                "external_ok": external and external_ok,
                "has_key": bool(key),
                "created_at": now(),
            },
        )
        return self.endpoint(endpoint_id)  # type: ignore[return-value]

    def remove_endpoint(self, endpoint_id: str) -> None:
        self._secrets.delete(f"endpoint:{endpoint_id}")
        self._db.execute("DELETE FROM endpoints WHERE id = ?", (endpoint_id,))

    def add_remote(self, endpoint_id: str, offered: dict[str, Any]) -> dict[str, Any]:
        """Import a model that a server offers. Facts the server doesn't state stay empty."""
        from .classify import classify

        location = str(offered["location"])
        variant = classify([location, offered.get("name")], has_chat_template=True)
        values = {
            "name": str(offered.get("name") or location)[:120],
            **{
                k: offered.get(k)
                for k in (
                    "architecture",
                    "param_count",
                    "quantization",
                    "context_length",
                    "license",
                    "size_bytes",
                    "revision",
                )
            },
            "variant": variant.variant,
            "variant_reason": variant.reason,
            "has_chat_template": True,
            "updated_at": now(),
        }
        existing = self._db.one(
            "SELECT id FROM models WHERE location = ? AND endpoint_id = ?", (location, endpoint_id)
        )
        if existing:
            self._db.update("models", existing["id"], values)
            return self.get(existing["id"])  # type: ignore[return-value]
        model_id = new_id("m")
        self._db.insert(
            "models",
            {
                "id": model_id,
                "format": "remote",
                "source": "endpoint",
                "location": location,
                "endpoint_id": endpoint_id,
                "created_at": now(),
                **values,
            },
        )
        return self.get(model_id)  # type: ignore[return-value]


def clean_address(url: str) -> str:
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query:
        raise LibraryError("Enter an address like http://127.0.0.1:1234.")
    for suffix in ("/v1", "/api"):  # people paste the API path, and Model Lab adds it itself
        url = url.removesuffix(suffix)
    return url


def _model(row: dict[str, Any]) -> dict[str, Any]:
    out = {**row, "details": json.loads(row["details"]), "issues": json.loads(row["issues"])}
    out["managed"] = bool(row["managed"])
    out["has_chat_template"] = bool(row["has_chat_template"])
    out["detected_variant"] = row["variant"]
    out["variant"] = row["variant_override"] or row["variant"]
    return out


def _endpoint(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "external": bool(row["external"]),
        "external_ok": bool(row["external_ok"]),
        "has_key": bool(row["has_key"]),
    }
