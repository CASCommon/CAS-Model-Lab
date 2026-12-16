"""User settings and the secure store for optional API keys."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .db import Database, now
from .paths import AppPaths

log = logging.getLogger(__name__)

SERVICE_NAME = "CAS Model Lab"


class SettingsError(ValueError):
    pass


DEFAULTS: dict[str, Any] = {
    "theme": "dark",  # dark | light | system
    "models_dir": None,  # None = the models folder inside the data folder
    "llama_server_path": None,  # None = find it automatically
    "default_context": 4096,
}


class Settings:
    def __init__(self, db: Database, paths: AppPaths):
        self._db = db
        self._paths = paths

    def all(self) -> dict[str, Any]:
        values = dict(DEFAULTS)
        for row in self._db.all("SELECT key, value FROM settings"):
            if row["key"] in DEFAULTS:
                values[row["key"]] = json.loads(row["value"])
        return values

    def get(self, key: str) -> Any:
        return self.all()[key]

    def update(self, changes: dict[str, Any]) -> dict[str, Any]:
        clean = {key: self._check(key, value) for key, value in changes.items()}
        with self._db.transaction():
            for key, value in clean.items():
                self._db.insert(
                    "settings",
                    {"key": key, "value": json.dumps(value), "updated_at": now()},
                    replace=True,
                )
        return self.all()

    @property
    def models_dir(self) -> Path:
        chosen = self.get("models_dir")
        return Path(chosen) if chosen else self._paths.models

    @staticmethod
    def _check(key: str, value: Any) -> Any:
        if key not in DEFAULTS:
            raise SettingsError(f"Unknown setting: {key}")
        if key == "theme" and value not in ("dark", "light", "system"):
            raise SettingsError("Theme must be dark, light or system.")
        if key == "default_context" and not (isinstance(value, int) and 256 <= value <= 1_048_576):
            raise SettingsError("Context length must be between 256 and 1,048,576 tokens.")
        if key == "models_dir" and value:
            folder = Path(value)
            if not folder.is_absolute():
                raise SettingsError("Enter the full path of the models folder.")
            try:
                folder.mkdir(parents=True, exist_ok=True)
                probe = folder / ".modellab-write-test"
                probe.write_bytes(b"")
                probe.unlink()
            except OSError as exc:
                raise SettingsError(f"Model Lab can't write to {folder}: {exc.strerror or exc}") from exc
            return str(folder)
        if key == "llama_server_path" and value:
            if not Path(value).is_file():
                raise SettingsError(f"There is no file at {value}.")
            return str(Path(value))
        return value or None if key in ("models_dir", "llama_server_path") else value


class SecretStore:
    """API keys go to the operating system's credential store (Credential Manager on Windows).

    When a computer has no secure store, keys are kept in memory until the app closes and are never
    written to disk.
    """

    def __init__(self) -> None:
        self._memory: dict[str, str] = {}
        self._keyring = None
        self.backend = "memory"
        try:
            import keyring
            from keyring.backends import fail, null

            active = keyring.get_keyring()
            chained = getattr(active, "backends", None)  # chainer wraps the real ones
            usable = [b for b in (chained or [active]) if not isinstance(b, (fail.Keyring, null.Keyring))]
            # keyrings.alt ships plain-text backends. Those are not secure storage.
            usable = [b for b in usable if not type(b).__module__.startswith("keyrings.alt")]
            if usable:
                self._keyring = usable[0]
                self.backend = getattr(usable[0], "name", type(usable[0]).__name__)
        except Exception as exc:  # a broken credential service must not stop the app
            log.warning("No secure credential store: %s", exc)

    @property
    def persistent(self) -> bool:
        return self._keyring is not None

    def set(self, name: str, value: str) -> bool:
        """Save a secret. Returns True when it will still be there after a restart."""
        if self._keyring is not None:
            try:
                self._keyring.set_password(SERVICE_NAME, name, value)
                self._memory.pop(name, None)
                return True
            except Exception as exc:
                log.warning("The credential store refused a key: %s", type(exc).__name__)
        self._memory[name] = value
        return False

    def get(self, name: str) -> str | None:
        if name in self._memory:
            return self._memory[name]
        if self._keyring is not None:
            try:
                return self._keyring.get_password(SERVICE_NAME, name)
            except Exception as exc:
                log.warning("The credential store could not be read: %s", type(exc).__name__)
        return None

    def delete(self, name: str) -> None:
        self._memory.pop(name, None)
        if self._keyring is not None:
            try:
                self._keyring.delete_password(SERVICE_NAME, name)
            except Exception:  # already gone
                log.debug("No stored key named %s", name)
