"""Conversations from the playground as files."""

from __future__ import annotations

import json
from typing import Any

from . import __version__
from .db import now

SCHEMA = "modellab.conversation/1"


def as_text(kind: str, model: str, system: str, settings: dict[str, Any], turns: list[dict[str, str]]) -> str:
    """As Markdown for reading, or as JSON for other programs."""
    if kind == "json":
        data = {
            "schema": SCHEMA,
            "exported_at": now(),
            "app_version": __version__,
            "model": model,
            "settings": settings,
            "system": system,
            "turns": turns,
        }
        return json.dumps(data, ensure_ascii=False, indent=2)
    parts = [f"# Conversation with {model}"]
    if settings:
        parts.append(", ".join(f"{name.replace('_', ' ')} {value}" for name, value in settings.items()))
    if system.strip():
        parts.append(f"## System prompt\n\n{system.strip()}")
    for turn in turns:
        parts.append(f"## {'You' if turn['role'] == 'user' else model}\n\n{turn['content'].strip()}")
    return "\n\n".join(parts) + "\n"
