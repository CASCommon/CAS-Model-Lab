"""Tell base models from instruction-tuned ones, and say why.

There is no standard field for this, so the answer is always evidence, never certainty. The name comes
first: some base models (Qwen3-4B-Base is one) ship a chat template even though they were never tuned to
follow it, so a template alone proves nothing when the name says "Base".
"""

from __future__ import annotations

import re
from typing import Literal, NamedTuple

Variant = Literal["base", "instruct", "unknown"]


class Classification(NamedTuple):
    variant: Variant
    reason: str


_BASE = re.compile(r"(?<![a-z])(base|pretrain(?:ed)?|foundation)(?![a-z])", re.I)
_INSTRUCT = re.compile(
    r"(?<![a-z])(instruct(?:ion)?|chat|it|sft|dpo|orpo|rlhf|thinking|reasoning|assistant|hermes|distill)(?![a-z])",
    re.I,
)


def classify(names: list[str | None], has_chat_template: bool) -> Classification:
    """`names` are the repository id, folder, file and metadata names, most trustworthy first."""
    for name in names:
        if not name:
            continue
        tail = name.replace("\\", "/").rstrip("/").split("/")[-1]
        tuned = _INSTRUCT.search(tail)
        base = _BASE.search(tail)
        if tuned:
            return Classification("instruct", f"“{tuned.group(0)}” in the name {tail}")
        if base:
            extra = " It also ships a chat template." if has_chat_template else ""
            return Classification("base", f"“{base.group(0)}” in the name {tail}.{extra}")
    if has_chat_template:
        return Classification("instruct", "It ships a chat template and nothing in the name says base.")
    return Classification("base", "It has no chat template.")
