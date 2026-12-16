"""Memory estimates, and whether a model fits this computer.

These are planning figures. The real numbers are measured when the model loads and are stored with every
benchmark run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GIB = 1024**3
MIB = 1024**2

# An allowance for the CUDA context, compute buffers and fragmentation. Not measured on a card yet: compare it
# with "VRAM used by the model" on the result page of the first runs, and adjust it.
_OVERHEAD = 700 * MIB
# Windows and other programs need some of the card too.
_DESKTOP_RESERVE = 1536 * MIB
_CONTEXT_STEPS = (2048, 4096, 8192, 16384, 32768, 65536, 131072)


@dataclass(frozen=True)
class Shape:
    """The numbers that decide how big the context cache is."""

    layers: int
    kv_heads: int
    head_dim: int

    def cache_bytes(self, context: int, bytes_per_value: int = 2) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * context * bytes_per_value


@dataclass(frozen=True)
class MemoryEstimate:
    weights: int
    cache: int
    overhead: int
    context: int

    @property
    def total(self) -> int:
        return self.weights + self.cache + self.overhead

    def as_dict(self) -> dict[str, int]:
        return {**asdict(self), "total": self.total}


def shape_from_config(config: dict[str, Any]) -> Shape | None:
    """Read the cache shape from a Hugging Face config.json."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    try:
        layers = int(text["num_hidden_layers"])
        heads = int(text["num_attention_heads"])
        kv_heads = int(text.get("num_key_value_heads") or heads)
        head_dim = int(text.get("head_dim") or int(text["hidden_size"]) // heads)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return Shape(layers, kv_heads, head_dim)


def estimate(weights: int, shape: Shape | None, context: int) -> MemoryEstimate:
    if shape is not None:
        cache = shape.cache_bytes(context)
    else:
        # Unknown architecture: assume the cache costs 12% of the weights per 4096 tokens.
        cache = int(weights * 0.12 * context / 4096)
    return MemoryEstimate(weights=weights, cache=cache, overhead=_OVERHEAD, context=context)


def fit(
    *,
    weights: int,
    shape: Shape | None,
    model_context: int | None,
    wanted_context: int,
    can_split: bool,
    gpus: list[dict[str, Any]],
    ram_total: int,
) -> dict[str, Any]:
    """Recommend where to run a model and with how much context.

    `can_split` is True for GGUF, where llama.cpp can keep some layers in RAM.
    """
    limit = model_context or wanted_context
    wanted = min(wanted_context, limit)
    gpu = max((g for g in gpus if g.get("usable")), key=lambda g: g["vram_total"], default=None)

    if gpu is not None:
        budget = gpu["vram_total"] - _DESKTOP_RESERVE
        wanted_need = estimate(weights, shape, wanted)
        if wanted_need.total <= budget:
            largest = wanted
            for step in _CONTEXT_STEPS:
                if step <= limit and estimate(weights, shape, step).total <= budget:
                    largest = max(largest, step)
            spare = budget - wanted_need.total
            return {
                "verdict": "gpu",
                "headline": f"Fits on the {gpu['name']}",
                "detail": f"About {_gb(spare)} of VRAM to spare at {wanted:,} tokens of context.",
                "context": wanted,
                "largest_context": largest,
                "gpu_layers": None,
                "estimate": wanted_need.as_dict(),
            }
        if can_split and shape is not None and weights + wanted_need.cache <= budget + ram_total * 0.7:
            per_layer = (weights + wanted_need.cache) / shape.layers
            layers = max(0, int((budget - _OVERHEAD) / per_layer))
            if layers > 0:
                return {
                    "verdict": "split",
                    "headline": "Needs the GPU and system memory together",
                    "detail": f"About {layers} of {shape.layers} layers fit in VRAM. "
                    "Expect it to be much slower.",
                    "context": wanted,
                    "largest_context": wanted,
                    "gpu_layers": layers,
                    "estimate": wanted_need.as_dict(),
                }

    need = estimate(weights, shape, wanted)
    if need.weights + need.cache <= ram_total * 0.75:
        return {
            "verdict": "cpu",
            "headline": "Runs on the processor",
            "detail": "It fits in system memory but not in VRAM, so it will be slow."
            if gpu
            else "No supported GPU was found, so it will be slow.",
            "context": wanted,
            "largest_context": wanted,
            "gpu_layers": 0,
            "estimate": need.as_dict(),
        }
    return {
        "verdict": "too_big",
        "headline": "Too large for this computer",
        "detail": f"It needs about {_gb(need.total)}. Try a smaller model or a lower-bit GGUF.",
        "context": wanted,
        "largest_context": wanted,
        "gpu_layers": 0,
        "estimate": need.as_dict(),
    }


def _gb(value: float) -> str:
    return f"{max(value, 0) / GIB:.1f} GB"
