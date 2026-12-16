"""Read safetensors headers without loading weights or needing PyTorch."""

from __future__ import annotations

import json
import struct
from collections import Counter
from dataclasses import dataclass, field
from math import prod
from pathlib import Path

# The reference implementation refuses headers above 100 MB.
_MAX_HEADER = 100_000_000

_WIDTHS = {
    "F64": 64, "F32": 32, "F16": 16, "BF16": 16, "F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8,
    "I64": 64, "I32": 32, "I16": 16, "I8": 8, "U64": 64, "U32": 32, "U16": 16, "U8": 8,
    "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "C64": 64,
}  # fmt: skip
_FLOATS = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"}


class SafetensorsError(ValueError):
    """The file is not a readable safetensors file."""


@dataclass
class SafetensorsSummary:
    size_bytes: int = 0
    float_params: int = 0
    packed: bool = False  # some weights are stored in integer form, so elements are not parameters
    dtypes: Counter = field(default_factory=Counter)

    def add(self, other: SafetensorsSummary) -> None:
        self.size_bytes += other.size_bytes
        self.float_params += other.float_params
        self.packed = self.packed or other.packed
        self.dtypes.update(other.dtypes)

    @property
    def main_dtype(self) -> str | None:
        return self.dtypes.most_common(1)[0][0] if self.dtypes else None


def read_summary(path: Path) -> SafetensorsSummary:
    size = path.stat().st_size
    with open(path, "rb") as file:
        prefix = file.read(8)
        if len(prefix) < 8:
            raise SafetensorsError(f"{path.name} is too short to be a safetensors file.")
        length = struct.unpack("<Q", prefix)[0]
        if length > _MAX_HEADER or 8 + length > size:
            raise SafetensorsError(f"{path.name} is damaged or is not a safetensors file.")
        try:
            header = json.loads(file.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SafetensorsError(f"{path.name} has an unreadable header.") from exc
    if not isinstance(header, dict):
        raise SafetensorsError(f"{path.name} has an unreadable header.")

    summary = SafetensorsSummary(size_bytes=size)
    end = 0
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype = tensor["dtype"]
            elements = prod(int(n) for n in tensor["shape"])
            start, stop = (int(n) for n in tensor["data_offsets"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SafetensorsError(f"{path.name} has an unreadable entry for {name}.") from exc
        width = _WIDTHS.get(dtype)
        if start < 0 or stop < start or (width and (stop - start) * 8 != elements * width):
            raise SafetensorsError(f"{path.name} has an inconsistent size for {name}.")
        end = max(end, stop)
        summary.dtypes[dtype] += elements
        if dtype in _FLOATS:
            summary.float_params += elements
        elif dtype in ("U8", "I8", "I32", "F4") and elements > 4096:
            summary.packed = True
    if 8 + length + end != size:
        raise SafetensorsError(
            f"{path.name} should be {8 + length + end:,} bytes but is {size:,}. "
            "The download is probably incomplete."
        )
    return summary
