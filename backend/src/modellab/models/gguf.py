"""Read GGUF headers.

Only the header is read: names, shapes and metadata, never the weights. Files come from the internet, so
every count and length is checked against the file before it is trusted.

Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
Type tables follow llama.cpp b12977 (gguf-py/gguf/constants.py).
"""

from __future__ import annotations

import mmap
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# type id -> (name, elements per block, bytes per block)
TENSOR_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

# general.file_type -> the name people use for the file
FILE_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4",
    39: "NVFP4",
    40: "Q1_0",
    41: "Q2_0",
    42: "F8_E4M3",
}

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING = 8
_ARRAY = 9

# Arrays longer than this (vocabularies, merges) are skipped; only their length is kept.
_KEEP_ARRAY = 1024


_TOO_SHORT = "The file is shorter than its header says. The download is probably incomplete."


class GGUFError(ValueError):
    """The file is not a readable GGUF."""


@dataclass
class GGUFHeader:
    version: int
    metadata: dict[str, Any]
    array_lengths: dict[str, int]
    tensor_count: int
    param_count: int
    type_elements: Counter = field(default_factory=Counter)
    data_start: int = 0
    data_end: int = 0  # where the last tensor should end, or 0 if a tensor type is unknown

    @property
    def architecture(self) -> str | None:
        return self.metadata.get("general.architecture")

    def arch(self, key: str, default: Any = None) -> Any:
        """Read an architecture-specific key, for example `llama.context_length`."""
        return self.metadata.get(f"{self.architecture}.{key}", default)

    @property
    def quantization(self) -> str | None:
        file_type = self.metadata.get("general.file_type")
        if isinstance(file_type, int) and file_type in FILE_TYPES:
            return FILE_TYPES[file_type]
        if self.type_elements:
            return self.type_elements.most_common(1)[0][0]
        return None


class _Reader:
    def __init__(self, data: mmap.mmap):
        self.data = data
        self.size = len(data)
        self.pos = 0

    def take(self, fmt: str) -> Any:
        size = struct.calcsize("<" + fmt)
        if self.pos + size > self.size:
            raise GGUFError(_TOO_SHORT)
        value = struct.unpack_from("<" + fmt, self.data, self.pos)[0]
        self.pos += size
        return value

    def skip(self, count: int) -> None:
        if count < 0 or self.pos + count > self.size:
            raise GGUFError(_TOO_SHORT)
        self.pos += count

    def string(self) -> str:
        length = self.take("Q")
        start = self.pos
        self.skip(length)
        return self.data[start : self.pos].decode("utf-8", "replace")

    def value(self, kind: int, depth: int = 0) -> tuple[Any, int | None]:
        """Return (value, array length). Long arrays come back as (None, length)."""
        if kind in _SCALARS:
            return self.take(_SCALARS[kind]), None
        if kind == _STRING:
            return self.string(), None
        if kind != _ARRAY or depth > 2:
            raise GGUFError(f"Unknown metadata type {kind}.")
        item_kind = self.take("I")
        count = self.take("Q")
        if item_kind in _SCALARS:
            width = struct.calcsize("<" + _SCALARS[item_kind])
            if count > _KEEP_ARRAY:
                self.skip(count * width)
                return None, count
            start = self.pos
            self.skip(count * width)
            return list(struct.unpack_from(f"<{count}{_SCALARS[item_kind]}", self.data, start)), count
        # Each string needs at least its 8-byte length, so a count beyond that cannot be genuine.
        if count > (self.size - self.pos) // 8:
            raise GGUFError(_TOO_SHORT)
        if item_kind == _STRING and count > _KEEP_ARRAY:
            for _ in range(count):
                self.skip(self.take("Q"))
            return None, count
        return [self.value(item_kind, depth + 1)[0] for _ in range(count)], count


def read_header(path: Path) -> GGUFHeader:
    with open(path, "rb") as file:
        if file.read(4) != MAGIC:
            raise GGUFError("This file does not start with the GGUF signature.")
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _parse(_Reader(data))


def _parse(reader: _Reader) -> GGUFHeader:
    reader.pos = 4
    version = reader.take("I")
    if version not in (2, 3):
        if version & 0xFFFF == 0:
            raise GGUFError("This is a big-endian GGUF, which Model Lab does not read.")
        raise GGUFError(f"GGUF version {version} is not supported.")
    tensor_count = reader.take("Q")
    kv_count = reader.take("Q")
    # A tensor entry is at least 24 bytes and a metadata entry at least 13.
    if tensor_count * 24 + kv_count * 13 > reader.size:
        raise GGUFError(_TOO_SHORT)

    metadata: dict[str, Any] = {}
    lengths: dict[str, int] = {}
    for _ in range(kv_count):
        key = reader.string()
        value, length = reader.value(reader.take("I"))
        if length is not None:
            lengths[key] = length
        if value is not None:
            metadata[key] = value

    params = 0
    by_type: Counter = Counter()
    data_end = 0
    unknown_type = False
    for _ in range(tensor_count):
        reader.string()
        dims = reader.take("I")
        if dims > 8:
            raise GGUFError("A tensor has an impossible number of dimensions.")
        elements = 1
        for _ in range(dims):
            elements *= reader.take("Q")
        type_id = reader.take("I")
        offset = reader.take("Q")
        params += elements
        known = TENSOR_TYPES.get(type_id)
        if known is None:
            unknown_type = True
            by_type[f"type {type_id}"] += elements
            continue
        name, block, width = known
        by_type[name] += elements
        data_end = max(data_end, offset + -(-elements // block) * width)

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment > 1 << 20:
        raise GGUFError("The header has an invalid alignment.")
    start = -(-reader.pos // alignment) * alignment
    return GGUFHeader(
        version=version,
        metadata=metadata,
        array_lengths=lengths,
        tensor_count=tensor_count,
        param_count=params,
        type_elements=by_type,
        data_start=start,
        data_end=0 if unknown_type or not tensor_count else start + data_end,
    )
