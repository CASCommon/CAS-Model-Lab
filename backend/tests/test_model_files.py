"""Reading model files, including damaged and hostile ones."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from conftest import LLAMA_FACTS, gguf_text, write_gguf, write_safetensors

from modellab.models import gguf, safetensors_meta
from modellab.models.classify import classify
from modellab.models.inspect import InspectError, inspect, scan


def hf_folder(path: Path, **config) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    facts = {
        "architectures": ["LlamaForCausalLM"],
        "max_position_embeddings": 4096,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "hidden_size": 64,
        "vocab_size": 100,
    }
    (path / "config.json").write_text(json.dumps({**facts, **config}))
    (path / "tokenizer.json").write_text("{}")
    write_safetensors(path / "model.safetensors", {"w": ("BF16", [10, 10], 200)})
    return path


# -- GGUF ---------------------------------------------------------------------------------------------


def test_gguf_facts(gguf_file: Path):
    facts = inspect(gguf_file)
    assert facts.name == "Tiny-Test-Base"
    assert facts.architecture == "llama"
    assert facts.quantization == "Q4_K_M"
    assert facts.param_count == 32
    assert facts.context_length == 8192
    assert facts.license == "apache-2.0"
    assert facts.tokenizer == "gpt2, 3 tokens"
    assert facts.shape == {"layers": 2, "kv_heads": 2, "head_dim": 16}
    assert facts.variant == "base"


def test_truncated_gguf_is_reported(gguf_file: Path):
    whole = gguf_file.read_bytes()
    gguf_file.write_bytes(whole[:-64])
    with pytest.raises(InspectError, match="incomplete"):
        inspect(gguf_file)
    gguf_file.write_bytes(whole[:100])
    with pytest.raises(InspectError, match="incomplete"):
        inspect(gguf_file)


@pytest.mark.parametrize(
    "header",
    [
        struct.pack("<IQQ", 3, 2**60, 0),  # absurd tensor count
        struct.pack("<IQQ", 3, 0, 2**60),  # absurd metadata count
        struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 2**62),  # key longer than the file
        struct.pack("<IQQ", 3, 0, 1)
        + gguf_text("k")
        + struct.pack("<IIQ", 9, 8, 2**61),  # giant string array
        struct.pack("<IQQ", 3, 0, 1)
        + gguf_text("k")
        + struct.pack("<IIQ", 9, 4, 2**61),  # giant number array
        struct.pack("<IQQ", 3, 0, 1) + gguf_text("k") + struct.pack("<I", 99),  # unknown type
        struct.pack("<IQQ", 9, 0, 0),  # unknown version
    ],
)
def test_hostile_gguf_headers_fail_cleanly(tmp_path: Path, header: bytes):
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"GGUF" + header + b"\0" * 64)
    with pytest.raises(gguf.GGUFError):
        gguf.read_header(path)


def test_long_arrays_are_skipped_but_counted(tmp_path: Path):
    path = tmp_path / "m.gguf"
    write_gguf(path, {**LLAMA_FACTS, "tokenizer.ggml.tokens": ["x"] * 5000})
    header = gguf.read_header(path)
    assert header.array_lengths["tokenizer.ggml.tokens"] == 5000
    assert "tokenizer.ggml.tokens" not in header.metadata


def test_split_gguf(tmp_path: Path):
    for n in (1, 2):
        write_gguf(tmp_path / f"big-Q8_0-{n:05d}-of-00002.gguf", {**LLAMA_FACTS, "split.count": 2})
    found = scan(tmp_path)
    assert [f.name for f in found] == ["big"]
    facts = inspect(Path(found[0].path))
    assert facts.param_count == 64
    assert len(facts.files) == 2
    (tmp_path / "big-Q8_0-00002-of-00002.gguf").unlink()
    with pytest.raises(InspectError, match="1 of 2 parts are missing"):
        inspect(Path(found[0].path))


# -- safetensors --------------------------------------------------------------------------------------


def test_folder_facts(tmp_path: Path):
    folder = hf_folder(tmp_path / "My-Model")
    (folder / "README.md").write_text("---\nlicense: mit\nlanguage:\n- en\n---\n# Hi")
    facts = inspect(folder)
    assert (facts.param_count, facts.quantization, facts.license) == (100, "BF16", "mit")
    assert facts.architecture == "LlamaForCausalLM"
    assert facts.context_length == 4096
    assert facts.issues == []


def test_truncated_safetensors_is_reported(tmp_path: Path):
    folder = hf_folder(tmp_path / "m")
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-10])
    with pytest.raises(InspectError, match="incomplete"):
        inspect(folder)


def test_safetensors_header_length_is_checked(tmp_path: Path):
    path = tmp_path / "x.safetensors"
    path.write_bytes(struct.pack("<Q", 2**63) + b"{}")
    with pytest.raises(safetensors_meta.SafetensorsError):
        safetensors_meta.read_summary(path)


def test_missing_shard(tmp_path: Path):
    folder = hf_folder(tmp_path / "m")
    index = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    (folder / "model.safetensors").rename(folder / "model-00001-of-00002.safetensors")
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(InspectError, match="1 of 2 weight files are missing"):
        inspect(folder)


def test_index_cannot_point_outside_the_folder(tmp_path: Path):
    folder = hf_folder(tmp_path / "m")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../../secret.safetensors"}})
    )
    with pytest.raises(InspectError, match="outside"):
        inspect(folder)


def test_repository_code_is_flagged_and_never_imported(tmp_path: Path):
    folder = hf_folder(tmp_path / "m", auto_map={"AutoModelForCausalLM": "evil.Evil"})
    (folder / "evil.py").write_text("raise SystemExit('this must never run')")
    facts = inspect(folder)
    assert any("never runs it" in issue["text"] for issue in facts.issues)


def test_packed_weights_have_no_invented_parameter_count(tmp_path: Path):
    folder = hf_folder(tmp_path / "m", quantization_config={"quant_method": "gptq", "bits": 4})
    write_safetensors(folder / "model.safetensors", {"w": ("I32", [100, 100], 40_000)})
    facts = inspect(folder)
    assert facts.param_count is None
    assert facts.quantization == "gptq 4-bit"


def test_pickles_are_refused(tmp_path: Path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"\x80\x04")
    with pytest.raises(InspectError, match="pickle"):
        scan(tmp_path)
    with pytest.raises(InspectError, match="pickle"):
        scan(tmp_path / "pytorch_model.bin")


def test_hugging_face_cache_names(tmp_path: Path):
    commit = "a" * 40
    folder = hf_folder(tmp_path / "models--Qwen--Qwen3-4B-Base" / "snapshots" / commit)
    facts = inspect(folder)
    assert (facts.name, facts.repo_id, facts.revision) == ("Qwen3-4B-Base", "Qwen/Qwen3-4B-Base", commit)


# -- base or instruct ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "template", "expected"),
    [
        ("Qwen/Qwen3-4B-Base", True, "base"),  # ships a template although it is a base model
        ("HuggingFaceTB/SmolLM3-3B-Base", False, "base"),
        ("HuggingFaceTB/SmolLM3-3B", True, "instruct"),
        ("google/gemma-3-4b-it", True, "instruct"),
        ("meta-llama/Llama-3.2-1B", False, "base"),
        ("someone/Database-7B", True, "instruct"),  # “base” inside a word is not a marker
        ("someone/Model-Base-Chat", True, "instruct"),
    ],
)
def test_variant(name: str, template: bool, expected: str):
    result = classify([name], template)
    assert result.variant == expected
    assert result.reason
