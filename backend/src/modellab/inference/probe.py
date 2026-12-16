"""Check PyTorch in a separate process, so the app itself never loads it."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .. import procs
from .base import VC_RUNTIME_HINT, EngineError, out_of_memory
from .transformers_engine import site_arguments


def probe_torch(site: Path | None, timeout: float = 300) -> dict[str, Any]:
    """Report versions, and whether the GPU works, proven by a small computation on it."""
    process = procs.spawn(
        procs.python("modellab.inference.probe", *site_arguments(site)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        procs.stop(process)
        raise EngineError("PyTorch did not start within five minutes.") from exc
    try:
        return json.loads(out.decode("utf-8", "replace").strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        last = err.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no details given"]
        hint = f" {VC_RUNTIME_HINT}" if "DLL" in last[0] or "WinError" in last[0] else ""
        if out_of_memory(last[0]):
            hint = " There wasn't enough memory. Close other programs and try again."
        raise EngineError(f"PyTorch could not start: {last[0][:300]}{hint}") from exc


def _probe() -> dict[str, Any]:
    import torch
    import transformers

    from .transformers_worker import WorkerError, check_cuda

    facts = {"torch": torch.__version__, "transformers": transformers.__version__}
    try:
        check_cuda(torch, "cuda:0")
        values = torch.rand(512, 512, device="cuda:0", dtype=torch.bfloat16)
        works = float((values @ values).float().sum()) > 0
    except WorkerError as exc:
        return {**facts, "gpu": False, "summary": str(exc)}
    except RuntimeError as exc:
        return {**facts, "gpu": False, "summary": f"the GPU test failed: {str(exc).splitlines()[0]}"}
    name = torch.cuda.get_device_name(0)
    summary = f"CUDA {torch.version.cuda} works on the {name}" if works else "the GPU computes wrong results"
    return {**facts, "gpu": works, "summary": summary}


if __name__ == "__main__":
    from .transformers_worker import use_site

    use_site()
    print(json.dumps(_probe()))
