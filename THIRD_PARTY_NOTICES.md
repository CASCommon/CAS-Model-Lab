# Software and benchmarks by others

CAS Model Lab builds on the work below. Thank you to everyone behind it. [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) has the full
list with all license texts and comes with every edition.

## Benchmarks

They are in `backend/src/modellab/packs`, converted to Model Lab's file format. `scripts/make-public-packs.py` shows every step.

| Benchmark | By | License |
| --- | --- | --- |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | Peter Clark and others, Allen Institute for AI | CC BY-SA 4.0 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Karl Cobbe and others, OpenAI | MIT |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | Dan Hendrycks and others | MIT |

The converted ARC-Challenge stays under CC BY-SA 4.0. If you share a changed version, it needs the same license and the same credit.

The CAS Core Check was written for this project and is under the same license as the code.

## Part of the Windows editions

| Part | License |
| --- | --- |
| Tauri, the WebView2 loader by Microsoft and the Rust libraries they need | MIT, Apache 2.0, BSD and others |
| React, TanStack Query | MIT |
| Schibsted Grotesk and IBM Plex Mono, the fonts | SIL Open Font License 1.1 |
| Python, from python-build-standalone, with OpenSSL, SQLite and other libraries | PSF License and others |
| FastAPI, Pydantic, keyring, AnyIO | MIT |
| Uvicorn, Starlette, websockets, HTTPX, psutil, nvidia-ml-py | BSD |
| certifi | MPL 2.0 |

## Downloaded when you ask for it

| Part | License |
| --- | --- |
| llama.cpp by the ggml authors, from its [official release](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) | MIT |
| CUDA libraries in the llama.cpp package for NVIDIA cards, and those that come with PyTorch | NVIDIA's own license terms |
| PyTorch | BSD and others, see its license file |
| Transformers, Accelerate, Tokenizers, Safetensors by Hugging Face | Apache 2.0 |

`backend/src/modellab/pytorch.json` lists every package that is installed with PyTorch.

## Models

No model is included. Each model has its own license, which Model Lab shows before a download and in the library.
