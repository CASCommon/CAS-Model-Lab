# Development

## Tools

- [uv](https://docs.astral.sh/uv/) for Python 3.13 and all packages
- Node.js 24, or 22.12 and later
- Rust 1.94 or newer. On Windows the MSVC toolchain with the Visual Studio C++ build tools

Node.js is enough for the interface, and uv for the backend. Rust is only needed for the desktop program.

## Backend

```
cd backend
uv sync                        # add --extra transformers for PyTorch
uv run pytest
uv run ruff check . ../scripts
uv run ruff format --check . ../scripts
```

The tests build tiny model files and a local stand-in for Hugging Face, so they need no downloads and no GPU. To test with real models as
well, point these at small ones:

```
MODELLAB_TEST_GGUF=path\to\smollm2-360m-instruct-q8_0.gguf
MODELLAB_TEST_HF=path\to\SmolLM2-135M
MODELLAB_LLAMA_SERVER=path\to\llama-server.exe
MODELLAB_TEST_OLLAMA=http://127.0.0.1:11434
MODELLAB_TEST_DEVICE=cuda:0
```

The last line runs them on the graphics card instead of the processor. PyTorch, Transformers and llama.cpp take other paths there, and the
checks on GitHub have no card.

Useful commands, all with `uv run modellab`:

```
doctor                         hardware, the cards llama.cpp can use, and PyTorch with a small GPU computation
install llama.cpp              the pinned llama.cpp for this computer
import D:\Models               add everything in a folder
models                         list the library
bench MODEL MODEL --pack mmlu --per-category 5
serve --interface ../app/dist --open
```

They use the same data folder as the installed app. `--data-dir` in front of the command chooses another one.

## Interface and desktop program

```
cd app
npm ci
npm test
npm run build                  # the interface only
npm run tauri dev              # the desktop program with live reload
```

`npm run tauri dev` starts the backend from `backend/.venv`, so run `uv sync` first. Its data goes into `data` in the repository.

## Making a release

1. Change the version in `app/package.json`, `app/src-tauri/tauri.conf.json`, `app/src-tauri/Cargo.toml`, `backend/pyproject.toml` and
   `backend/src/modellab/__init__.py`, and describe the changes in `CHANGELOG.md`.
2. Run the tests with real models on an NVIDIA card, with `MODELLAB_TEST_DEVICE=cuda:0`.
3. Build everything with one command:

```
cd backend
uv run python ../scripts/build-release.py
```

It checks that the versions agree, puts Python and the backend together, collects the license texts, builds the installer and the portable
edition, and writes their checksums to `release/<version>`. It works on Windows, and on Linux with the Rust target `x86_64-pc-windows-gnu`, mingw-w64 and makensis.

4. On GitHub, open Releases, choose “Draft a new release”, enter a tag such as `v0.2.1`, and attach the files.

The workflow “Windows files” builds the same on a clean Windows machine, if you start it under Actions. It publishes nothing: the files are
attached to its run.

## Other scripts

| Script | When |
| --- | --- |
| `scripts/make-public-packs.py` | To rebuild the included public benchmarks from their sources |
| `scripts/pin-pytorch.py` | To move to another PyTorch version. Writes `backend/src/modellab/pytorch.json` |
| `scripts/collect-licenses.py` | Part of the release build. Writes `THIRD_PARTY_LICENSES.txt` |

A newer llama.cpp is a change in `backend/src/modellab/runtimes.json`. Repeat a benchmark with the old and the new build before you publish it.

## Conventions

- Error messages are sentences for users. They say what happened and what to do, and are raised where the cause is known.
- A feature that isn't finished is not shown as if it were.
- Scores only come from saved answers. `bench/report.py` computes them each time and stores nothing.
- A benchmark that was released never changes. A new question or prompt means a new version.
- A change that could give a saved answer another grade raises `GRADER_RULES` in `bench/grade.py` and is described in
  [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md).
- Database changes are new files in `backend/src/modellab/migrations`. Never edit one that was released.
- Everything from outside is untrusted: model files, benchmarks, prompts and answers.
- Technical decisions go into [DECISIONS.md](DECISIONS.md).
