# Architecture

Three parts run on the user's computer.

```
Desktop window (Tauri 2, Rust)
  shows the interface, starts and stops the backend
      |
      |  stdin: one random key, then silence. When this pipe closes, the backend shuts down.
      v
Evaluation backend (Python, FastAPI on 127.0.0.1)
  library, downloads, benchmark queue, comparisons, SQLite, hardware sensors
      |
      +-- llama-server          one process per loaded GGUF
      +-- Transformers worker   one process per loaded safetensors model
      +-- HTTP                  Ollama, LM Studio, other servers
      +-- Edge or Chrome        without a window, for PDF reports and scorecards
```

The interface (React) talks to the backend over HTTP and one WebSocket. It also works in a normal browser.

## Why engines run in their own processes

Unloading a model has to return every byte of VRAM, and a crash in CUDA must not take the results with it. Ending a process
guarantees both. The operating system ties each engine to the backend (a job object on Windows, a parent-death signal on Linux), so a
crash never leaves an engine behind that holds gigabytes of VRAM.

One model is loaded at a time. The playground, comparisons and benchmarks share the engine through `inference/manager.py`.
Comparisons and benchmarks reserve it, and one waits for the other.

## Backend modules

| Module | Job |
| --- | --- |
| `services.py` | Builds all parts and connects them |
| `api.py` | HTTP API, access checks, event feed |
| `db.py`, `migrations/` | SQLite, versioned schema, backup before every migration |
| `hardware.py` | Detection, live samples, peaks, advice |
| `install.py`, `runtimes.py`, `pytorch.py` | Download, check and unpack llama.cpp and PyTorch |
| `models/` | Read model files, find them, estimate memory, download from Hugging Face |
| `inference/base.py` | The `Engine` interface |
| `inference/llama_cpp.py`, `transformers_engine.py`, `remote.py` | The engines |
| `inference/manager.py` | Which model is loaded, and who may use it |
| `bench/pack.py`, `bench/store.py`, `packs/` | Benchmarks and where they come from |
| `bench/grade.py`, `bench/stats.py` | Grading and statistics |
| `bench/engine.py` | The run queue, saving and recovery |
| `bench/report.py`, `bench/leaderboard.py` | Scores, verdicts, exports and rankings |
| `bench/pages.py`, `render.py` | Reports as web pages, and those as PDF or picture |
| `bench/drafts.py` | The Benchmark Creator |
| `compare.py` | Side-by-side comparisons and votes |

## Adding an engine

Write a class with the five methods of `Engine` in `inference/base.py` and return it from `InferenceManager._engine_for`. The
benchmark, the playground and the stored results need no change.

## How a run survives a crash

Every answer is committed to SQLite, with full sync, before the next question starts. A run has no other progress marker. To
continue, the engine asks the first question that has no saved answer. Pausing, closing the app, a crash and a power cut all take this
same path, so it is exercised constantly.

When the app starts, runs that are still marked as active belong to a session that ended early. They become “Interrupted” and wait for
the user. Nothing starts loading models by itself.

## How long runs stay fast

A run over all of MMLU has 14,042 answers per model. The interface gets one character per question and model, and the text of a question
only when it is opened. While a run is going on, the backend sends each new grade as an event, and nothing is computed again. Scores come
from an index that holds the numbers without the texts.

## The Windows program

The installer contains the desktop program and a Python of its own in `python/`, with the backend and its packages in
`Lib/site-packages`. The program starts it isolated, so another Python on the same computer can't interfere.

PyTorch isn't part of it. The app installs it on request into `runtimes/` in the data folder, and only the Transformers worker sees it.

## Where files go

| Edition | Data folder |
| --- | --- |
| Installed | `%LOCALAPPDATA%\com.commonadaptivesystems.modellab\data` |
| Portable | `data` beside the program. Without that folder, the same as installed |
| From source | `data` in the repository with the desktop program, or the system's usual place with `modellab serve` |

`MODELLAB_DATA_DIR` overrides all of them.

```
data/
  modellab.db      library, settings, runs, every answer, comparisons, drafts
  models/          downloads (can be moved to another drive in Settings)
  runtimes/        llama.cpp and PyTorch
  backups/         copies of the database from before schema changes
  logs/
  window/          the window's browser cache, in the portable edition only
```

Imported files stay where they are and are never copied or changed.
