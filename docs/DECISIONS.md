# Technical decisions

Versions are pinned in `backend/uv.lock`, `app/package-lock.json`, `app/src-tauri/Cargo.lock`, `backend/src/modellab/runtimes.json` and
`backend/src/modellab/pytorch.json`. Facts about other software were checked in December 2026.

## 1. llama.cpp runs as `llama-server`, not as a Python binding

The official packages are built and tested by the llama.cpp project, so nobody needs a compiler. A separate process also returns all VRAM when
it ends. The binding `llama-cpp-python` would need its own CUDA build for each Python version.

## 2. One exact build of llama.cpp

Results are only comparable when everybody runs the same engine. llama.cpp publishes several builds a day, so the app installs one exact build
and checks each file against the SHA-256 that GitHub publishes. Another build can be chosen in Settings, and the results say which one ran.

## 3. CUDA 13 builds for both engines

The RTX 50 series has compute capability 12.0.

- PyTorch 2.15 is built for CUDA 13 only. Its CUDA 13.2 wheels have native code for Turing through Blackwell, including 12.0
  ([release matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)).
- llama.cpp compiles native 12.0 code only with CUDA 12.8 or newer
  ([build file](https://github.com/ggml-org/llama.cpp/blob/b12977/ggml/src/ggml-cuda/CMakeLists.txt)). Its Windows packages come for CUDA 12.4
  and 13.5, so these cards need the 13.5 package.

Both need NVIDIA driver 580 or newer. Cards older than Turing get the CUDA 12.4 package of llama.cpp and no PyTorch. Both engines also need
Microsoft's C++ runtime in version 14.40 or newer, because that version changed it in a way that makes newer programs crash with an older one.

When llama.cpp can't start CUDA, it uses the processor, while its log still claims that all layers were offloaded. Model Lab looks at where the
memory was really reserved, and the result page says where each model ran.

## 4. Transformers never runs code from a repository

`trust_remote_code` is off and there is no setting for it. Pickle checkpoints are refused because opening one can run code. Models that need
their own code can often be used as GGUF.

On a graphics card, Transformers 5.27 also replaces parts of nearly every model with compiled code from the Hugging Face Hub, unless it is told
not to. Model Lab switches these Hub kernels off. They are code from repositories, they would have to be downloaded while a model loads, and
results would depend on which of them exist for a computer. Version 0.2.0 didn't switch them off. Because its worker has no network access, no
original weights loaded on NVIDIA cards.

## 5. Own header readers for GGUF and safetensors

The app only needs names, shapes and metadata. Reading those takes about 300 lines, works without PyTorch or NumPy, and checks every length
against the file, because model files come from the internet.

## 6. Own downloader

`huggingface_hub` can't be cancelled cleanly or report progress per file. The app's downloader can, and it continues after a restart and checks
each file against its published hash. It also skips what isn't needed. Some repositories hold the same model several times.

## 7. The schema has no object mapper

The database has a dozen tables and short queries. Plain SQL in one small class is easier to check than a mapping layer.

## 8. Nothing is hidden in a server's defaults

Ollama models can bring their own repetition penalty and temperature, and LM Studio and llama.cpp have defaults too. A repetition penalty changes
even the most likely answer. Model Lab therefore always sends neutral values. This was checked against Ollama 0.40.22: a model with a penalty of
1.9 in its Modelfile gave exactly the same answers as plain llama.cpp. Servers that only know the OpenAI API can't be told, and the app says so
beside their results.

## 9. The installer brings Python, but not PyTorch

With PyTorch the installer would be about 2 GB, and most people don't need it: GGUF files, Ollama and LM Studio work without. So the installer
contains Python with the backend, and the app installs PyTorch when somebody asks for it. The list of files with their hashes is part of the app
(`pytorch.json`), so everybody gets the same versions. The worker process is the only one that can import it, which keeps it out of the way of
everything else.

Python comes from [python-build-standalone](https://github.com/astral-sh/python-build-standalone), the same builds that uv uses.

## 10. Every Python process starts isolated

With `-I`, Python ignores environment variables and packages of other installations. Without it, a `PYTHONPATH` from another program could break
the app or change its results.

## 11. The window turns off one browser check

Chromium's Local Network Access check blocks requests to 127.0.0.1 from pages without a network address, and the app's own page is one. WebView2
leaves the check off for now ([release notes](https://learn.microsoft.com/microsoft-edge/webview2/release-notes)), but the default can change, so
the app sets it explicitly. In return, the window refuses to open any page but the app's own.

## 12. No thread waits on the real standard input

On Windows, a thread that waits for input from a pipe also blocks everyone else who touches that pipe, and many DLLs look at the standard input
while they load. The backend and the Transformers worker both listen there for as long as they run, so PyTorch never finished loading. Both now
listen on a private copy and leave an empty standard input behind, with `take_stdin` in `procs.py`. Any new process that listens for orders has to
do the same.

## 13. Public benchmarks are part of the app

MMLU, GSM8K and ARC-Challenge allow redistribution, and together they are small. Including them means that everybody gets exactly the same
questions, offline, and that no download can change them later. `scripts/make-public-packs.py` shows how they were made. HumanEval and similar
benchmarks need to run code that a model wrote, which this version doesn't do.

## 14. Models write their answers

Multiple-choice benchmarks are often scored by comparing the probability of each option. That needs access to probabilities, which many servers
don't give, and it hides how a model really behaves. Here every model writes its answer in the same way, on every engine.

## 15. Samples are nested

The sample sizes take the first questions of each category, always the same ones. A random sample would be a little more representative, but two
people would never get the same one, and a short run could not be compared with a long one.

## 16. Blind means blind on the server

The names, speeds and memory of a blind comparison don't leave the backend until there is a vote. Hiding them in the interface only would leave
them in plain sight for anyone who looks at the network traffic, and a later change could show them by accident.

## 17. Edge makes the PDFs

A PDF library would be another dependency with its own layout rules. Nearly every Windows computer has Edge, and the same web page that people can save is
what it prints. The app talks to it through the DevTools protocol, because the command line options don't give exact picture sizes.

## 18. Schibsted Grotesk for all text

It is the text font of the CAS website and free under the Open Font License. The fonts are part of the app, and nothing is loaded from the internet.
