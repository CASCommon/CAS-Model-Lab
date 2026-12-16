# CAS Model Lab

Find out which language model is better for you, on your own computer. CAS Model Lab asks every model the same questions, checks
the answers by fixed rules, and tells you whether a difference means anything or could just be chance.

It is free and open source. There is no account, no subscription, no telemetry and no cloud service behind it.

![The result page: two models, 60 questions, one bar for each answer](docs/images/result.png)

## What you can do with it

- **Test any local model.** GGUF files, Hugging Face weights, Ollama, LM Studio, llama.cpp servers and everything else that speaks
  the OpenAI API. Models are read where they are and never copied.
- **Run known benchmarks.** MMLU, GSM8K and ARC-Challenge are included, along with a quick check of 60 questions. Use all of their
  questions or a sample.
- **See every answer.** Each bar in a result is one question. Click it to read what each model wrote.
- **Trust the numbers.** Every score comes with its likely range, and two models are only called different when the answers
  support it.
- **Compare blind.** Send one prompt to up to four models and vote before you know who wrote what.
- **Rank what you have tested.** The leaderboard only compares full answers to the same questions, with filters for size, memory,
  precision, license and more.
- **Write your own benchmark** in the editor, or import a table. A published version never changes.
- **Share results** as a PDF, a web page, a picture or raw data.

Long runs can be paused. After a crash or a power cut they continue with the next question.

![The leaderboard with four models](docs/images/leaderboard.png)

## Install

Download the latest version from the [Releases](../../releases) page. You need Windows 10 or 11, 64-bit.

| File | For |
| --- | --- |
| `CAS-Model-Lab-…-setup.exe` | Most people. Installs for your user account, without administrator rights |
| `CAS-Model-Lab-…-portable.zip` | A folder you can put anywhere, for example on an external drive |

The programs aren't signed yet, so Windows shows a warning. Choose “More info” and then “Run anyway”. `SHA256SUMS.txt` lets you
check that a file is the one we published.

The app then leads you through the rest: it installs llama.cpp for your hardware, adds two models and runs the first comparison.
PyTorch is only needed for original Hugging Face weights, and the app installs it when you ask for it.

An NVIDIA card needs driver 580 or newer. AMD and Intel cards work through Vulkan, and without a graphics card everything runs on
the processor, just slower. [docs/INSTALL.md](docs/INSTALL.md) has the details, also for Linux and macOS.

## What a score can tell you

A score from 60 questions is accurate to about 13 percentage points, one from 1,000 questions to about 3. Model Lab says so beside
every result. All benchmarks here are public, so a model may have seen the questions in training, and none of them shows how well a
model holds a conversation or writes a story.

[docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) describes exactly how questions are asked and graded.

## Not in this version

- No benchmark runs code that a model wrote. That needs an isolated environment first.
- No AI model judges another one. Answers are checked by rules, or by you.
- The interface and the included benchmarks are in English.
- There is an installer for Windows only. On other systems it runs from source.

## Documentation

| For | Read |
| --- | --- |
| Using it | [Installing](docs/INSTALL.md), [Troubleshooting](docs/TROUBLESHOOTING.md), [Security and privacy](docs/SECURITY.md) |
| Understanding results | [How scores are made](docs/BENCHMARK_METHODOLOGY.md) |
| Your own benchmarks and tools | [File formats](docs/FILE_FORMATS.md) |
| Working on the code | [Contributing](CONTRIBUTING.md), [Development](docs/DEVELOPMENT.md), [Architecture](docs/ARCHITECTURE.md), [Decisions](docs/DECISIONS.md) |

## License

Apache License 2.0, see [LICENSE](LICENSE). The included benchmarks and the software by others keep their own licenses, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The license does not cover the name and logo of Common Adaptive Systems, see
[NOTICE](NOTICE). Models have licenses of their own, which Model Lab shows before a download.
