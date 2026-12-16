# Changes

## 0.2.1

- Original Hugging Face weights run on NVIDIA cards. In 0.2.0 every one of them failed to load there, with a message about
  `kernels-community/rotary`. To repeat a failed benchmark, open it and choose “Retry what failed”.
- If a chosen model needs PyTorch or llama.cpp and it isn't installed, the Benchmark Lab, the comparison and the playground say so and can
  install it on the spot. Before, the benchmark started and failed.
- A benchmark in which no model could run says so in its heading.

## 0.2.0

The first public version.

- Model library for GGUF and safetensors files, Hugging Face downloads, Ollama, LM Studio, llama.cpp servers and OpenAI-compatible servers
- Benchmarks: CAS Core Check, ARC-Challenge, GSM8K and MMLU, complete or as a sample
- Live view with pause, continue and recovery after a crash
- Results question by question, with likely ranges and a test for differences between two models
- Leaderboard with filters and separate rankings for areas, speed and memory
- Blind comparison of two to four models
- Benchmark Creator with an editor and import of JSON and CSV
- Reports as PDF, web page and scorecard, data as JSON and CSV
- Playground with raw completion and chat
- Hardware monitor for NVIDIA cards, processor and memory
- Windows installer and portable edition
