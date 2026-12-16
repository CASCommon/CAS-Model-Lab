The first public version of CAS Model Lab: test, benchmark and compare language models on your own computer.

**Which file?**

- `CAS-Model-Lab-0.2.1-setup.exe` installs for your user account, without administrator rights.
- `CAS-Model-Lab-0.2.1-portable.zip` runs from any folder and keeps everything beside the program.

You need Windows 10 or 11, 64-bit. NVIDIA cards need driver 580 or newer. Other cards and computers without one work, too.

**Fixed since 0.2.0**

- Original Hugging Face weights load on NVIDIA cards. In 0.2.0, every one of them failed there.
- If a model needs PyTorch or llama.cpp, the app now says so before a benchmark starts and can install it on the spot.

**What it does**

- Runs the same questions on up to 20 models, one after the other: MMLU, GSM8K, ARC-Challenge, a quick check of 60 questions, or your own.
- Shows every answer, the likely range of each score, and whether a gap between two models could just be chance.
- Ranks what you have tested, with filters for size, memory, precision and license.
- Lets you compare up to four models blind, and write or import your own benchmarks.
- Saves reports as PDF, web page or picture, and all data as JSON or CSV.

There is no account, no telemetry and no cloud service. Everything stays on your computer.

**Good to know**

- The files aren't signed yet, so Windows shows a warning. Choose “More info” and then “Run anyway”. `SHA256SUMS.txt` has the checksums.
- No benchmark runs code that a model wrote, and no AI model judges another one.
- This is an early version. If something doesn't work, please open an issue with your hardware and the log files.
