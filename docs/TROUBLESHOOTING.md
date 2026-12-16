# Troubleshooting

Settings can open the folder with the logs. `modellab.log.txt` is the app's own log, and every loaded model has one. They contain file
paths but no prompts or answers.

## Installing and starting

**“Windows protected your PC”.** The programs aren't signed yet. Choose “More info” and then “Run anyway”. [INSTALL.md](INSTALL.md)
explains how to check that the file is ours.

**“Smart App Control blocked an app that may be unsafe”.** Some Windows 11 computers have Smart App Control on. It can block any program
without a signature and
[allows no exceptions](https://support.microsoft.com/windows/security/threat-malware-protection/smart-app-control-frequently-asked-questions)
for single programs. This version may only run on such a computer with Smart App Control turned off, which lowers the protection of the
whole system.

**“CAS Model Lab could not open its window”, or the window stays empty.** The WebView2 Runtime is missing or damaged. Windows 11 includes
it, and Windows 10 may need it [from Microsoft](https://developer.microsoft.com/microsoft-edge/webview2/).

**“CAS Model Lab is already running”.** Another copy uses the same data folder. Close it, or end `python.exe` in Task Manager if its window
is gone.

**“Can't use its data folder … file is not a database”.** The database is damaged. Close the app and rename `modellab.db` in the data
folder to start with an empty library. Your model files aren't affected. The `backups` folder holds older copies, if an update has made any.

**A download stopped.** Start it again. It continues with what is missing.

## Graphics card

**“llama.cpp can't use the graphics card”.** Update the graphics driver. NVIDIA cards need version 580 or newer. Then open Settings and look
under llama.cpp: if it offers a recommended version, the one in use was made for something else.

**Hugging Face weights run on the processor.** PyTorch needs an NVIDIA card of the RTX 20 series or newer, with driver 580 or newer. Other
cards run GGUF files through llama.cpp.

**llama.cpp or PyTorch doesn't start, or a DLL is missing.** Both need a recent version of Microsoft's Visual C++ Redistributable. The app
checks it and offers the download. It is also on
[Microsoft's page](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist), as X64.

**“There wasn't enough memory”.** This is about system memory, not VRAM. Windows counts a paging file as part of it, so a paging file that
is too small or turned off can cause this even with plenty of RAM.

**Not enough VRAM.** Close other programs that use the card, choose less context, or use a Q4_K_M GGUF of the same model. GGUF models that
don't fit are split between the card and system memory, which is much slower.

## Models

**“Version … of 'kernels-community/rotary' is not available”.** Version 0.2.0 couldn't load original Hugging Face weights on NVIDIA cards.
Update to 0.2.1 or newer, open the failed benchmark and choose “Retry what failed”.

**“… can't run yet”.** GGUF files need llama.cpp, and original Hugging Face weights need PyTorch. The Benchmark Lab, the comparison and the
playground offer to install what is missing, and so does Settings.

**A model on a network drive is missing.** Use the full path, such as `\\nas\models`. Drive letters of network drives don't exist for
programs that run as administrator.

**“This model needs Python code from its repository”.** Model Lab never runs such code. Look for a GGUF version.

**A download from Hugging Face is refused.** Gated models need two things: accept the terms on the model's page, and save a token under
Settings.

## Benchmarks and reports

**“The prompt is longer than the context length”.** Some MMLU questions need about 3,500 tokens. The Benchmark Lab sets the context to fit,
but a model with a shorter limit can't answer them.

**A model isn't on the leaderboard.** Only complete results are ranked. Open the run in Evaluation History and choose “Continue” or “Retry what
failed”.

**A PDF or scorecard can't be made.** It needs Microsoft Edge or Google Chrome. Without them, save the report as a web page, open it in any
browser and print it as a PDF.

## Starting over

Everything Model Lab saves is in its data folder, and Settings can open it. Close the app and rename the folder to start fresh. Downloaded
models are in `models` inside it, so move them back if you want to keep them.
