# Installing

## What you need

- Windows 10 or 11, 64-bit. [Linux and macOS](#from-source-on-any-system) work from source.
- Memory for the models. A 4-bit file of a model with 4 billion parameters takes about 3 GB, one with 8 billion about 6 GB. The
  library shows for every model whether it fits.
- A graphics card helps a lot but isn't required.

| Hardware | What runs |
| --- | --- |
| NVIDIA, RTX 20 series or newer, driver 580 or newer | Everything, on the card |
| Older NVIDIA cards | GGUF files on the card. Original Hugging Face weights on the processor |
| AMD, Intel | GGUF files on the card, through Vulkan. Original Hugging Face weights on the processor |
| No graphics card | Everything, on the processor |

## Installer

Run `CAS-Model-Lab-…-setup.exe`. It installs into `%LOCALAPPDATA%\CAS Model Lab` for your own account and doesn't ask for
administrator rights. Python is included and doesn't touch one that you already have.

The file isn't signed yet. Windows shows “Windows protected your PC”: choose “More info”, then “Run anyway”. To make sure that it
is our file, compare its hash with `SHA256SUMS.txt`:

```
Get-FileHash .\CAS-Model-Lab-0.2.1-setup.exe
```

## Portable edition

Unpack the ZIP anywhere and start `CAS Model Lab.exe`. Everything it saves goes into the `data` folder beside it. If you delete
that folder, the program uses your Windows profile like the installed one.

It needs the WebView2 Runtime, which is part of Windows 11 and of most Windows 10 computers. If it is missing, get it
[from Microsoft](https://developer.microsoft.com/microsoft-edge/webview2/).

## The first start

The overview leads you through three steps.

1. **Install llama.cpp.** Model Lab offers the official build for your hardware and checks its hash. The one for NVIDIA cards is
   660 MB, the others are below 50 MB.
2. **Add two models.** Paste a Hugging Face address, choose files or folders, or take over models from Ollama, LM Studio or the
   Hugging Face cache.
3. **Run the CAS Core Check on both.** It has 60 short questions.

### PyTorch, only if you need it

GGUF files, Ollama, LM Studio and servers work without it. To run original Hugging Face weights (safetensors), open Settings and
choose Install under PyTorch. That downloads about 2 GB, needs about 6 GB of free space while it installs, and can be removed on
the same page.

### Microsoft's C++ runtime

llama.cpp and PyTorch need it in a recent version. Most computers have it. If yours doesn't, Model Lab says so and opens
Microsoft's download.

## Updating

Run the new installer. It offers to uninstall the old version first, which is the right choice. Models, results and settings stay, as
long as the box “Also delete my results, settings and downloaded models” is empty.

For the portable edition, unpack the new one and move your `data` folder into it.

Before a new version changes the database, it saves a copy in the `backups` folder.

## Removing it

Use “Installed apps” in Windows. The uninstaller asks whether your results, settings and downloaded models should go, too. If you keep
them, they stay in `%LOCALAPPDATA%\com.commonadaptivesystems.modellab`. Files that you imported from other places are never deleted, and
neither are downloads in a models folder that you chose yourself.

A Hugging Face token and the keys of servers are in Windows' own Credential Manager, under “CAS Model Lab”. Delete them in the app before you
remove it, or there afterwards.

To remove the portable edition, delete its folder.

## From source, on any system

This also works on Linux and macOS, with the interface in your browser. You need [uv](https://docs.astral.sh/uv/) and Node.js 22.12
or newer.

```
cd app
npm ci
npm run build
cd ../backend
uv sync                                     # add --extra transformers for PyTorch
uv run modellab install llama.cpp           # the official build for this computer
uv run modellab serve --interface ../app/dist --open
```

Development happens on Windows and Linux. macOS is untested, so reports are welcome. On Macs with an Intel processor, install
llama.cpp yourself and choose `llama-server` in Settings.
