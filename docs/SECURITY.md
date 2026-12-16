# Security and privacy

## What leaves the computer

Nothing, unless you ask for it:

- looking up or downloading a model on huggingface.co
- installing llama.cpp from its GitHub release, or PyTorch and its packages from pytorch.org and PyPI
- using a server you added yourself
- opening a web page through a link in the app

A server outside your own network is only used after you allow it, because prompts and answers then go there. Private address ranges
and Tailscale addresses count as your own network. There is no telemetry and no update check. FastAPI, the web framework of the
backend, can report to OpenTelemetry. That is switched off in the code.

Windows draws the app's window with WebView2, a part of Windows that can send diagnostic data to Microsoft. You decide about that in
Windows, under Privacy & security > Diagnostics & feedback, and
[Microsoft describes](https://learn.microsoft.com/microsoft-edge/webview2/concepts/data-privacy) what it covers. Model Lab turns off
WebView2's SmartScreen check, because that one sends addresses to Microsoft.

## The local API

- It listens on 127.0.0.1 and a random port.
- Every call needs a random key that is created at each start. The desktop app passes it through a pipe, not through the command line,
  where other programs could read it.
- The Host and Origin headers are checked, so a website can't reach it, not even by pointing its own name at 127.0.0.1.
- Files are only written to a place that you picked in a dialog, with the extension that fits the content.

## Model files

- Headers are read with limits on every count and length. Damaged files give an error message.
- Pickle checkpoints are refused. Code from model repositories is never run and never downloaded.
- Downloads are checked against the hashes that Hugging Face publishes. File names that could leave the target folder are ignored.
- Files are deleted only if Model Lab downloaded them and you ask for it.

## Programs it installs

llama.cpp comes from its official release, and PyTorch with its packages from PyTorch's and Python's own package indexes. Every file is
checked against a SHA-256 hash that is part of this repository. llama.cpp runs with its web interface, tools and network access switched
off, and with its own random key.

## Prompts, benchmarks and answers

All of them are shown as text and never interpreted. Imported benchmarks are data, and nothing in them is executed. No version runs code
that a model wrote.

Reports are web pages that forbid scripts and network access in their own header. To make a PDF or a picture, Model Lab starts Edge or
Chrome without a window, with an empty profile and without access to the internet. In CSV exports, cells that a spreadsheet would run as a
formula are neutralized.

## API keys

Keys go to the credential store of the operating system, which is Credential Manager on Windows. Without one, they are kept in memory
until the app closes. They are never written to the database, the log or an export.

## Exports

Exports and reports leave out folder paths, because those can contain user and server names. They include the hardware, the engine
version and all prompts and answers.

## Reporting a problem

Write to contact@commonadaptivesystems.com. Please don't open a public issue for a security problem.
