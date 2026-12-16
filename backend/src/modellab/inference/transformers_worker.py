"""Hugging Face Transformers in its own process.

A separate process means unloading returns every byte of VRAM, and a CUDA crash can't take the app down.
It talks JSON lines: commands on stdin, events on stdout. Run it with `python -m
modellab.inference.transformers_worker`; `transformers_engine.py` is the other end.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from typing import Any

from ..procs import take_stdin
from .base import VC_RUNTIME_HINT, out_of_memory

# Nothing in this process may reach the network: the weights are already on disk.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# On a graphics card, Transformers replaces parts of nearly every model with compiled code from the Hugging
# Face Hub, unless it is told not to. Without the network that code is missing, and no model would load. Model
# Lab doesn't run code from repositories anyway.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # so that cuda:1 is the card NVML calls 1


NO_MEMORY = (
    "There wasn't enough memory. Close other programs, or use a smaller model or its GGUF version."
    + (" A larger Windows paging file can help too." if os.name == "nt" else "")
)


class WorkerError(RuntimeError):
    """A problem to show the user as it is."""


class Channel:
    """Keep the real stdout for events, and send everything libraries print to stderr."""

    def __init__(self) -> None:
        self._out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
        os.dup2(2, 1)
        self._lock = threading.Lock()

    def send(self, kind: str, **data: Any) -> None:
        line = json.dumps({"type": kind, **data}, ensure_ascii=False)
        with self._lock:
            self._out.write(line + "\n")
            self._out.flush()


class TextDecoder:
    """Turn tokens into text one at a time without breaking characters that span several tokens."""

    def __init__(self, tokenizer: Any):
        self._tokenizer = tokenizer
        self._ids: list[int] = []
        self._start = 0  # tokens before this are fully printed
        self._shown = 0

    def push(self, token: int) -> str:
        self._ids.append(token)
        before = self._decode(self._ids[self._start : self._shown])
        after = self._decode(self._ids[self._start :])
        if after.endswith("�") or len(after) <= len(before):
            return ""
        self._start, self._shown = self._shown, len(self._ids)
        return after[len(before) :]

    def _decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


class StopText:
    """Hold back text that might be the beginning of a stop sequence."""

    def __init__(self, stops: list[str]):
        self._stops = [s for s in stops if s]
        self._held = ""
        self.hit = False

    def push(self, text: str) -> str:
        if self.hit:
            return ""
        self._held += text
        ends = [i for s in self._stops if (i := self._held.find(s)) >= 0]
        if ends:
            self.hit = True
            ready, self._held = self._held[: min(ends)], ""
            return ready
        keep = max(
            (
                n
                for s in self._stops
                for n in range(min(len(s) - 1, len(self._held)), 0, -1)
                if self._held.endswith(s[:n])
            ),
            default=0,
        )
        cut = len(self._held) - keep
        ready, self._held = self._held[:cut], self._held[cut:]
        return ready

    def finish(self) -> str:
        ready, self._held = ("" if self.hit else self._held), ""
        return ready


class Worker:
    def __init__(self, channel: Channel):
        self._channel = channel
        self._cancel = threading.Event()
        self._model: Any = None
        self._tokenizer: Any = None
        self._device = "cpu"

    def cancel(self) -> None:
        self._cancel.set()

    def handle(self, command: dict[str, Any]) -> None:
        kind = command.get("type")
        if kind == "load":
            self._load(command)
        elif kind == "generate":
            self._generate(command)
        elif kind == "render":
            self._channel.send("rendered", prompt=self._render(command["messages"]))

    def _load(self, command: dict[str, Any]) -> None:
        started = time.perf_counter()
        try:
            import torch
            import transformers
        except ModuleNotFoundError as exc:
            raise WorkerError(
                f"PyTorch or Transformers is not installed ({exc.name}). "
                "Install it in Settings, or use the GGUF version of this model."
            ) from exc
        except (ImportError, OSError) as exc:  # installed, but a library it needs is missing or too old
            if out_of_memory(str(exc)):
                raise WorkerError(NO_MEMORY) from exc
            hint = f" {VC_RUNTIME_HINT}" if os.name == "nt" else ""
            raise WorkerError(f"PyTorch could not start.{hint} Details: {exc}") from exc
        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()
        device = command.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda"):
            check_cuda(torch, device)
        dtype = command.get("dtype") or ("bfloat16" if device.startswith("cuda") else "float32")

        path = command["path"]
        safe = {"trust_remote_code": False, "local_files_only": True}
        try:
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(path, **safe)
            self._model = transformers.AutoModelForCausalLM.from_pretrained(
                path,
                dtype=getattr(torch, dtype),
                device_map={"": device},
                use_safetensors=True,
                use_kernels=False,
                **safe,
            )
        except torch.OutOfMemoryError as exc:
            raise WorkerError(
                "There wasn't enough VRAM to load this model at 16-bit. Try its GGUF version."
            ) from exc
        except (ValueError, KeyError, OSError, ImportError) as exc:
            if out_of_memory(str(exc)):
                raise WorkerError(NO_MEMORY) from exc
            raise WorkerError(explain_load_error(str(exc))) from exc
        self._model.eval()
        self._device = device
        self._channel.send(
            "loaded",
            load_ms=(time.perf_counter() - started) * 1000,
            versions={"torch": torch.__version__, "transformers": transformers.__version__},
            settings={
                "device": device,
                "dtype": dtype,
                "attention": getattr(self._model.config, "_attn_implementation", None),
                "class": type(self._model).__name__,
            },
            memory=self._memory(),
            chat_template=bool(getattr(self._tokenizer, "chat_template", None)),
        )

    def _memory(self) -> dict[str, Any]:
        import torch

        if not self._device.startswith("cuda"):
            return {}
        return {
            "torch_allocated": torch.cuda.memory_allocated(self._device),
            "torch_peak": torch.cuda.max_memory_allocated(self._device),
        }

    def _render(self, messages: list[dict[str, str]]) -> str:
        if not getattr(self._tokenizer, "chat_template", None):
            raise WorkerError("This model has no chat template. Use raw completion instead.")
        try:
            return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception as exc:  # templates are written by model authors and can reject a conversation
            raise WorkerError(f"The model's chat template rejected this conversation: {exc}") from exc

    def _generate(self, command: dict[str, Any]) -> None:
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        self._cancel.clear()
        chat = command["mode"] == "chat"
        prompt = self._render(command["messages"]) if chat else command["prompt"]
        # A chat template already contains the special tokens. Adding them again would double the first one.
        encoded = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=not chat)
        ids = encoded["input_ids"].to(self._device)
        prompt_tokens = int(ids.shape[1])
        o = command["options"]
        limit = int(command["context"])
        if prompt_tokens == 0:
            raise WorkerError("The prompt is empty.")
        if prompt_tokens >= limit:
            raise WorkerError("The prompt is longer than the context length this model was loaded with.")

        decoder, stops = TextDecoder(self._tokenizer), StopText(o["stop"])
        times: list[float] = []
        state = {"prompt_seen": False}
        channel, cancel = self._channel, self._cancel

        class Streamer:
            def put(self, value: Any) -> None:
                if not state["prompt_seen"]:  # generate() sends the prompt first
                    state["prompt_seen"] = True
                    return
                times.append(time.perf_counter())
                for token in value.reshape(-1).tolist():
                    text = stops.push(decoder.push(token))
                    if text:
                        channel.send("token", text=text)

            def end(self) -> None:
                pass

        class UserStop(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **_: Any) -> Any:
                done = cancel.is_set() or stops.hit
                return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

        own = self._model.generation_config
        end_ids = own.eos_token_id if own.eos_token_id is not None else self._tokenizer.eos_token_id
        sampling = o["temperature"] > 0
        settings: dict[str, Any] = {
            "max_new_tokens": min(int(o["max_tokens"]), limit - prompt_tokens),
            "disable_compile": True,  # on GPUs, some models would spend the first answers compiling
            "do_sample": sampling,
            "repetition_penalty": o["repeat_penalty"],
            "eos_token_id": end_ids,
            "bos_token_id": own.bos_token_id,
            "pad_token_id": own.pad_token_id
            if own.pad_token_id is not None
            else (end_ids[0] if isinstance(end_ids, list) else end_ids),
        }
        if sampling:
            settings |= {
                "temperature": o["temperature"],
                "top_p": o["top_p"],
                "top_k": o["top_k"] or 0,
                "min_p": o["min_p"] or None,
            }
        # A fresh config, because the repository's own one may carry sampling defaults.
        config = GenerationConfig(**settings)
        self._model.generation_config = config
        torch.manual_seed(o["seed"])
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                output = self._model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    generation_config=config,
                    streamer=Streamer(),
                    stopping_criteria=StoppingCriteriaList([UserStop()]),
                )
        except torch.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise WorkerError("The GPU ran out of memory while answering. Use less context.") from exc
        finally:
            self._model.generation_config = own
        ended = time.perf_counter()
        tail = stops.finish()
        if tail:
            channel.send("token", text=tail)
        produced = int(output.shape[1]) - prompt_tokens
        finish = "cancelled" if cancel.is_set() else "stop"
        ended_naturally = stops.hit or (
            produced > 0 and int(output[0, -1]) in (end_ids if isinstance(end_ids, list) else [end_ids])
        )
        if finish == "stop" and not ended_naturally:
            finish = "length"
        ttft = times[0] - started if times else None
        channel.send(
            "done",
            finish=finish,
            prompt_tokens=prompt_tokens,
            completion_tokens=produced,
            ttft_ms=ttft * 1000 if ttft else None,
            # Time to the first token covers the whole prompt plus one decoding step.
            prompt_tps=prompt_tokens / ttft if ttft else None,
            gen_tps=(len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None,
            total_ms=(ended - started) * 1000,
            memory=self._memory(),
        )


def check_cuda(torch: Any, device: str) -> None:
    """Catch a PyTorch build that can't drive this card before it fails with an unreadable error."""
    if not torch.cuda.is_available():
        build = torch.version.cuda
        raise WorkerError(
            "PyTorch can't use the GPU. "
            + (
                f"It was built for CUDA {build}, so check the NVIDIA driver."
                if build
                else "The processor-only version is installed."
            )
        )
    index = int(device.split(":")[1]) if ":" in device else 0
    major, minor = torch.cuda.get_device_capability(index)
    compiled = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    if compiled and not _supported(major, minor, compiled):
        raise WorkerError(
            f"This PyTorch ({torch.__version__}) has no support for the {torch.cuda.get_device_name(index)} "
            f"(sm_{major}{minor}). Use the GGUF version of this model."
        )


def _supported(major: int, minor: int, compiled: list[str]) -> bool:
    """CUDA code runs on cards of the same major version with an equal or higher minor version."""
    for arch in compiled:
        digits = "".join(c for c in arch[3:] if c.isdigit())
        if int(digits[:-1]) == major and int(digits[-1]) <= minor:
            return True
    return False


def explain_load_error(message: str) -> str:
    first = message.strip().splitlines()[0][:300] if message.strip() else "no details given"
    if "trust_remote_code" in message or "custom code" in message:
        return (
            "This model needs Python code from its repository, which Model Lab never runs. "
            "Try its GGUF version, if there is one."
        )
    if "does not recognize this architecture" in message or "Unrecognized configuration class" in message:
        return "The installed Transformers version doesn't support this architecture as a text model."
    return f"Transformers could not load this model: {first}"


def use_site() -> None:
    """Find PyTorch in the folder that was given. Last in line, so that our own packages win."""
    if len(sys.argv) == 3 and sys.argv[1] == "--site":
        sys.path.append(sys.argv[2])


def main() -> None:
    use_site()
    channel = Channel()
    worker = Worker(channel)
    commands: queue.Queue[dict[str, Any] | None] = queue.Queue()
    pipe = take_stdin()  # bytes: Windows would otherwise decode with a legacy code page

    def listen() -> None:
        for line in pipe:
            command = json.loads(line)
            if command.get("type") == "cancel":
                worker.cancel()
            else:
                commands.put(command)
        worker.cancel()
        commands.put(None)  # the app closed the pipe

    threading.Thread(target=listen, daemon=True).start()
    channel.send("ready")
    while (command := commands.get()) is not None:
        try:
            worker.handle(command)
        except WorkerError as exc:
            channel.send("error", message=str(exc))
        except Exception as exc:
            import traceback

            traceback.print_exc(file=sys.stderr)
            if isinstance(exc, MemoryError) or out_of_memory(str(exc)):
                channel.send("error", message=NO_MEMORY)
            else:
                channel.send(
                    "error", message=f"Unexpected problem in Transformers: {type(exc).__name__}: {exc}"
                )


if __name__ == "__main__":
    main()
