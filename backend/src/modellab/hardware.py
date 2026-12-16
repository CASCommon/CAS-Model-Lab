"""Detect this computer's hardware and watch it while models run."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import platform
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from .db import Database, now
from .events import EventBus

log = logging.getLogger(__name__)

# CUDA compute capability -> generation name. (12, 0) is the RTX 50 series.
_GENERATIONS = {
    12: "Blackwell",
    10: "Blackwell",
    9: "Hopper",
    8: "Ampere or Ada",
    7: "Turing or Volta",
    6: "Pascal",
}
# PyTorch's CUDA 13.2 build ships kernels from Turing (7.5) up. CUDA 13 dropped everything older.
_OLDEST_TORCH = (7, 5)


class Nvml:
    """NVIDIA's management library. Comes with the driver, so there is nothing to install."""

    def __init__(self) -> None:
        self.error: str | None = None
        self._nv = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nv = pynvml
        except Exception as exc:  # no NVIDIA driver, or a broken one
            self.error = str(exc) or type(exc).__name__

    @property
    def available(self) -> bool:
        return self._nv is not None

    def _try(self, name: str, *args: Any) -> Any:
        """Call an NVML function, returning None where the card or driver doesn't support it."""
        try:
            return getattr(self._nv, name)(*args)
        except Exception:
            return None

    def _handles(self) -> list[Any]:
        if not self._nv:
            return []
        return [self._nv.nvmlDeviceGetHandleByIndex(i) for i in range(self._try("nvmlDeviceGetCount") or 0)]

    def describe(self) -> list[dict[str, Any]]:
        driver = self._try("nvmlSystemGetDriverVersion") if self._nv else None
        cuda = self._try("nvmlSystemGetCudaDriverVersion_v2") if self._nv else None
        gpus = []
        for index, handle in enumerate(self._handles()):
            memory = self._try("nvmlDeviceGetMemoryInfo", handle)
            capability = self._try("nvmlDeviceGetCudaComputeCapability", handle)
            gpus.append(
                {
                    "index": index,
                    "name": _text(self._try("nvmlDeviceGetName", handle)) or "NVIDIA GPU",
                    "vendor": "nvidia",
                    "vram_total": int(memory.total) if memory else 0,
                    "driver": _text(driver),
                    "cuda_driver": f"{cuda // 1000}.{cuda % 1000 // 10}" if cuda else None,
                    "capability": f"{capability[0]}.{capability[1]}" if capability else None,
                    "generation": _GENERATIONS.get(capability[0]) if capability else None,
                    "usable": bool(memory),
                    "torch_supported": bool(capability) and tuple(capability) >= _OLDEST_TORCH,
                }
            )
        return gpus

    def sample(self) -> list[dict[str, Any]]:
        nv = self._nv
        out = []
        for index, handle in enumerate(self._handles()):
            memory = self._try("nvmlDeviceGetMemoryInfo", handle)
            load = self._try("nvmlDeviceGetUtilizationRates", handle)
            power = self._try("nvmlDeviceGetPowerUsage", handle)
            limit = self._try("nvmlDeviceGetEnforcedPowerLimit", handle)
            out.append(
                {
                    "index": index,
                    "utilization": load.gpu if load else None,
                    "vram_used": int(memory.used) if memory else None,
                    "vram_total": int(memory.total) if memory else None,
                    "temperature": self._try("nvmlDeviceGetTemperature", handle, nv.NVML_TEMPERATURE_GPU),
                    "power_w": power / 1000 if power is not None else None,
                    "power_limit_w": limit / 1000 if limit is not None else None,
                    "clock_mhz": self._try("nvmlDeviceGetClockInfo", handle, nv.NVML_CLOCK_GRAPHICS),
                    "fan": self._try("nvmlDeviceGetFanSpeed", handle),
                }
            )
        return out

    def vram_used(self, index: int | None) -> int | None:
        handles = self._handles()
        if index is None or index >= len(handles):
            return None
        memory = self._try("nvmlDeviceGetMemoryInfo", handles[index])
        return int(memory.used) if memory else None


class Hardware:
    def __init__(self, packages: Callable[[], dict[str, str | None]]) -> None:
        self.nvml = Nvml()
        self._packages = packages  # the PyTorch and Transformers in use
        self._snapshot: dict[str, Any] | None = None

    def snapshot(self, refresh: bool = False) -> dict[str, Any]:
        if self._snapshot is None or refresh:
            self._snapshot = self._detect()
        return self._snapshot

    def remember(self, db: Database) -> str:
        """Keep these facts, so that a result still says what it ran on after the computer has changed."""
        snapshot = self.snapshot()
        with db.transaction():
            if not db.execute("UPDATE hardware SET last_seen = ? WHERE id = ?", (now(), snapshot["id"])):
                db.insert(
                    "hardware",
                    {"id": snapshot["id"], "data": snapshot, "first_seen": now(), "last_seen": now()},
                )
        return snapshot["id"]

    def _detect(self) -> dict[str, Any]:
        gpus = self.nvml.describe()
        gpus += [g for g in _other_gpus() if g["name"] not in {n["name"] for n in gpus}]
        facts = {
            "os": _os_name(),
            "machine": platform.machine(),
            "cpu": {
                "name": _cpu_name(),
                "cores": psutil.cpu_count(logical=False) or psutil.cpu_count() or 1,
                "threads": psutil.cpu_count() or 1,
            },
            "ram_total": psutil.virtual_memory().total,
            "gpus": gpus,
            "nvml_error": self.nvml.error,
            "python": platform.python_version(),
            "packages": self._packages(),
            "cpp_runtime": cpp_runtime(),
        }
        return {**facts, "id": _identity(facts), "advice": advise(facts)}

    def sample(self) -> dict[str, Any]:
        memory = psutil.virtual_memory()
        return {
            "time": time.time(),
            "cpu": psutil.cpu_percent(interval=None),
            "ram_used": memory.total - memory.available,
            "ram_total": memory.total,
            "gpus": self.nvml.sample(),
        }


class HardwareMonitor:
    """Samples once a second. Keeps the last ten minutes, and the peaks since a model began to load."""

    def __init__(self, hardware: Hardware, events: EventBus, interval: float = 1.0):
        self._hardware = hardware
        self._events = events
        self._interval = interval
        self.history: deque[dict[str, Any]] = deque(maxlen=int(600 / interval))
        self.start_peak()

    async def run(self) -> None:
        psutil.cpu_percent(interval=None)  # the first reading is meaningless
        while True:
            await asyncio.sleep(self._interval)
            try:
                sample = await asyncio.to_thread(self._hardware.sample)
            except Exception:
                log.exception("Reading the hardware sensors failed")
                await asyncio.sleep(10)
                continue
            self.record(sample)

    def record(self, sample: dict[str, Any]) -> None:
        self.history.append(sample)
        self._ram = max(self._ram or 0, sample["ram_used"])
        for gpu in sample["gpus"]:
            if gpu["vram_used"] is not None:
                self._vram[gpu["index"]] = max(self._vram.get(gpu["index"], 0), gpu["vram_used"])
        self._events.publish("hardware.sample", sample=sample)

    def start_peak(self) -> None:
        self._ram: int | None = None
        self._vram: dict[int, int] = {}

    def peak(self, card: int | None) -> dict[str, Any]:
        """Highest use of one card's VRAM and of system memory since `start_peak`."""
        return {"vram_used": self._vram.get(card) if card is not None else None, "ram_used": self._ram}


def card_index(device: str | None) -> int | None:
    """The NVML index behind a device name such as cuda:0. None for anything that isn't an NVIDIA card."""
    return int(device.split(":")[1]) if device and device.startswith("cuda:") else None


# -- advice -------------------------------------------------------------------------------------------


def advise(facts: dict[str, Any]) -> dict[str, Any]:
    """Recommend inference settings for this computer, in plain words."""
    gib = 1024**3
    nvidia = [g for g in facts["gpus"] if g["vendor"] == "nvidia" and g["usable"]]
    gpu = max(nvidia, key=lambda g: g["vram_total"], default=None)
    threads = max(1, min(facts["cpu"]["cores"], 16))
    notes: list[str] = []

    if gpu is None:
        others = [g for g in facts["gpus"] if g["vendor"] != "nvidia"]
        if others:
            notes.append(
                f"The {others[0]['name']} works through llama.cpp's Vulkan build. "
                "Hugging Face weights run on the processor."
            )
        else:
            notes.append(
                "No graphics card was found. Models run on the processor, so small GGUF files work best."
            )
        budget = facts["ram_total"] * 0.6
        return {
            "device": "vulkan" if others else "cpu",
            "dtype": "float32",
            "llama_build": "vulkan" if others else "cpu",
            "threads": threads,
            "weight_budget": int(budget),
            "headline": _sizes(budget),
            "notes": notes,
        }

    budget = gpu["vram_total"] - 3 * gib
    capability = tuple(int(n) for n in (gpu["capability"] or "0.0").split("."))
    driver_major = int((gpu["cuda_driver"] or "0").split(".")[0])
    # llama.cpp's CUDA 13 build has native kernels for the RTX 50 series. The CUDA 12.4 build does not.
    if driver_major >= 13 and capability >= _OLDEST_TORCH:
        build = "cuda13"
    elif driver_major >= 12:
        build = "cuda12"
        if capability >= (12, 0):
            notes.append("Update the NVIDIA driver to 580 or newer. This card needs it for full speed.")
    else:
        build = "vulkan"
        notes.append(
            "Update the NVIDIA driver. This one is too old for the CUDA builds of llama.cpp and PyTorch."
        )
    if not gpu["torch_supported"]:
        notes.append("This card is too old for current PyTorch. Use GGUF models with llama.cpp.")
    elif driver_major < 13:
        notes.append("PyTorch's CUDA 13.2 build needs NVIDIA driver 580 or newer.")
    if len(nvidia) > 1:
        notes.append(f"{len(nvidia)} NVIDIA cards were found. Model Lab uses one at a time: {gpu['name']}.")
    return {
        "device": f"cuda:{gpu['index']}",
        "dtype": "bfloat16" if capability >= (8, 0) else "float16",
        "llama_build": build,
        "threads": threads,
        "weight_budget": int(budget),
        "headline": _sizes(budget),
        "notes": notes,
    }


def _sizes(budget: float) -> str:
    """Turn a memory budget into model sizes people recognize."""
    full = budget / 2.0 / 1e9  # 16-bit weights: 2 bytes per parameter
    four_bit = budget / 0.62 / 1e9  # Q4_K_M averages about 0.6 bytes per parameter
    return f"Runs models up to about {_round(full)}B at 16-bit, or {_round(four_bit)}B at 4-bit."


def _round(billions: float) -> str:
    return f"{billions:.1f}".rstrip("0").rstrip(".") if billions < 3 else str(int(billions))


# -- platform details ---------------------------------------------------------------------------------


def _identity(facts: dict[str, Any]) -> str:
    """A stable id for this hardware, so runs on different machines are never mixed up."""
    core = {
        "cpu": facts["cpu"],
        "ram_gib": round(facts["ram_total"] / 1024**3),
        "gpus": [(g["name"], g["vram_total"], g.get("driver")) for g in facts["gpus"]],
        "os": facts["os"],
    }
    return "hw_" + hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def cpp_runtime() -> dict[str, Any] | None:
    """Microsoft's C++ runtime, which llama.cpp and PyTorch need on Windows. None on other systems.

    Version 14.40 changed it in a way that makes programs from newer compilers crash with an older one.
    """
    if os.name != "nt":
        return None
    import ctypes

    api = ctypes.WinDLL("version")
    path = str(Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "msvcp140.dll")
    size = api.GetFileVersionInfoSizeW(path, None)
    if not size:
        return {"version": None, "ok": False}
    data = ctypes.create_string_buffer(size)
    value, length = ctypes.c_void_p(), ctypes.c_uint()
    if not api.GetFileVersionInfoW(path, 0, size, data) or not api.VerQueryValueW(
        data, "\\", ctypes.byref(value), ctypes.byref(length)
    ):
        return {"version": None, "ok": False}
    # VS_FIXEDFILEINFO: the file version is in the third number, major in its upper half.
    number = ctypes.cast(value, ctypes.POINTER(ctypes.c_uint32))[2]
    major, minor = number >> 16, number & 0xFFFF
    return {"version": f"{major}.{minor}", "ok": (major, minor) >= (14, 40)}


def _os_name() -> str:
    if os.name == "nt":
        build = sys.getwindowsversion().build  # Windows 11 still reports itself as version 10
        return f"Windows {'11' if build >= 22000 else platform.release()} (build {build})"
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}"
    try:
        return platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
    except OSError:
        return "Linux"


def _cpu_name() -> str:
    try:
        if os.name == "nt":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return " ".join(winreg.QueryValueEx(handle, "ProcessorNameString")[0].split())
        if sys.platform == "linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return " ".join(line.split(":", 1)[1].split())
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _other_gpus() -> list[dict[str, Any]]:
    """Graphics cards NVML doesn't cover: AMD, Intel, or NVIDIA without a working driver."""
    try:
        if os.name == "nt":
            return _windows_gpus()
        if sys.platform == "linux":
            return _linux_gpus()
    except OSError as exc:
        log.info("Could not list other graphics cards: %s", exc)
    return []


def _gpu(name: str, vram: int) -> dict[str, Any]:
    lower = name.lower()
    vendor = "nvidia" if "nvidia" in lower else "amd" if "amd" in lower or "radeon" in lower else "intel"
    return {
        "index": 0,
        "name": name,
        "vendor": vendor,
        "vram_total": vram,
        "driver": None,
        "cuda_driver": None,
        "capability": None,
        "generation": None,
        "usable": False,
        "torch_supported": False,
    }


def _windows_gpus() -> list[dict[str, Any]]:
    import winreg

    display_class = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    found = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, display_class) as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            name = winreg.EnumKey(root, i)
            if not name.isdigit():
                continue
            try:
                with winreg.OpenKey(root, name) as key:
                    label = winreg.QueryValueEx(key, "DriverDesc")[0]
                    try:
                        vram = int(winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")[0])
                    except (FileNotFoundError, TypeError, ValueError):
                        vram = 0
            except OSError:
                continue
            if vram and not any(w in label.lower() for w in ("basic", "virtual", "remote")):
                found.append(_gpu(label, vram))
    return found


def _linux_gpus() -> list[dict[str, Any]]:
    vendors = {"0x1002": "AMD Radeon graphics", "0x8086": "Intel graphics", "0x10de": "NVIDIA graphics"}
    found = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
        vendor = _read(card / "device" / "vendor")
        if vendor in vendors:
            found.append(_gpu(vendors[vendor], int(_read(card / "device" / "mem_info_vram_total") or 0)))
    return found


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return value or None
