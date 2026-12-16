"""Database, folder lock, hardware advice, memory estimates and the llama.cpp installer."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from modellab import net, procs, runtimes
from modellab.db import Database, DatabaseTooNew
from modellab.events import EventBus
from modellab.hardware import HardwareMonitor, Nvml, advise, card_index
from modellab.inference.base import out_of_memory
from modellab.inference.llama_cpp import explain_failure, read_log, where_it_runs
from modellab.inference.transformers_engine import explain_crash
from modellab.inference.transformers_worker import StopText, Worker, _supported
from modellab.models.estimate import GIB, Shape, fit
from modellab.paths import AlreadyRunning, DataDirLock

# -- database -----------------------------------------------------------------------------------------


def test_database_is_created_and_reopened(tmp_path: Path):
    db = Database(tmp_path / "a.db")
    db.insert("settings", {"key": "theme", "value": '"light"', "updated_at": "now"})
    db.close()
    again = Database(tmp_path / "a.db")
    assert again.one("SELECT value FROM settings")["value"] == '"light"'
    assert again.one("PRAGMA journal_mode")["journal_mode"] == "wal"


def test_newer_database_is_left_alone(tmp_path: Path):
    path = tmp_path / "a.db"
    Database(path).close()
    with sqlite3.connect(path) as raw:
        raw.execute("PRAGMA user_version = 999")
    before = path.read_bytes()
    with pytest.raises(DatabaseTooNew):
        Database(path)
    assert path.read_bytes() == before


def test_database_is_backed_up_before_a_migration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from modellab import db as db_module

    Database(tmp_path / "a.db").close()
    real = db_module._load_migrations()
    latest = real[-1][0]
    extra = (latest + 1, "CREATE TABLE extra (x);")
    monkeypatch.setattr(db_module, "_load_migrations", lambda: [*real, extra])
    db = Database(tmp_path / "a.db", tmp_path / "backups")
    assert db.schema_version == latest + 1
    (backup,) = (tmp_path / "backups").iterdir()
    with sqlite3.connect(backup) as raw:
        assert raw.execute("PRAGMA user_version").fetchone() == (latest,)


def test_results_of_the_first_version_survive_the_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from modellab import db as db_module

    real = db_module._load_migrations()
    with monkeypatch.context() as patch:
        patch.setattr(db_module, "_load_migrations", lambda: real[:1])
        old = Database(tmp_path / "a.db")
        old.insert("settings", {"key": "theme", "value": "light", "updated_at": "now"})
        old.close()
    db = Database(tmp_path / "a.db", tmp_path / "backups")
    assert db.schema_version == real[-1][0] > 1
    assert db.one("SELECT value FROM settings")["value"] == "light"
    assert db.all("SELECT * FROM comparisons") == db.all("SELECT * FROM drafts") == []


def test_failed_migration_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from modellab import db as db_module

    Database(tmp_path / "a.db").close()
    real = db_module._load_migrations()
    latest = real[-1][0]
    broken = (latest + 1, "CREATE TABLE extra (x); SELECT * FROM missing;")
    monkeypatch.setattr(db_module, "_load_migrations", lambda: [*real, broken])
    with pytest.raises(sqlite3.Error):
        Database(tmp_path / "a.db")
    with sqlite3.connect(tmp_path / "a.db") as raw:
        assert raw.execute("PRAGMA user_version").fetchone() == (latest,)
        assert raw.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'extra'").fetchone() == (0,)


def test_transaction_rolls_back(tmp_path: Path):
    db = Database(tmp_path / "a.db")
    with pytest.raises(RuntimeError), db.transaction():
        db.insert("settings", {"key": "a", "value": "1", "updated_at": "now"})
        raise RuntimeError
    assert db.all("SELECT * FROM settings") == []


def test_second_copy_is_refused(tmp_path: Path):
    first = DataDirLock(tmp_path / "lock")
    first.acquire()
    code = (
        "import sys; from pathlib import Path; from modellab.paths import *\n"
        "try: DataDirLock(Path(sys.argv[1])).acquire()\nexcept AlreadyRunning: sys.exit(3)"
    )
    assert subprocess.run([sys.executable, "-c", code, str(tmp_path / "lock")]).returncode == 3
    first.release()
    assert subprocess.run([sys.executable, "-c", code, str(tmp_path / "lock")]).returncode == 0
    assert issubclass(AlreadyRunning, RuntimeError)


# -- hardware advice ----------------------------------------------------------------------------------


def computer(*gpus: dict, ram_gib: int = 64) -> dict:
    return {"gpus": list(gpus), "ram_total": ram_gib * GIB, "cpu": {"cores": 24, "threads": 48, "name": "x"}}


def nvidia(name: str, gib: int, capability: str, cuda: str | None = "13.4") -> dict:
    return {
        "index": 0,
        "name": name,
        "vendor": "nvidia",
        "vram_total": gib * GIB,
        "capability": capability,
        "cuda_driver": cuda,
        "usable": True,
        "torch_supported": tuple(map(int, capability.split("."))) >= (7, 5),
    }


def test_rtx_5090_gets_native_kernels():
    advice = advise(computer(nvidia("NVIDIA GeForce RTX 5090", 32, "12.0")))
    assert (advice["device"], advice["dtype"], advice["llama_build"]) == ("cuda:0", "bfloat16", "cuda13")
    assert advice["notes"] == []
    assert "15B at 16-bit" in advice["headline"]


def test_old_driver_on_a_new_card_is_explained():
    advice = advise(computer(nvidia("NVIDIA GeForce RTX 5090", 32, "12.0", cuda="12.9")))
    assert advice["llama_build"] == "cuda12"
    assert any("580 or newer" in note for note in advice["notes"])


def test_pascal_card_uses_cuda_12_and_no_pytorch():
    advice = advise(computer(nvidia("NVIDIA GeForce GTX 1080", 8, "6.1")))
    assert (advice["llama_build"], advice["dtype"]) == ("cuda12", "float16")
    assert any("too old for current PyTorch" in note for note in advice["notes"])


def test_amd_and_no_card():
    amd = {**nvidia("AMD Radeon RX 7900", 24, "0.0"), "vendor": "amd", "usable": False}
    assert advise(computer(amd))["llama_build"] == "vulkan"
    alone = advise(computer(ram_gib=16))
    assert (alone["device"], alone["llama_build"]) == ("cpu", "cpu")


class FakeDriver:
    """Answers like NVIDIA's library for an RTX 5090. What it can't answer raises, as the real one does."""

    NVML_TEMPERATURE_GPU = NVML_CLOCK_GRAPHICS = 0
    nvmlDeviceGetCount = staticmethod(lambda: 1)
    nvmlDeviceGetHandleByIndex = staticmethod(lambda index: object())
    nvmlSystemGetDriverVersion = staticmethod(lambda: "591.44")
    nvmlSystemGetCudaDriverVersion_v2 = staticmethod(lambda: 13010)
    nvmlDeviceGetName = staticmethod(lambda card: "NVIDIA GeForce RTX 5090")
    nvmlDeviceGetCudaComputeCapability = staticmethod(lambda card: (12, 0))
    nvmlDeviceGetMemoryInfo = staticmethod(lambda card: SimpleNamespace(total=34190917632, used=2 * GIB))
    nvmlDeviceGetUtilizationRates = staticmethod(lambda card: SimpleNamespace(gpu=97))
    nvmlDeviceGetPowerUsage = staticmethod(lambda card: 512_300)


def test_graphics_card_facts_and_readings():
    nvml = Nvml()
    nvml._nv = FakeDriver  # type: ignore[assignment]
    (card,) = nvml.describe()
    assert (card["name"], card["driver"], card["cuda_driver"]) == (
        "NVIDIA GeForce RTX 5090",
        "591.44",
        "13.1",
    )
    assert (card["capability"], card["generation"], card["torch_supported"]) == ("12.0", "Blackwell", True)
    advice = advise(computer(card))
    assert (advice["device"], advice["llama_build"], advice["notes"]) == ("cuda:0", "cuda13", [])
    (reading,) = nvml.sample()
    assert (reading["utilization"], reading["vram_used"], reading["power_w"]) == (97, 2 * GIB, 512.3)
    assert reading["fan"] is None and reading["temperature"] is None  # not reported, so not invented
    assert (nvml.vram_used(0), nvml.vram_used(1), nvml.vram_used(None)) == (2 * GIB, None, None)


def test_memory_is_read_from_the_card_that_is_used():
    assert [card_index(d) for d in ("cuda:0", "cuda:1", "cpu", "vulkan", "auto", None)] == [0, 1] + [None] * 4
    monitor = HardwareMonitor(hardware=None, events=EventBus())  # type: ignore[arg-type]

    def read(ram: int, first: int, second: int) -> None:
        cards = [{"index": 0, "vram_used": first}, {"index": 1, "vram_used": second}]
        monitor.record({"time": 0, "ram_used": ram, "gpus": cards})

    read(9, 900, 5)
    monitor.start_peak()
    read(2, 100, 70)
    for _ in range(2000):  # much longer than the history that is kept for the charts
        read(1, 100, 60)
    assert monitor.peak(card=1) == {"vram_used": 70, "ram_used": 2}
    assert monitor.peak(card=None)["vram_used"] is None


def test_largest_card_is_chosen():
    small = nvidia("Small", 12, "8.6")
    large = {**nvidia("Large", 24, "8.9"), "index": 1}
    advice = advise(computer(small, large))
    assert advice["device"] == "cuda:1"
    assert any("one at a time: Large" in note for note in advice["notes"])


QWEN3_4B = Shape(layers=36, kv_heads=8, head_dim=128)


@pytest.mark.parametrize(
    ("weights_gb", "gpus", "ram", "split", "verdict"),
    [
        (8.0, [nvidia("RTX 5090", 32, "12.0")], 64, False, "gpu"),
        (40.0, [nvidia("RTX 5090", 32, "12.0")], 64, True, "split"),
        (40.0, [nvidia("RTX 5090", 32, "12.0")], 64, False, "cpu"),
        (2.5, [], 16, True, "cpu"),
        (200.0, [nvidia("RTX 5090", 32, "12.0")], 64, True, "too_big"),
    ],
)
def test_fit(weights_gb: float, gpus: list, ram: int, split: bool, verdict: str):
    result = fit(
        weights=int(weights_gb * 1e9),
        shape=QWEN3_4B,
        model_context=32768,
        wanted_context=4096,
        can_split=split,
        gpus=gpus,
        ram_total=ram * GIB,
    )
    assert result["verdict"] == verdict


def test_cache_size_matches_llama_cpp():
    """llama.cpp logs 80.00 MiB for SmolLM2-360M at 2048 tokens."""
    assert Shape(layers=32, kv_heads=5, head_dim=64).cache_bytes(2048) == 80 * 1024**2


def test_cuda_support_rule():
    torch_2_15 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    assert _supported(12, 0, torch_2_15)  # RTX 5090
    assert _supported(8, 9, torch_2_15)  # RTX 4090 runs sm_86 code
    assert not _supported(12, 0, ["sm_75", "sm_80", "sm_86", "sm_90"])  # CUDA 12.6 builds
    assert not _supported(6, 1, torch_2_15)


# -- llama.cpp ----------------------------------------------------------------------------------------


def test_log_reading():
    log = """
    load_tensors: offloaded 37/37 layers to GPU
    load_tensors:        CUDA0 model buffer size =  2075.86 MiB
    load_tensors:   CPU_Mapped model buffer size =   304.50 MiB
    llama_kv_cache:      CUDA0 KV buffer size =   576.00 MiB
    sched_reserve:      CUDA0 compute buffer size =   301.75 MiB
    sched_reserve:  CUDA_Host compute buffer size =    12.01 MiB
    """
    facts = read_log(log)
    assert (facts["layers_on_gpu"], facts["layers_total"]) == (37, 37)
    assert facts["buffers"]["gpu_allocated"] == pytest.approx((2075.86 + 576 + 301.75) * 1024**2, abs=4)
    assert facts["buffers"]["system_allocated"] == pytest.approx((304.5 + 12.01) * 1024**2, abs=4)


def test_only_a_model_on_the_card_counts_as_gpu():
    on_card = read_log("load_tensors: offloaded 37/37 layers to GPU\n: CUDA0 model buffer size = 2075.86 MiB")
    assert where_it_runs(on_card, "cuda:0") == ("cuda:0", [])
    split = read_log("load_tensors: offloaded 20/37 layers to GPU\n: CUDA0 model buffer size = 1000.00 MiB")
    device, (note,) = where_it_runs(split, "cuda:0")
    assert (device, note[:12]) == ("cuda:0", "20 of 37 lay")
    # The official CUDA build on a computer without a card: the layer line is wrong, the buffers are right.
    fallen_back = read_log(
        "ggml_cuda_init: failed to initialize CUDA: (null)\n"
        "load_tensors: offloaded 33/33 layers to GPU\n"
        "load_tensors:   CPU_Mapped model buffer size =  2380.00 MiB"
    )
    device, (note,) = where_it_runs(fallen_back, "cuda:0")
    assert device == "cpu" and "runs on the processor" in note
    assert where_it_runs(fallen_back, "cpu") == ("cpu", [])
    assert where_it_runs({}, "cuda:0") == ("cuda:0", [])  # a log that can't be read proves nothing


@pytest.mark.parametrize(
    ("log", "message"),
    [
        ("error loading model: unknown model architecture: 'qwen9'", "doesn't support the qwen9"),
        ("ggml_backend_cuda: failed to allocate CUDA0 buffer", "enough memory"),
        ("gguf_init: invalid magic characters", "damaged or incomplete"),
        ("0.00.1 E srv load_model: failed to load model, 'x'", "failed to load model"),
        ("", "exit code 1"),
    ],
)
def test_failures_are_explained(log: str, message: str):
    assert message in explain_failure(log, 1)


def test_an_engine_that_was_stopped_from_outside_is_explained():
    assert "memory ran out" in explain_failure("loading", -9)
    assert (
        explain_failure("", 1, "finish this answer") == "llama.cpp could not finish this answer: exit code 1"
    )
    assert "memory ran out" in explain_crash("", -9)
    assert explain_crash("", None) == "The Transformers process stopped unexpectedly."
    crashed = explain_crash("one\n  two  \n", 0xC0000005)
    assert (
        crashed == "The Transformers process stopped unexpectedly (exit code 0xc0000005). Last message: two"
    )


@pytest.mark.parametrize(
    "text",
    [
        "[WinError 1455] Die Auslagerungsdatei ist zu klein, um diesen Vorgang durchzuführen",
        "The paging file is too small for this operation to complete. (os error 1455)",
        "DefaultCPUAllocator: not enough memory: you tried to allocate 4294967296 bytes.",
        "std::bad_alloc",
    ],
)
def test_missing_memory_is_recognized(text: str):
    assert out_of_memory(text)
    assert not out_of_memory("[WinError 126] The specified module could not be found")


@pytest.mark.parametrize(
    ("text", "version"),
    [
        ("version: 1.1.1-dev (build 12977, commit 1579b0254)", "1.1.1-dev (b12977)"),  # the official build
        ("version: 1.1.1-dev (build 1, commit 1579b02)", "1.1.1-dev (1579b02)"),
        ("version: 6500 (abc1234)", "6500 (abc1234)"),
        ("something else", None),
    ],
)
def test_version_text(text: str, version: str | None):
    assert runtimes._parse_version(text) == version


# -- small parts --------------------------------------------------------------------------------------


def test_stop_text_is_never_shown():
    stop = StopText(["\nQuestion:", "END"])
    shown = "".join(stop.push(piece) for piece in ["The answer", " is 4.\nQu", "est", "ion", ": next", "END"])
    assert (shown, stop.hit) == ("The answer is 4.", True)
    stop = StopText(["\nQuestion:"])
    shown = "".join(stop.push(piece) for piece in ["a\nQue", "en"]) + stop.finish()
    assert (shown, stop.hit) == ("a\nQueen", False)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_transformers_gets_no_code_from_the_hub(device: str, monkeypatch: pytest.MonkeyPatch):
    """Left alone, it fetches compiled code for every model on a graphics card, and fails without network."""
    asked: dict[str, dict] = {}

    def loader(name: str, **attributes):
        def from_pretrained(path: str, **options):
            asked[name] = options
            return SimpleNamespace(eval=lambda: None, **attributes)

        return SimpleNamespace(from_pretrained=from_pretrained)

    card = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda index: (12, 0),
        get_arch_list=lambda: ["sm_120"],
        memory_allocated=lambda device: 1,
        max_memory_allocated=lambda device: 2,
    )
    quiet = SimpleNamespace(set_verbosity_error=lambda: None, disable_progress_bar=lambda: None)
    torch = SimpleNamespace(__version__="2", cuda=card, bfloat16="bf16", OutOfMemoryError=MemoryError)
    transformers = SimpleNamespace(
        __version__="5",
        logging=quiet,
        AutoTokenizer=loader("tokenizer", chat_template=None),
        AutoModelForCausalLM=loader("model", config=None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    sent: list[str] = []
    worker = Worker(SimpleNamespace(send=lambda kind, **data: sent.append(kind)))
    worker.handle({"type": "load", "path": "somewhere", "device": device, "dtype": "bfloat16"})
    assert sent == ["loaded"]
    assert asked["model"]["use_kernels"] is False
    assert os.environ["USE_HUB_KERNELS"] == "NO"
    for options in asked.values():
        assert options["local_files_only"] is True and options["trust_remote_code"] is False


def test_local_and_external_addresses():
    for local in (
        "http://127.0.0.1:1",
        "http://localhost:1",
        "http://192.168.0.4",
        "http://100.101.1.2",
        "http://[::1]:1",
        "http://[::ffff:10.0.0.2]",
    ):
        assert not net.is_external(local), local
    for external in (
        "https://8.8.8.8",
        "https://203.0.113.9",
        "http://[::ffff:8.8.8.8]",
        "https://no-such-host.invalid",
        "not a url",
    ):
        assert net.is_external(external), external


def test_waiting_for_input_does_not_block_other_libraries():
    """On Windows, anyone who touches the standard input has to wait while a thread reads from it. Many DLLs
    look at it when they load, which once kept PyTorch from ever starting.
    """
    code = """
import os, stat, threading, time
from modellab import procs

pipe = procs.take_stdin()
threading.Thread(target=lambda: print(pipe.readline().decode().strip(), flush=True)).start()
time.sleep(0.5)
if os.name == "nt":
    import ctypes, msvcrt

    kernel32 = ctypes.windll.kernel32
    kernel32.GetStdHandle.restype = ctypes.c_void_p
    kernel32.GetFileType.argtypes = [ctypes.c_void_p]
    kernel32.GetFileType(kernel32.GetStdHandle(-10))  # waits for the pipe itself
    msvcrt.setmode(0, os.O_BINARY)  # waits for file number 0 in the C library
print("empty" if stat.S_ISCHR(os.fstat(0).st_mode) else "a pipe", flush=True)
"""
    process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    rescue = threading.Timer(20, process.kill)
    rescue.start()
    assert process.stdout.readline().split() == [b"empty"], "it hung, or the input is still the pipe"
    out, _ = process.communicate(b"hello\n")  # the thread still gets what is sent
    rescue.cancel()
    assert out.split() == [b"hello"]


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS has no way to tie a child to its parent")
def test_engines_die_with_the_app():
    """Kill the parent the hard way. The child must not stay behind holding VRAM."""
    code = (
        "import sys, time; from modellab import procs\n"
        "child = procs.spawn([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True); time.sleep(60)"
    )
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    child = psutil.Process(int(parent.stdout.readline()))
    assert child.is_running()
    parent.kill()
    parent.wait()
    gone, _ = psutil.wait_procs([child], timeout=5)
    assert gone or child.status() == psutil.STATUS_ZOMBIE
    assert procs.free_port() > 1023
