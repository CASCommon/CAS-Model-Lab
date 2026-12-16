"""Child processes that cannot outlive Model Lab.

Inference engines hold gigabytes of VRAM. If the app is killed or crashes, an orphaned engine would keep
that memory until the next reboot, so every child is tied to this process by the operating system.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

log = logging.getLogger(__name__)


def show_folder(folder: Path) -> None:
    """Open a folder in the file manager."""
    program = {"win32": "explorer", "darwin": "open"}.get(sys.platform, "xdg-open")
    with contextlib.suppress(OSError):  # no desktop, for example on a server
        subprocess.Popen([program, str(folder)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def spawn(args: Sequence[str], **kwargs: Any) -> subprocess.Popen:
    """Start a child process without a shell and without a console window.

    On Linux the kernel ties the child to the calling thread, so call this from the main thread.
    """
    if os.name == "nt":
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
    elif sys.platform == "linux":
        kwargs["preexec_fn"] = _die_with_parent
    process = subprocess.Popen(list(args), **kwargs)
    if os.name == "nt":
        _assign_to_job(process)
    return process


def python(module: str, *args: str) -> list[str]:
    """The command that runs one of our own modules in a new process.

    Isolated, so that packages or settings of another Python on this computer can't get in the way.
    """
    return [sys.executable, "-I", "-B", "-X", "utf8", "-m", module, *args]


def stop(process: subprocess.Popen, timeout: float = 8.0) -> None:
    """Ask a process to exit, then kill it if it does not."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout)
    except subprocess.TimeoutExpired:
        log.warning("Process %s ignored the stop request and was killed", process.pid)
        process.kill()
        process.wait(5)


def take_stdin() -> BinaryIO:
    """Move the standard input out of the way of libraries, and return it for a thread to wait on.

    On Windows, a thread that waits for data on a pipe locks that pipe. Anyone who only asks what kind of file
    it is has to wait too, and many DLLs ask exactly that about the standard input while they load. Importing
    PyTorch or opening NVIDIA's library would hang for as long as the thread waits. So the thread gets its own
    copy of the pipe, and the standard input of this process becomes empty.
    """
    own = os.fdopen(os.dup(0), "rb")
    with open(os.devnull, "rb") as nothing:
        os.dup2(nothing.fileno(), 0)
    return own


# -- Linux --------------------------------------------------------------------------------------------


def _die_with_parent() -> None:
    import ctypes

    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


# -- Windows ------------------------------------------------------------------------------------------

_job_handle: int | None = None


def _assign_to_job(process: subprocess.Popen) -> None:
    """Put the child in a job object that Windows closes, with everything in it, when we exit."""
    global _job_handle
    try:
        if _job_handle is None:
            _job_handle = _create_kill_on_close_job()
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        if not kernel32.AssignProcessToJobObject(_job_handle, int(process._handle)):  # type: ignore[attr-defined]
            raise ctypes.WinError(ctypes.get_last_error())
    except OSError as exc:
        # Not fatal: normal shutdown still stops the child. Only a hard crash would leave it behind.
        log.warning("Could not tie process %s to Model Lab: %s", process.pid, exc)


def _create_kill_on_close_job() -> int:
    import ctypes
    from ctypes import wintypes

    class IoCounters(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_ulonglong)
            for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    KILL_ON_JOB_CLOSE = 0x2000
    EXTENDED_LIMIT_INFORMATION = 9

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = ctypes.c_int

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(
        job, EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(job)
