"""Windows Win32 Job Object process-tree isolation, memory cap, and bounded pipe capture."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    output_truncated: bool
    elapsed_sec: float


if sys.platform == "win32":
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    JobObjectExtendedLimitInformation = 9
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001
    SYNCHRONIZE = 0x00100000

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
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

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE

    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
         ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE

    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL

    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL


class _Win32JobGuard:
    """Binds a child process tree to an anonymous Win32 Job Object with memory & kill-on-close limits."""

    def __init__(self, memory_limit_mb: int = 1024) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return
        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            return
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if memory_limit_mb > 0:
            mem_bytes = int(memory_limit_mb) * 1024 * 1024
            flags |= JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY
            info.ProcessMemoryLimit = mem_bytes
            info.JobMemoryLimit = mem_bytes
        info.BasicLimitInformation.LimitFlags = flags
        ok = kernel32.SetInformationJobObject(
            h_job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(h_job)
            return
        self._handle = h_job

    def assign_pid(self, pid: int) -> bool:
        if sys.platform != "win32" or not self._handle:
            return False
        h_proc = kernel32.OpenProcess(
            PROCESS_SET_QUOTA | PROCESS_TERMINATE | SYNCHRONIZE,
            False,
            pid,
        )
        if not h_proc:
            return False
        try:
            return bool(kernel32.AssignProcessToJobObject(self._handle, h_proc))
        finally:
            kernel32.CloseHandle(h_proc)

    def terminate_all(self, exit_code: int = 137) -> None:
        if sys.platform == "win32" and self._handle:
            kernel32.TerminateJobObject(self._handle, exit_code)

    def close(self) -> None:
        if sys.platform == "win32" and self._handle:
            kernel32.CloseHandle(self._handle)
            self._handle = None


def _drain_stream_bounded(
    stream: Any,
    max_bytes: int,
    sink: list[bytes],
    truncated_flag: list[bool],
    on_overflow: Any,
) -> None:
    total = 0
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            remaining = max_bytes - total
            if remaining > 0:
                if len(chunk) <= remaining:
                    sink.append(chunk)
                    total += len(chunk)
                else:
                    sink.append(chunk[:remaining])
                    total += remaining
                    truncated_flag[0] = True
                    on_overflow()
                    break
            else:
                truncated_flag[0] = True
                on_overflow()
                break
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def run_bounded_subprocess(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_sec: float = 30.0,
    memory_limit_mb: int = 1024,
    max_output_bytes: int = 1_048_576,
    env: Mapping[str, str] | None = None,
    scrub_sensitive_env: bool = False,
) -> SubprocessResult:
    """Execute a subprocess inside a Win32 Job Object (or POSIX process group)
    with hard timeout, memory cap, process-tree kill, and bounded stdout/stderr pipes.
    """
    proc_env = dict(env if env is not None else os.environ)
    if scrub_sensitive_env:
        for k in list(proc_env.keys()):
            ku = k.upper()
            if any(tok in ku for tok in ("TOKEN", "SECRET", "KEY", "PASSWORD", "CREDENTIAL")):
                proc_env.pop(k, None)

    creationflags = 0
    start_new_session = False
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_BREAKAWAY_FROM_JOB
    else:
        start_new_session = True

    job = _Win32JobGuard(memory_limit_mb=memory_limit_mb)
    t0 = time.perf_counter()
    timed_out = False
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_trunc = [False]
    err_trunc = [False]

    proc: subprocess.Popen[bytes] | None = None
    try:
        try:
            proc = subprocess.Popen(
                list(args),
                cwd=str(cwd) if cwd else None,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=proc_env,
                creationflags=creationflags,
                start_new_session=start_new_session,
            )
        except OSError:
            if sys.platform == "win32":
                # Fallback when parent job forbids CREATE_BREAKAWAY_FROM_JOB: nested jobs work natively on Win8+
                proc = subprocess.Popen(
                    list(args),
                    cwd=str(cwd) if cwd else None,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=proc_env,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                raise

        assigned = job.assign_pid(proc.pid)

        def _kill_tree() -> None:
            if assigned:
                job.terminate_all()
            if sys.platform == "win32":
                try:
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                except Exception:
                    pass
            else:
                try:
                    os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
                except (ProcessLookupError, PermissionError, OSError, AttributeError):
                    pass
            try:
                proc.kill()
            except Exception:
                pass

        t_out = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stdout, max_output_bytes, out_chunks, out_trunc, _kill_tree),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stderr, max_output_bytes, err_chunks, err_trunc, _kill_tree),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        elapsed = time.perf_counter() - t0
        rc = -9 if timed_out else (proc.returncode if proc.returncode is not None else -1)
        stdout_str = b"".join(out_chunks).decode("utf-8", errors="replace")
        stderr_str = b"".join(err_chunks).decode("utf-8", errors="replace")
        return SubprocessResult(
            returncode=rc,
            stdout=stdout_str,
            stderr=stderr_str,
            timed_out=timed_out,
            output_truncated=bool(out_trunc[0] or err_trunc[0]),
            elapsed_sec=elapsed,
        )
    finally:
        if sys.platform != "win32" and proc is not None:
            try:
                os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
            except (ProcessLookupError, PermissionError, OSError, AttributeError):
                pass
        job.terminate_all()
        job.close()
