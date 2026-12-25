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
import uuid


@dataclass(frozen=True)
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    output_truncated: bool
    elapsed_sec: float
    memory_limit_exceeded: bool = False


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


def _parse_proc_stat_pgrp(stat_text: str) -> int | None:
    """Extract process group ID (`pgrp`) from Linux `/proc/<pid>/stat` safely handling parens in `comm`."""
    rparen = stat_text.rfind(")")
    if rparen == -1:
        return None
    fields = stat_text[rparen + 1 :].split()
    if len(fields) < 3:
        return None
    try:
        return int(fields[2])
    except ValueError:
        return None


def _parse_proc_status_vmrss_bytes(status_text: str) -> int:
    """Extract physical resident memory (`VmRSS`) in bytes from Linux `/proc/<pid>/status`."""
    for line in status_text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    val = int(parts[1])
                except ValueError:
                    return 0
                unit = parts[2].lower() if len(parts) >= 3 else "kb"
                if unit == "kb":
                    return val * 1024
                if unit == "mb":
                    return val * 1024 * 1024
                if unit == "gb":
                    return val * 1024 * 1024 * 1024
                return val
    return 0


def _read_pgid_rss_bytes(target_pgid: int, proc_root: Path = Path("/proc")) -> int:
    """Sum physical `VmRSS` across all processes belonging to POSIX process group `target_pgid`."""
    total_bytes = 0
    try:
        with os.scandir(proc_root) as entries:
            for entry in entries:
                if not entry.name.isdigit():
                    continue
                pid_val = int(entry.name)
                try:
                    p_dir = Path(entry.path)
                    if pid_val != target_pgid:
                        stat_txt = (p_dir / "stat").read_text(encoding="utf-8", errors="ignore")
                        if _parse_proc_stat_pgrp(stat_txt) != target_pgid:
                            continue
                    status_txt = (p_dir / "status").read_text(encoding="utf-8", errors="ignore")
                    total_bytes += _parse_proc_status_vmrss_bytes(status_txt)
                except OSError:
                    continue
    except OSError:
        return 0
    return total_bytes


def _try_attach_cgroup_v2_memory_limit(
    pid: int,
    memory_limit_mb: int,
    *,
    proc_self_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> Path | None:
    """Best-effort attach `pid` to a dedicated leaf cgroup v2 with `memory.max` when delegated."""
    if memory_limit_mb <= 0 or not proc_self_cgroup.is_file() or not cgroup_root.is_dir():
        return None
    rel_path = ""
    try:
        for line in proc_self_cgroup.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("0::"):
                rel_path = line[3:].strip()
                break
    except OSError:
        return None

    parent_dir = cgroup_root / rel_path.lstrip("/") if rel_path else cgroup_root
    if not parent_dir.is_dir():
        parent_dir = cgroup_root

    try:
        controllers = (parent_dir / "cgroup.controllers").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    if "memory" not in controllers.split():
        return None

    leaf = parent_dir / f"mbcorpus_job_{pid}_{uuid.uuid4().hex[:8]}"
    created = False
    try:
        leaf.mkdir(exist_ok=False)
        created = True
        mem_max = leaf / "memory.max"
        procs_file = leaf / "cgroup.procs"
        if not mem_max.is_file() or not procs_file.is_file():
            leaf.rmdir()
            return None
        mem_max.write_text(f"{int(memory_limit_mb) * 1024 * 1024}\n", encoding="utf-8")
        procs_file.write_text(f"{pid}\n", encoding="utf-8")
        return leaf
    except OSError:
        if created:
            try:
                leaf.rmdir()
            except OSError:
                pass
        return None


def _cgroup_v2_oom_killed(cg_dir: Path | None) -> bool:
    """Return True if Linux cgroup v2 `memory.events` recorded an `oom_kill` event."""
    if cg_dir is None:
        return False
    events_file = cg_dir / "memory.events"
    try:
        for line in events_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "oom_kill":
                try:
                    return int(parts[1]) > 0
                except ValueError:
                    return False
    except OSError:
        return False
    return False


def _cleanup_cgroup_v2_dir(cg_dir: Path | None) -> None:
    if cg_dir is None:
        return
    try:
        cg_dir.rmdir()
    except OSError:
        pass


def _monitor_linux_pgid_rss(
    pgid: int,
    limit_bytes: int,
    stop_event: threading.Event,
    oom_flag: list[bool],
    on_oom: Any,
    *,
    proc_root: Path = Path("/proc"),
    poll_interval_sec: float = 0.05,
    is_alive: Any | None = None,
) -> None:
    """Watchdog enforcing physical `VmRSS` cap across a POSIX PGID without breaking V8 virtual memory."""
    while not stop_event.is_set():
        if is_alive is not None and not is_alive():
            break
        rss = _read_pgid_rss_bytes(pgid, proc_root=proc_root)
        if rss > limit_bytes:
            if stop_event.is_set() or (is_alive is not None and not is_alive()):
                break
            oom_flag[0] = True
            on_oom()
            break
        if stop_event.wait(poll_interval_sec):
            break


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
    oom_exceeded = [False]
    rss_stop = threading.Event()
    t_rss: threading.Thread | None = None
    cgroup_dir: Path | None = None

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
                        check=False,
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

        if sys.platform != "win32" and memory_limit_mb > 0:
            cgroup_dir = _try_attach_cgroup_v2_memory_limit(proc.pid, memory_limit_mb)
            if Path("/proc").is_dir():
                t_rss = threading.Thread(
                    target=_monitor_linux_pgid_rss,
                    args=(
                        proc.pid,
                        int(memory_limit_mb) * 1024 * 1024,
                        rss_stop,
                        oom_exceeded,
                        _kill_tree,
                    ),
                    kwargs={"is_alive": lambda: proc.poll() is None},
                    daemon=True,
                )
                t_rss.start()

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

        rss_stop.set()
        if t_rss is not None:
            t_rss.join(timeout=1.0)
        if not oom_exceeded[0] and _cgroup_v2_oom_killed(cgroup_dir):
            oom_exceeded[0] = True
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        elapsed = time.perf_counter() - t0
        rc = (
            -9
            if (timed_out or oom_exceeded[0])
            else (proc.returncode if proc.returncode is not None else -1)
        )
        stdout_str = b"".join(out_chunks).decode("utf-8", errors="replace")
        stderr_str = b"".join(err_chunks).decode("utf-8", errors="replace")
        return SubprocessResult(
            returncode=rc,
            stdout=stdout_str,
            stderr=stderr_str,
            timed_out=timed_out,
            output_truncated=bool(out_trunc[0] or err_trunc[0]),
            elapsed_sec=elapsed,
            memory_limit_exceeded=bool(oom_exceeded[0]),
        )
    finally:
        rss_stop.set()
        if t_rss is not None and t_rss.is_alive():
            t_rss.join(timeout=1.0)
        if sys.platform != "win32" and proc is not None:
            try:
                os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
            except (ProcessLookupError, PermissionError, OSError, AttributeError):
                pass
        _cleanup_cgroup_v2_dir(cgroup_dir)
        job.terminate_all()
        job.close()
