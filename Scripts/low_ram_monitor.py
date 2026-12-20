"""Lightweight process-tree and physical-memory guard for Low RAM stages.

The module depends only on the standard library and psutil (imported lazily by
the real telemetry/cleanup code). It never imports torch, model loaders, or
project modules that load weights.

All report memory values and all internal calculations use bytes. Configuration
uses MiB where 1 MiB = 1024 * 1024 bytes. Durations are seconds.
"""

from __future__ import annotations

import contextlib
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

MIB = 1024 * 1024
DEFAULT_RESERVE_MIB = 768
DEFAULT_TREE_LIMIT_MIB = 4608
DEFAULT_POLL_SECONDS = 0.25
SCHEMA_VERSION = 1

REASON_RESERVE = "reserve_below_minimum"
REASON_PRIVATE_LIMIT = "private_limit_exceeded"
REASON_RSS_LIMIT = "rss_limit_exceeded"
REASON_TELEMETRY = "telemetry_unavailable"
REASON_TIMEOUT = "timeout"
REASON_CANCELLED = "cancelled"
REASON_LAUNCH_FAILED = "launch_failed"


class TelemetryUnavailable(RuntimeError):
    """Mandatory or optional telemetry could not be read reliably."""


class LowRamError(RuntimeError):
    """Base error carrying the machine-readable reason and report snapshot."""

    def __init__(self, reason, diagnosis, report):
        super().__init__(diagnosis or reason)
        self.reason = reason
        self.diagnosis = diagnosis
        self.report = report


class LowRamRefusal(LowRamError):
    """The monitored process was refused before it was started."""


def _normalize_platform(value):
    value = sys.platform if value is None else str(value)
    lowered = value.lower()
    if lowered.startswith("win"):
        return "win32"
    if lowered.startswith("linux"):
        return "linux"
    raise ValueError(f"Low RAM monitor supports only Windows and Linux, not {value!r}")


def _valid_bytes(value, name, *, optional=False):
    if value is None and optional:
        return None
    if type(value) is not int or value < 0:
        raise TelemetryUnavailable(f"{name} telemetry returned invalid value: {value!r}")
    return value


def _metric_values(platform, memory_info, full_info=None):
    """Separate private and RSS metrics for one process (fixture-testable)."""
    if platform == "win32":
        rss = _valid_bytes(getattr(memory_info, "rss", None), "RSS")
        private = _valid_bytes(getattr(memory_info, "private", None), "private")
        return {"rss_bytes": rss, "private_bytes": private}
    if platform == "linux":
        rss = _valid_bytes(getattr(memory_info, "rss", None), "RSS")
        private = None
        if full_info is not None:
            candidate = getattr(full_info, "uss", None)
            if candidate is not None:
                private = _valid_bytes(candidate, "USS")
        return {"rss_bytes": rss, "private_bytes": private}
    raise ValueError(f"Unsupported telemetry platform: {platform}")


def _import_psutil():
    try:
        import psutil
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise TelemetryUnavailable("psutil is required for Low RAM telemetry") from exc
    return psutil


class PsutilTelemetry:
    """Real telemetry for Windows and Linux.

    Windows: available physical memory; tree RSS is working set, tree private
    is private commit bytes (`memory_info().private`). Both are mandatory.
    Linux: available memory (`MemAvailable` when psutil exposes it); tree RSS
    is summed RSS, tree private is summed USS when `memory_full_info()` is
    readable and is optional otherwise.
    """

    def __init__(self, platform):
        self.platform = platform
        self._known = {}

    def available_bytes(self):
        psutil = _import_psutil()
        try:
            value = getattr(psutil.virtual_memory(), "available", None)
        except Exception as exc:
            raise TelemetryUnavailable(f"available physical memory probe failed: {exc}") from exc
        return _valid_bytes(value, "available physical memory")

    def tree_sample(self, root_pid):
        psutil = _import_psutil()
        try:
            root = psutil.Process(root_pid)
            if not root.is_running():
                return None
            current = [root]
            try:
                current.extend(root.children(recursive=True))
            except psutil.NoSuchProcess:
                return None
        except psutil.NoSuchProcess:
            return None
        except psutil.Error as exc:
            raise TelemetryUnavailable(f"cannot inspect process tree {root_pid}: {exc}") from exc

        alive = {}
        for process in [*self._known.values(), *current]:
            try:
                if not process.is_running():
                    continue
                if process.status() == psutil.STATUS_ZOMBIE:
                    continue
                alive[process.pid] = process
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
            except psutil.Error as exc:
                raise TelemetryUnavailable(f"process tree inspection failed: {exc}") from exc
        if not alive:
            return None
        self._known = alive

        rss = 0
        private = 0
        private_complete = True
        seen = 0
        for process in alive.values():
            try:
                info = process.memory_info()
                full = None
                if self.platform == "linux":
                    try:
                        full = process.memory_full_info()
                    except psutil.NoSuchProcess:
                        continue
                    except psutil.ZombieProcess:
                        continue
                    except (psutil.AccessDenied, AttributeError):
                        full = None
                values = _metric_values(self.platform, info, full)
            except TelemetryUnavailable:
                raise
            except psutil.NoSuchProcess:
                continue
            except psutil.ZombieProcess:
                continue
            except psutil.Error as exc:
                raise TelemetryUnavailable(
                    f"memory telemetry failed for pid {process.pid}: {exc}"
                ) from exc
            rss += values["rss_bytes"]
            seen += 1
            if values["private_bytes"] is None:
                private_complete = False
            elif private_complete:
                private += values["private_bytes"]
        if not seen:
            return None
        return {
            "rss_bytes": rss,
            "private_bytes": private if private_complete else None,
        }

    def terminate_tracked(self):
        """Kill descendants seen during earlier samples, including reparented ones."""
        psutil = _import_psutil()
        victims = []
        for process in list(self._known.values()):
            try:
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    process.kill()
                    victims.append(process)
            except psutil.Error:
                continue
        if victims:
            psutil.wait_procs(victims, timeout=2)
        self._known = {}


@dataclass(frozen=True)
class LowRamLimits:
    """Operator limits. Configuration is in MiB; one MiB is 1 048 576 bytes."""

    reserve_mib: int = DEFAULT_RESERVE_MIB
    tree_limit_mib: int = DEFAULT_TREE_LIMIT_MIB
    poll_seconds: float = DEFAULT_POLL_SECONDS
    tree_metric: str | None = None

    def __post_init__(self):
        if type(self.reserve_mib) is not int or self.reserve_mib < 0:
            raise ValueError("reserve_mib must be a non-negative integer")
        if type(self.tree_limit_mib) is not int or self.tree_limit_mib <= 0:
            raise ValueError("tree_limit_mib must be a positive integer")
        if (
            isinstance(self.poll_seconds, bool)
            or not isinstance(self.poll_seconds, (int, float))
            or not math.isfinite(self.poll_seconds)
            or self.poll_seconds <= 0
        ):
            raise ValueError("poll_seconds must be a positive finite number")
        if self.tree_metric not in (None, "private", "rss"):
            raise ValueError("tree_metric must be None, 'private', or 'rss'")

    @property
    def reserve_bytes(self):
        return self.reserve_mib * MIB

    @property
    def tree_limit_bytes(self):
        return self.tree_limit_mib * MIB


class _WindowsJob:
    """Windows Job Object with kill-on-close and whole-job termination."""

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        longlong = ctypes.c_longlong
        size_t = ctypes.c_size_t

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", longlong),
                ("PerJobUserTimeLimit", longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", size_t),
                ("MaximumWorkingSetSize", size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimitInformation),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", size_t),
                ("JobMemoryLimit", size_t),
                ("PeakProcessMemoryUsed", size_t),
                ("PeakJobMemoryUsed", size_t),
            ]

        self._extended = ExtendedLimitInformation
        k32 = self._kernel32
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
        ]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        self.handle = None

    def open(self):
        ctypes = self._ctypes
        handle = self._kernel32.CreateJobObjectW(None, None)
        if not handle:
            return False
        info = self._extended()
        info.BasicLimitInformation.LimitFlags = self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = self._kernel32.SetInformationJobObject(
            handle,
            self.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            self._kernel32.CloseHandle(handle)
            return False
        self.handle = handle
        return True

    def assign(self, pid):
        if not self.handle:
            return False
        handle = self._kernel32.OpenProcess(
            self.PROCESS_SET_QUOTA | self.PROCESS_TERMINATE, False, pid
        )
        if not handle:
            return False
        try:
            return bool(self._kernel32.AssignProcessToJobObject(self.handle, handle))
        finally:
            self._kernel32.CloseHandle(handle)

    def terminate(self, code=1):
        if self.handle:
            self._kernel32.TerminateJobObject(self.handle, code)

    def close(self):
        if self.handle:
            handle, self.handle = self.handle, None
            self._kernel32.CloseHandle(handle)


class _TreeContainment:
    """OS-level ownership of the spawned process tree with a psutil fallback."""

    def __init__(self):
        self.root_pid = None
        self.pgid = None
        self.job = None
        self.mode = "process_tree"

    def popen_kwargs(self):
        if os.name == "nt":
            try:
                job = _WindowsJob()
                if job.open():
                    self.job = job
            except Exception:
                self.job = None
        if os.name == "posix":
            return {"start_new_session": True}
        return {}

    def attach(self, process):
        self.root_pid = process.pid
        if self.job is not None:
            if self.job.assign(process.pid):
                self.mode = "windows_job"
                return
            self.job.close()
            self.job = None
        if os.name == "posix":
            self.pgid = process.pid
            self.mode = "posix_process_group"

    def terminate(self, *, include_root=True):
        if self.job is not None:
            self.job.terminate(1)
        if self.pgid is not None:
            try:
                os.killpg(self.pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        self._kill_psutil_tree(include_root=include_root)

    def cleanup(self):
        # The root may already have exited normally; remove anything it left.
        if self.job is not None:
            self.job.terminate(0)
        if self.pgid is not None:
            try:
                os.killpg(self.pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        self._kill_psutil_tree(include_root=False)

    def release(self):
        if self.job is not None:
            try:
                self.job.terminate(0)
            finally:
                self.job.close()
                self.job = None

    def _kill_psutil_tree(self, *, include_root):
        if not self.root_pid:
            return
        try:
            import psutil
        except ImportError:
            return
        processes = []
        root = None
        try:
            root = psutil.Process(self.root_pid)
            processes.extend(root.children(recursive=True))
        except psutil.Error:
            root = None
        if include_root and root is not None:
            try:
                if root.is_running():
                    processes.append(root)
            except psutil.Error:
                pass
        victims = []
        for process in processes:
            try:
                process.kill()
                victims.append(process)
            except psutil.Error:
                continue
        if victims:
            try:
                psutil.wait_procs(victims, timeout=2)
            except psutil.Error:
                pass


class ProcessHandle:
    """Handle for a single monitored process tree."""

    def __init__(self, monitor, process):
        self._monitor = monitor
        self._process = process

    @property
    def pid(self):
        return self._process.pid

    @property
    def returncode(self):
        return self._process.returncode

    def poll(self):
        return self._process.poll()

    def stop(self, reason="cancelled", diagnosis=""):
        """Ask the monitor to kill this tree; the first recorded reason wins."""
        return self._monitor._request_stop(reason, diagnosis or f"Stopped by caller: {reason}")

    def wait(self, timeout=None, cancel=None):
        """Wait for exit. Timeout/cancel stop only this monitored tree."""
        return self._monitor._wait(self._process, timeout=timeout, cancel=cancel)


def _cancelled(cancel):
    if cancel is None:
        return False
    if hasattr(cancel, "is_set"):
        return bool(cancel.is_set())
    if callable(cancel):
        return bool(cancel())
    return bool(cancel)


def _max_optional(current, value):
    if value is None:
        return current
    if current is None or value > current:
        return value
    return current


def _min_optional(current, value):
    if value is None:
        return current
    if current is None or value < current:
        return value
    return current


def _empty_stats():
    return {
        "elapsed_seconds": 0.0,
        "samples": 0,
        "peak_private_bytes": None,
        "peak_rss_bytes": None,
        "min_available_bytes": None,
    }


class LowRamMonitor:
    """Observe one child process tree, enforce memory limits, and report phases."""

    def __init__(self, limits=None, *, platform=None, telemetry=None, clock=time.perf_counter):
        self.limits = limits if limits is not None else LowRamLimits()
        if not isinstance(self.limits, LowRamLimits):
            raise TypeError("limits must be LowRamLimits")
        self.platform = _normalize_platform(platform)
        self.limit_metric = self.limits.tree_metric or (
            "private" if self.platform == "win32" else "rss"
        )
        self.telemetry = telemetry if telemetry is not None else PsutilTelemetry(self.platform)
        self._clock = clock
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._process = None
        self._thread = None
        self._containment = None
        self._attempted = False
        self._started = False
        self._finished = False
        self._status = "idle"
        self._stop_reason = None
        self._stop_diagnosis = None
        self._diagnosis = None
        self._returncode = None
        self._pid = None
        self._samples = 0
        self._started_at = None
        self._ended_at = None
        self._preflight = None
        self._preflight_failure = None
        self._phase_stack = []
        self._current_phase = None
        self._phase_started = None
        self._phase_open = False
        self._phases = {}
        self._overall = _empty_stats()
        self._models = {}

    # ---- telemetry/report helpers -------------------------------------
    def _telemetry_info(self):
        if self.platform == "win32":
            return {
                "platform": "win32",
                "available_source": "psutil.virtual_memory().available (physical memory available)",
                "tree_limit_metric": self.limit_metric,
                "private_source": "psutil memory_info().private (private commit bytes, mandatory)",
                "rss_source": "psutil memory_info().rss (working set, mandatory)",
            }
        return {
            "platform": "linux",
            "available_source": "psutil.virtual_memory().available (MemAvailable when exposed)",
            "tree_limit_metric": self.limit_metric,
            "private_source": "psutil memory_full_info().uss (optional; may be unavailable)",
            "rss_source": "psutil memory_info().rss (summed RSS, mandatory)",
        }

    def _ensure_phase(self, name):
        if name not in self._phases:
            self._phases[name] = _empty_stats()
        return self._phases[name]

    def _close_phase_duration(self, now):
        if self._phase_open and self._current_phase is not None:
            entry = self._ensure_phase(self._current_phase)
            elapsed = max(0.0, now - self._phase_started)
            entry["elapsed_seconds"] += elapsed
        self._phase_started = now

    def _apply_sample(self, stats, available, rss, private):
        stats["samples"] += 1
        stats["peak_private_bytes"] = _max_optional(stats["peak_private_bytes"], private)
        stats["peak_rss_bytes"] = _max_optional(stats["peak_rss_bytes"], rss)
        stats["min_available_bytes"] = _min_optional(stats["min_available_bytes"], available)

    # ---- preflight -----------------------------------------------------
    def preflight(self):
        """Check mandatory telemetry and the reserve without starting a child."""
        with self._lock:
            if self._started:
                raise RuntimeError("cannot run preflight after a process was started")
            self._preflight = None
            self._preflight_failure = None
            if not self._attempted:
                self._status = "idle"
                self._stop_reason = None
                self._stop_diagnosis = None
                self._diagnosis = None
        reason = None
        diagnosis = None
        available = None
        try:
            available = _valid_bytes(
                self.telemetry.available_bytes(), "available physical memory"
            )
        except TelemetryUnavailable as exc:
            reason = REASON_TELEMETRY
            diagnosis = str(exc)
        except Exception as exc:
            reason = REASON_TELEMETRY
            diagnosis = f"available physical memory probe failed: {exc}"
        if reason is None:
            reserve_bytes = self.limits.reserve_bytes
            if available < reserve_bytes:
                reason = REASON_RESERVE
                diagnosis = (
                    f"Available physical memory {available} bytes is below reserve "
                    f"{reserve_bytes} bytes ({self.limits.reserve_mib} MiB)"
                )
        preflight = {
            "ok": reason is None,
            "available_bytes": available,
            "reserve_bytes": self.limits.reserve_bytes,
            "tree_limit_bytes": self.limits.tree_limit_bytes,
            "tree_metric": self.limit_metric,
        }
        with self._lock:
            self._preflight = preflight
            if reason is not None:
                self._preflight_failure = (reason, diagnosis)
                self._status = "refused"
                self._stop_reason = reason
                self._stop_diagnosis = diagnosis
        if reason is not None:
            raise LowRamRefusal(reason, diagnosis, self.report())
        return dict(preflight)

    # ---- phase/model accounting ---------------------------------------
    @contextlib.contextmanager
    def phase(self, name):
        """Switch the phase attributed to subsequent samples and elapsed time."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("phase name must be a non-empty string")
        self._enter_phase(name)
        try:
            yield
        finally:
            self._leave_phase()

    def set_phase(self, name):
        """Switch the current phase persistently, e.g. from child progress markers."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("phase name must be a non-empty string")
        decision = None
        with self._lock:
            if not self._started or self._finished or self._current_phase is None:
                raise RuntimeError("set_phase requires an active monitored process")
            if self._ended_at is None:
                decision = self._sample_locked()
            now = self._clock()
            self._close_phase_duration(now)
            self._phase_stack.clear()
            self._current_phase = name
            self._ensure_phase(name)
            self._phase_started = now
            self._phase_open = True
        if decision:
            self._request_stop(*decision)

    def _enter_phase(self, name):
        decision = None
        now = None
        with self._lock:
            if not self._started or self._finished or self._current_phase is None:
                raise RuntimeError("phase context requires an active monitored process")
            if self._ended_at is None:
                decision = self._sample_locked()
            now = self._clock()
            self._close_phase_duration(now)
            self._phase_stack.append(self._current_phase)
            self._current_phase = name
            self._ensure_phase(name)
            self._phase_started = now
        if decision:
            self._request_stop(*decision)

    def _leave_phase(self):
        decision = None
        with self._lock:
            if self._current_phase is None:
                return
            if self._finished or not self._phase_open:
                if self._phase_stack:
                    self._current_phase = self._phase_stack.pop()
                return
            if self._ended_at is None:
                decision = self._sample_locked()
            now = self._clock()
            self._close_phase_duration(now)
            self._current_phase = self._phase_stack.pop() if self._phase_stack else self._current_phase
            self._ensure_phase(self._current_phase)
            self._phase_started = now
        if decision:
            self._request_stop(*decision)

    def record_load(self, model):
        """Record one model load for the report; no measurement is implied."""
        self._record_model_event(model, "loads", 1)

    def record_call(self, model, count=1):
        """Record inference/model calls for the report."""
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        self._record_model_event(model, "calls", count)

    def _record_model_event(self, model, field, count):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model name must be a non-empty string")
        with self._lock:
            if self._finished:
                raise RuntimeError("monitor is already finalized")
            entry = self._models.setdefault(model, {"loads": 0, "calls": 0})
            entry[field] += count

    # ---- sampling/stops ------------------------------------------------
    def _sample_locked(self):
        process = self._process
        if process is None or self._finished or self._ended_at is not None:
            return None
        if process.poll() is not None:
            self._ended_at = self._ended_at if self._ended_at is not None else self._clock()
            return None
        try:
            available = _valid_bytes(
                self.telemetry.available_bytes(), "available physical memory"
            )
            sample = self.telemetry.tree_sample(process.pid)
            if sample is None:
                self._ended_at = self._ended_at if self._ended_at is not None else self._clock()
                return None
            if not isinstance(sample, dict):
                raise TelemetryUnavailable("tree telemetry returned no sample mapping")
            rss = _valid_bytes(sample.get("rss_bytes"), "RSS")
            private = _valid_bytes(
                sample.get("private_bytes"), "private", optional=True
            )
            if self.platform == "win32" and private is None:
                raise TelemetryUnavailable("Windows private tree metric is unavailable")
            if self.limit_metric == "private" and private is None:
                raise TelemetryUnavailable("configured private tree metric is unavailable")
        except TelemetryUnavailable as exc:
            if process.poll() is not None:
                self._ended_at = self._ended_at if self._ended_at is not None else self._clock()
                return None
            return (REASON_TELEMETRY, str(exc))
        except Exception as exc:
            if process.poll() is not None:
                self._ended_at = self._ended_at if self._ended_at is not None else self._clock()
                return None
            return (REASON_TELEMETRY, f"memory telemetry failed: {exc}")

        self._samples += 1
        self._apply_sample(self._overall, available, rss, private)
        entry = self._ensure_phase(self._current_phase)
        self._apply_sample(entry, available, rss, private)

        if self.limit_metric == "private":
            metric_value = private
            reason = REASON_PRIVATE_LIMIT
        else:
            metric_value = rss
            reason = REASON_RSS_LIMIT
        limit = self.limits.tree_limit_bytes
        if metric_value > limit:
            diagnosis = (
                f"Tree {self.limit_metric} memory {metric_value} bytes exceeds limit "
                f"{limit} bytes ({self.limits.tree_limit_mib} MiB)"
            )
            return (reason, diagnosis)
        if available < self.limits.reserve_bytes:
            diagnosis = (
                f"Available physical memory {available} bytes is below reserve "
                f"{self.limits.reserve_bytes} bytes ({self.limits.reserve_mib} MiB)"
            )
            return (REASON_RESERVE, diagnosis)
        return None

    def _sample_once(self):
        decision = None
        with self._lock:
            if self._finished or self._ended_at is not None or self._stop_reason:
                return None
            decision = self._sample_locked()
        if decision:
            self._request_stop(*decision)
        return decision

    def _request_stop(self, reason, diagnosis):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("stop reason must be a non-empty string")
        stop_now = False
        with self._lock:
            if self._finished or self._stop_reason is not None:
                return False
            process = self._process
            if process is not None and process.poll() is not None:
                if self._ended_at is None:
                    self._ended_at = self._clock()
                return False
            self._stop_reason = reason
            self._stop_diagnosis = diagnosis or reason
            self._status = "stopped"
            stop_now = True
            self._wake.set()
        if stop_now:
            self._terminate_tree()
        return stop_now

    def _terminate_tree(self):
        containment = self._containment
        if containment is not None:
            containment.terminate()
        terminate = getattr(self.telemetry, "terminate_tracked", None)
        if callable(terminate):
            try:
                terminate()
            except Exception:
                pass

    def _monitor_loop(self):
        while True:
            with self._lock:
                if (
                    self._finished
                    or self._stop_reason
                    or self._ended_at is not None
                    or self._process is None
                ):
                    break
                process = self._process
            if process.poll() is not None:
                with self._lock:
                    if self._ended_at is None:
                        self._ended_at = self._clock()
                break
            if self._wake.wait(self.limits.poll_seconds):
                continue
            decision = None
            with self._lock:
                if self._finished or self._ended_at is not None or self._stop_reason:
                    break
                decision = self._sample_locked()
            if decision:
                self._request_stop(*decision)
                break

    # ---- lifecycle -----------------------------------------------------
    def start(
        self,
        argv,
        *,
        phase="run",
        cwd=None,
        env=None,
        stdin=subprocess.DEVNULL,
        stdout=None,
        stderr=None,
    ):
        """Validate reserve/telemetry, then launch one monitored process tree."""
        if isinstance(argv, (str, bytes)) or not argv:
            raise ValueError("argv must be a non-empty sequence of arguments")
        argv = list(argv)
        if not all(isinstance(item, str) for item in argv):
            raise ValueError("argv items must be strings")
        if not isinstance(phase, str) or not phase.strip():
            raise ValueError("phase must be a non-empty string")
        with self._lock:
            if self._attempted or self._started:
                raise RuntimeError("LowRamMonitor can monitor only one process tree")
        try:
            self.preflight()
        except LowRamRefusal:
            with self._lock:
                self._attempted = True
            raise

        containment = _TreeContainment()
        kwargs = {
            "cwd": cwd,
            "env": env,
            "stdin": stdin,
            "stdout": stdout,
            "stderr": stderr,
            **containment.popen_kwargs(),
        }
        with self._lock:
            self._attempted = True
        try:
            process = subprocess.Popen(argv, **kwargs)
        except OSError as exc:
            containment.release()
            with self._lock:
                self._started = False
                self._finished = True
                self._status = "failed"
                self._stop_reason = REASON_LAUNCH_FAILED
                self._diagnosis = f"Failed to launch monitored process: {exc}"
            raise
        containment.attach(process)
        with self._lock:
            self._containment = containment
            self._process = process
            self._pid = process.pid
            self._started = True
            self._finished = False
            self._status = "running"
            self._started_at = self._clock()
            self._phase_started = self._started_at
            self._current_phase = phase
            self._phase_open = True
            self._ensure_phase(phase)
            self._stop_reason = None
            self._stop_diagnosis = None
            self._diagnosis = None
        # Take an immediate sample so a stage that dies instantly still has
        # preflight telemetry and any first-sample violation recorded.
        self._sample_once()
        thread = threading.Thread(
            target=self._monitor_loop, name="low-ram-monitor", daemon=True
        )
        self._thread = thread
        thread.start()
        return ProcessHandle(self, process)

    def _wait(self, process, *, timeout=None, cancel=None):
        deadline = None
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0:
                raise ValueError("timeout must be a non-negative number or None")
            deadline = self._clock() + float(timeout)
        slice_seconds = min(max(self.limits.poll_seconds, 0.01), 0.05)
        try:
            while True:
                code = process.poll()
                if code is not None:
                    break
                if _cancelled(cancel):
                    self._request_stop(REASON_CANCELLED, "Cancelled by caller")
                    deadline = None
                elif deadline is not None and self._clock() >= deadline:
                    self._request_stop(
                        REASON_TIMEOUT,
                        f"Monitored process exceeded timeout of {timeout:g} seconds",
                    )
                    deadline = None
                try:
                    process.wait(timeout=slice_seconds)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                self._request_stop(REASON_CANCELLED, "Monitoring wait aborted")
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                    except OSError:
                        pass
                    process.wait(timeout=5)
            code = self._finalize(process)
        return code

    def _finalize(self, process):
        with self._lock:
            if self._finished:
                return self._returncode if self._returncode is not None else process.returncode
            if self._ended_at is None:
                self._ended_at = self._clock()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)
        containment = self._containment
        if containment is not None:
            try:
                containment.cleanup()
            finally:
                containment.release()
        terminate = getattr(self.telemetry, "terminate_tracked", None)
        if callable(terminate):
            try:
                terminate()
            except Exception:
                pass
        with self._lock:
            if self._finished:
                return self._returncode if self._returncode is not None else process.returncode
            end = self._ended_at if self._ended_at is not None else self._clock()
            if self._phase_open:
                self._close_phase_duration(end)
                self._phase_open = False
            self._returncode = process.returncode
            self._finished = True
            if self._stop_reason is not None:
                self._status = "stopped"
            else:
                self._status = "completed"
            return self._returncode

    def close(self):
        with self._lock:
            process = self._process
            finished = self._finished
        if process is None:
            return
        if not finished and process.poll() is None:
            self._request_stop(REASON_CANCELLED, "Monitor closed before process exit")
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except OSError:
                    pass
                process.wait(timeout=5)
        self._finalize(process)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def run(
        self,
        argv,
        *,
        phase="run",
        timeout=None,
        cancel=None,
        cwd=None,
        env=None,
        stdin=subprocess.DEVNULL,
        stdout=None,
        stderr=None,
    ):
        """Launch, wait, clean the whole tree, and return the phase report."""
        handle = self.start(
            argv,
            phase=phase,
            cwd=cwd,
            env=env,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        handle.wait(timeout=timeout, cancel=cancel)
        return self.report()

    # ---- report --------------------------------------------------------
    def report(self):
        with self._lock:
            now = self._clock()
            phases = []
            for name, stats in self._phases.items():
                elapsed = stats["elapsed_seconds"]
                if (
                    name == self._current_phase
                    and self._phase_open
                    and not self._finished
                    and self._phase_started is not None
                ):
                    elapsed += max(0.0, now - self._phase_started)
                phases.append(
                    {
                        "name": name,
                        "elapsed_seconds": elapsed,
                        "samples": stats["samples"],
                        "peak_private_bytes": stats["peak_private_bytes"],
                        "peak_rss_bytes": stats["peak_rss_bytes"],
                        "min_available_bytes": stats["min_available_bytes"],
                    }
                )
            if self._started:
                end = self._ended_at if self._finished and self._ended_at is not None else now
                overall_elapsed = max(0.0, end - self._started_at)
            else:
                overall_elapsed = 0.0
            overall = dict(self._overall)
            overall["elapsed_seconds"] = overall_elapsed
            diagnosis = self._stop_diagnosis or self._diagnosis
            report = {
                "schema_version": SCHEMA_VERSION,
                "platform": self.platform,
                "units": {
                    "memory": "bytes",
                    "configuration": "MiB (1024 * 1024 bytes)",
                    "duration": "seconds",
                },
                "limits": {
                    "reserve_mib": self.limits.reserve_mib,
                    "tree_limit_mib": self.limits.tree_limit_mib,
                    "reserve_bytes": self.limits.reserve_bytes,
                    "tree_limit_bytes": self.limits.tree_limit_bytes,
                    "poll_seconds": self.limits.poll_seconds,
                    "tree_metric": self.limit_metric,
                },
                "telemetry": self._telemetry_info(),
                "status": self._status,
                "stop_reason": self._stop_reason,
                "diagnosis": diagnosis,
                "started": self._started,
                "pid": self._pid,
                "returncode": self._returncode if self._finished else None,
                "samples": self._samples,
                "preflight": dict(self._preflight) if self._preflight is not None else None,
                "overall": overall,
                "phases": phases,
                "models": {
                    name: {"loads": entry["loads"], "calls": entry["calls"]}
                    for name, entry in self._models.items()
                },
                "containment": self._containment.mode if self._containment is not None else None,
            }
            return report
