"""Private subprocess entry point for one durable optimizer attempt."""

from contextlib import closing, contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys
from tempfile import TemporaryFile
from threading import Timer
import time

from manager import optimizer_data
from manager.locking import locked
from manager.optimizer_contract import canonical, digest

from .artifact_store import ArtifactStore, atomic_write, sha256
from .workflow_api import normalized_image


def _windows_job():
    """Keep nested SAM processes in the worker's kill-on-close job."""
    import ctypes
    from ctypes import wintypes as w

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
            ("flags", w.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("active_process_limit", w.DWORD),
            ("affinity", ctypes.c_size_t), ("priority_class", w.DWORD), ("scheduling_class", w.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.CloseHandle.argtypes = [w.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(error)
    # Keep the non-inheritable handle open until process exit.


def _watchdog(deadline):
    if os.name == "nt":
        _windows_job()
        expire = lambda: os._exit(124)
    else:
        if os.getpgrp() != os.getpid():
            raise RuntimeError("Optimizer worker must have its own process group")
        expire = lambda: os.killpg(os.getpgrp(), signal.SIGKILL)
    timer = Timer(max(0, deadline - time.monotonic()), expire)
    timer.daemon = True
    timer.start()
    return timer


def _execute(request, request_digest=None):
    preview = request_digest is None
    settings = dict(request["settings"])
    dataset_root = Path(settings.pop("dataset_root")).resolve(strict=True)
    store_path = Path(settings.pop("store_path")).resolve()
    mode = settings.pop("mode")
    access = optimizer_data.AccessContext("queue", request["split_id"], request["run"])
    expected = {frame["id"]: frame["image_sha256"] for frame in request["frames"]}
    catalog = Path(request["catalog"])
    with TemporaryFile() as images:
        offsets = {}

        def load_image(name):
            if name not in expected:
                raise optimizer_data.AccessDenied("Кадр отсутствует в зафиксированной выдаче")
            path = (dataset_root / name).resolve(strict=True)
            if (not path.is_relative_to(dataset_root) or path.is_relative_to(store_path)
                    or path.relative_to(dataset_root).as_posix() != name):
                raise optimizer_data.AccessDenied("Кадр недоступен")
            raw = path.read_bytes()
            if sha256(raw) != expected[name]:
                raise optimizer_data.AccessDenied("Байты кадра отличаются от зафиксированного снимка")
            offsets[name] = (images.tell(), len(raw))
            images.write(raw)
            return raw

        with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            if not preview:
                row = db.execute(
                    "SELECT request_digest FROM optimizer_dispatches WHERE attempt=? AND run=? AND state='active'",
                    (request["attempt"], request["run"]),
                ).fetchone()
                if row is None or row["request_digest"] != request_digest:
                    raise optimizer_data.AccessDenied("Выдача очереди недоступна")
            verified = optimizer_data.verify_search_input(db, access, load_image=load_image)
            if settings.get("remote_snapshot"):
                from .remote_snapshot import snapshot
                from audit.remote_package import split_pin
                pins = snapshot(ArtifactStore(dataset_root, store_path), settings["remote_snapshot"])
                if (pins["schema"] == "remote-search-stages-v1" or
                        pins["schema"] == "verified-search-v1" and (
                            pins["split"] != split_pin(db, request["split_id"])
                            or pins["frames"] != [f["image_sha256"] for f in verified["frames"]])):
                    raise optimizer_data.AccessDenied("Unverified campaign")
        if {f["id"]: f["image_sha256"] for f in verified["frames"]} != expected:
            raise optimizer_data.AccessDenied("Выдача не соответствует поисковой выборке")

        from .optimizer_executor import CandidateExecutor
        from .optimizer_versions import observed_versions

        if "versions" in request and observed_versions(settings) != request["versions"]:
            raise optimizer_data.AccessDenied("Версии входов исполнителя изменились")

        class VerifiedExecutor(CandidateExecutor):
            @contextmanager
            def _image(self, name, checksum):
                if expected.get(name) != checksum:
                    raise optimizer_data.AccessDenied("Кадр не был проверен при выдаче")
                offset, length = offsets[name]
                images.seek(offset)
                with normalized_image(BytesIO(images.read(length))) as image:
                    yield image

        store = ArtifactStore(dataset_root, store_path)
        executor = VerifiedExecutor(store, **settings)
        if preview:
            if getattr(executor, "schedule", "frame") == "staged_cpu":
                summaries = []
                for index, profile in enumerate(request["profiles"]):
                    planned = executor.plan_series({f"candidate-{index}": profile},
                                                   request["frames"], mode=mode)
                    summaries.append({
                        "ready": bool(planned["ready"]),
                        "estimated_calls": planned.get("estimated_calls", {}),
                        "deferred_regions": len(planned.get("deferred", [])),
                        "invalid_inputs": len(planned.get("issues", [])),
                        "missing_resources": len(planned.get("issues", [])),
                        "schedule": "staged_cpu",
                    })
                return summaries
            results = [executor.plan(profile, request["frames"], mode=mode) for profile in request["profiles"]]
            return [{
                "ready": result["ready"], "estimated_calls": result["estimated_calls"],
                "deferred_regions": result["deferred_regions"],
                "invalid_inputs": sum(bool(frame["issues"]) for frame in result["frames"]),
                "missing_resources": len(result["issues"]),
            } for result in results]
        if getattr(executor, "schedule", "frame") == "staged_cpu":
            report = executor.run_staged(request["profile"], request["frames"],
                                         mode=mode, run_id=request["attempt"])
        else:
            report = executor.run(request["profile"], request["frames"], mode=mode, run_id=request["attempt"])
        if "versions" in request and observed_versions(settings) != request["versions"]:
            raise optimizer_data.AccessDenied("Версии входов изменились во время исполнения")
        return report


def main(directory):
    directory = Path(directory)
    with locked(directory.parent / "worker.lock"):
        if any((directory / name).exists() for name in ("cancelled", "started", "receipt.json")):
            return
        request = json.loads((directory / "request.json").read_bytes())
        if request.get("schema_version") != 1 or request.get("attempt") != directory.name:
            raise ValueError("Invalid optimizer dispatch")
        request_digest = digest(request)
        seconds_limit = request["seconds_limit"]
        deadline = request["deadline"]
        started = deadline - seconds_limit
        report = None
        complete = False
        timer = None
        detail = None
        try:
            if time.monotonic() >= deadline:
                reason = "deadline_before_start"
            else:
                timer = _watchdog(deadline)
                atomic_write(directory / "started", str(os.getpid()).encode("ascii"))
                report = _execute(request, request_digest)
                complete = report["complete"]
                reason = None if complete else "incomplete_evidence"
        except (optimizer_data.AccessDenied, optimizer_data.SplitError, OSError) as exc:
            reason = "search_input_unavailable"
            detail = str(exc)
        except Exception as exc:
            reason = "worker_failed"
            detail = f"{type(exc).__name__}: {exc}"
        try:
            receipt = dict(schema_version=1, attempt=request["attempt"], request_digest=request_digest,
                           complete=complete, reason=reason, detail=detail, cost=0.0, report=report,
                           seconds=max(0.0, min(seconds_limit, time.monotonic() - started)))
            atomic_write(directory / "receipt.json", canonical(receipt).encode("utf-8"))
        finally:
            if timer is not None:
                timer.cancel()


def preview_plan():
    request = json.load(sys.stdin)
    root = Path(request["catalog"]).parent / "optimizer-queue"
    with locked(root / "worker.lock"):
        timer = _watchdog(time.monotonic() + request["seconds_limit"])
        try:
            print(json.dumps(_execute(request)))
        finally:
            timer.cancel()


if __name__ == "__main__":
    if sys.argv[1] == "--plan":
        preview_plan()
    else:
        main(sys.argv[1])
