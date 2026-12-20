"""Synthetic V2 stage audit: Manager validates a spawned producer's archive.

Windows CPython only. The supervisor is outside the measured Manager/server
pair. Its deadline covers the entire supervised worker (including recv and
validation), plus a separate bounded cleanup window. OS process creation,
local file I/O and kernel calls themselves are assumed responsive. A forced
stop can leave fixture files. This is process containment, not a sandbox.
No HTTP, real CPU/CUDA inference or device selection is exercised.
"""
import argparse
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace

import psutil

from wdv3_server.manifest import MIB, RESERVE, Memory


STARTUP = 256 * MIB
CLEANUP = 5
# PersistentCalculator sorts geometry ahead of WD Full.
STAGES = ("yolo_1", "yolo_2", "full", "wd_crop_1", "wd_crop_2")
CASES = ("real_available", "exact", *STAGES[1:])


def _require(ok):
    if not ok:
        raise ValueError("incomplete synthetic stage audit")


def _identity(process):
    return process.pid, process.create_time()


class Samples:
    def __init__(self):
        self.manager = psutil.Process()
        self.identity = _identity(self.manager)
        self.phases = {}

    def take(self, phase, server=None):
        processes = [self.manager]
        if server is not None:
            root = psutil.Process(server[0])
            _require(_identity(root) == server and root.ppid() == self.manager.pid)
            processes.extend([root, *root.children(recursive=True)])
        identities = [_identity(p) for p in processes]
        _require(identities[0] == self.identity and len(set(identities)) == len(processes))
        rss = [p.memory_info().rss for p in processes]
        available = psutil.virtual_memory().available
        _require(type(available) is int and available >= 0)
        _require(all(type(n) is int and n > 0 for n in rss))
        _require(all(p.is_running() and p.status() != psutil.STATUS_ZOMBIE for p in processes))
        stats = self.phases.setdefault(phase, dict(samples=0, min_available_bytes=available))
        stats["samples"] += 1
        stats["min_available_bytes"] = min(stats["min_available_bytes"], available)
        # Keep both components of the winning sweep, never sum separate peaks.
        if sum(rss) > stats.get("combined_peak_bytes", -1):
            stats.update(combined_peak_bytes=sum(rss), manager_at_peak_bytes=rss[0],
                         server_tree_at_peak_bytes=sum(rss[1:]))
        Memory(available, 0).admit(Memory(0, 0))
        return available

    def report(self, outcome, cases):
        return dict(
            synthetic=True, real_device_verified=False, platform=sys.platform,
            outcome=outcome, reserve_bytes=RESERVE, startup_budget_bytes=STARTUP,
            phases=self.phases, boundary_cases=cases,
            min_available_bytes=min((p["min_available_bytes"] for p in self.phases.values()),
                                    default=None),
            combined_peak_bytes=max((p["combined_peak_bytes"] for p in self.phases.values()),
                                    default=None),
            limitations="Synchronous non-atomic samples; shared pages may count twice; "
                        "brief peaks can be missed. External Windows supervisor excluded. "
                        "ML and VRAM are synthetic. Refusal targets the first check "
                        "after the preceding forward, not necessarily the last check.")


def _receive(pipe, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not pipe.poll(remaining):
        raise TimeoutError
    return pipe.recv()


def _case(f, target, request):
    from wdv3_server.archive_stream import V2
    from wdv3_server.inference import Inference, inference_adapter, version_pin

    f.entries = f.entries[:1]
    f.plan = replace(f.plan, inputs=f.plan.inputs[:1], ends=(1,),
                     versions_sha256=version_pin(f.settings, f.workspace, schema=V2))
    forwards = []
    checks = {}
    before_forward = {}
    refused = None

    # Observe the actual estimate supplied by the adapter. Both checks use
    # production Memory.admit; real pressure must never count as a test refusal.
    class Budget:
        def admit(self, cost):
            nonlocal refused
            index = len(forwards)
            phase = "finish" if index == len(STAGES) else STAGES[index]
            if index == 0:
                phase = "preparation"
            real = request("sample", phase)
            Memory(real, f.free.vram).admit(cost)
            if not 0 < index < len(STAGES):
                return
            history = checks.setdefault(phase, [])
            cap = None if target == "real_available" else RESERVE + cost.ram - int(phase == target)
            history.append(dict(estimate_bytes=cost.ram, simulated_bytes=cap))
            if target == "real_available":
                return
            try:
                Memory(cap, f.free.vram).admit(cost)
            except MemoryError as exc:
                _require(phase == target and len(history) == 1)
                refused = exc
                raise

    def observe(kind, forward):
        def call(*args):
            phase = STAGES[len(forwards)]
            forwards.append(kind)
            _require(kind == ("yolo" if phase.startswith("yolo") else "wd"))
            if phase != STAGES[0]:
                before_forward[phase] = checks[phase][-1]["estimate_bytes"]
            request("sample", phase)
            return forward(*args)
        return call

    for kind, hook in f.hooks.items():
        hook.side_effect = observe(kind, hook.side_effect)
    spec = Inference(f.plan, f.entries, (f.profile,))
    execute, accept = inference_adapter(
        spec, settings=f.settings, workspace=f.workspace, available=Budget,
        upload=lambda ref: f.path.open("rb"), directory=f.archive,
        hooks=f.hooks, event=f.events.append, schema=V2)
    try:
        result = execute(f.plan, f.events.append, lambda: False)
    except MemoryError as exc:
        if exc is not refused:
            raise
        _require(target in STAGES and len(forwards) == STAGES.index(target))
        _require(not f.events and not list(f.archive.iterdir()))
    else:
        _require(target in CASES[:2] and len(forwards) == len(STAGES))
        _require(accept(f.plan, result)["schema"] == V2 and f.events[-1] == 1)
        request("validate", (spec, f.root, f.events[0]))
    return dict(case=target, forwards=forwards, checks=checks,
                last_before_forward_bytes=before_forward,
                refused_estimate_bytes=checks[target][0]["estimate_bytes"] if refused else None,
                refused_before=target if refused is not None else None)


def _server(pipe, deadline):
    with pipe, open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        def request(kind, data):
            pipe.send((kind, data))
            return _receive(pipe, deadline)

        try:
            request("ready", _identity(psutil.Process()))
            from wdv3_server.test_inference import InferenceTest

            results = []
            with ExitStack() as stack:
                stack.callback(InferenceTest.doClassCleanups)
                InferenceTest.setUpClass()
                for target in CASES:
                    fixture = InferenceTest()
                    try:
                        fixture.setUp()
                        results.append(_case(fixture, target, request))
                    finally:
                        _require(fixture.doCleanups())
            _require(not InferenceTest.tearDown_exceptions)
            pipe.send(("done", results))
        except Exception as exc:
            reason = "low_memory" if isinstance(exc, MemoryError) else "server_error"
            if isinstance(exc, TimeoutError):
                reason = "timeout"
            try:
                pipe.send(("error", reason))
            except OSError:
                pass  # Manager has already stopped waiting.


def _validate(payload, sample):
    from manager.pod_archive_check import dictionary, validate
    from wdv3_server.archive_stream import V2

    spec, root, early = payload
    labels = dictionary(root / "wd" / "selected_tags.csv", spec.plan.vocabulary_sha256)

    def admit(size):
        Memory(sample(), 0).admit(Memory(size, 0))

    with (root / "archive" / (spec.plan.sha256 + ".jsonl")).open("rb") as stream:
        ranges = list(validate(stream, spec, labels, admit, early=early, schema=V2, scratch=root))
    _require([r["end"] for r in ranges] == [1])


def _run(samples, deadline):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    with parent, child:
        Memory(samples.take("before_spawn"), 0).admit(Memory(STARTUP, 0))
        if time.monotonic() >= deadline:
            raise TimeoutError
        process = ctx.Process(target=_server, args=(child, deadline))
        process.start()
        try:
            child.close()
            kind, server = _receive(parent, deadline)
            _require(kind == "ready" and server[0] == process.pid)
            parent.send(samples.take("ready", server))
            validated = 0
            while True:
                kind, data = _receive(parent, deadline)
                if kind == "error":
                    return data, []
                if kind == "done":
                    process.join(max(0, deadline - time.monotonic()))
                    if process.is_alive():
                        raise TimeoutError
                    _require(process.exitcode == 0 and validated == 2)
                    _require(tuple(row["case"] for row in data) == CASES)
                    return "passed", data
                if kind == "validate":
                    _validate(data, lambda: samples.take("manager_validation", server))
                    validated += 1
                    parent.send(True)
                else:
                    _require(kind == "sample" and data in (*STAGES, "preparation", "finish"))
                    parent.send(samples.take(data, server))
        finally:
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join(2)
            process.close()


def _measure(deadline):
    try:
        samples = Samples()
    except Exception:
        return dict(synthetic=True, outcome="telemetry_error", reserve_bytes=RESERVE)
    try:
        outcome, cases = _run(samples, deadline)
    except TimeoutError:
        outcome, cases = "timeout", []
    except MemoryError:
        outcome, cases = "low_memory", []
    except Exception:
        outcome, cases = "error", []
    return samples.report(outcome, cases)


def _worker():
    # Only the external supervisor consumes stdout, after confirmed exit.
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        report = _measure(float(sys.argv[1]))
    print(json.dumps(report), flush=True)


def _failure(reason, cleanup):
    return dict(synthetic=True, real_device_verified=False, platform=sys.platform,
                outcome=reason, cleanup=cleanup, reserve_bytes=RESERVE)


def _arm_job(job):
    """Last-handle fallback if the supervisor itself exits unexpectedly."""
    import ctypes
    from Scripts.low_ram_monitor import _WindowsJob as Limits

    # Reuse the monitor's ABI layout and typed binding on the launcher's
    # still-empty Job. Closing the handle alone is never evidence of exit.
    api = Limits()
    info = api._extended()
    info.BasicLimitInformation.LimitFlags = api.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    _require(api._kernel32.SetInformationJobObject(
        job.handle, api.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info), ctypes.sizeof(info)))


def _stop(job, process):
    """Prove both root exit and Job emptiness, including failed attachment."""
    from ctypes import wintypes

    end = time.monotonic() + CLEANUP
    terminate = job.kernel.TerminateJobObject
    terminate.argtypes = [wintypes.HANDLE, wintypes.UINT]
    terminate(job.handle, 1)
    if process.poll() is None:
        process.kill()  # May still be suspended outside the Job on attach failure.
    process.wait(timeout=max(0, end - time.monotonic()))
    while job.active():
        if time.monotonic() >= end:
            return False
        time.sleep(.02)
    return True


def _supervise(command, deadline):
    from manager.pod_local import _WindowsJob

    # No pipe read in this process: even an inherited, unclosed writer cannot
    # stall it. The private non-breakaway Job is inherited by all spawn children.
    with tempfile.TemporaryFile() as output:
        job = _WindowsJob()
        process = None
        empty = False
        reason = "error"
        try:
            _arm_job(job)
            if time.monotonic() >= deadline:
                return _failure("timeout", "not_started")
            process = subprocess.Popen(
                command, creationflags=0x00000004,  # CREATE_SUSPENDED
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.DEVNULL)
            job.attach(process)  # Assign by original handle, then NtResumeProcess.
            status = process.wait(timeout=max(0, deadline - time.monotonic()))
            empty = job.active() == 0
            if not empty:
                reason = "unexpected_descendant"
            elif time.monotonic() >= deadline:
                reason = "timeout"
            elif status == 0:
                output.seek(0)
                raw = output.read(65537)
                _require(len(raw) <= 65536)
                report = json.loads(raw)
                _require(report["synthetic"] is True and isinstance(report["outcome"], str))
                return dict(report, cleanup="confirmed")
        except subprocess.TimeoutExpired:
            reason = "timeout"
        except Exception:
            reason = "error"
        finally:
            try:
                if process is not None and not empty:
                    empty = _stop(job, process)
            except Exception:
                empty = False
            finally:
                job.close()
        if not empty:
            return _failure("unknown", "unknown")
        return _failure(reason, "confirmed")


def run(timeout=90):
    if not math.isfinite(timeout) or not 0 < timeout <= 600:
        raise ValueError("timeout must be in (0, 600]")
    if sys.platform != "win32":
        return _failure("unsupported_platform", "not_started")
    deadline = time.monotonic() + timeout
    try:
        Memory(psutil.virtual_memory().available, 0).admit(Memory(STARTUP, 0))
    except MemoryError:
        return _failure("low_memory", "not_started")
    except Exception:
        return _failure("telemetry_error", "not_started")
    try:
        return _supervise([sys.executable, "-B", "-c",
                           "from audit.pod_stage_memory import _worker; _worker()",
                           str(deadline)], deadline)
    except Exception:
        return _failure("unknown", "unknown")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args(argv)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            report = run(args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    except Exception:
        report = dict(synthetic=True, outcome="error")
    print(json.dumps(report), flush=True)
    return 0 if report["outcome"] == "passed" else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
