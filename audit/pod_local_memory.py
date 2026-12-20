"""Run only as a dedicated child of the external low-RAM monitor.

Monitor settings: reserve_mib=1024 (768 + 256 headroom), poll_seconds=0.1.
Child: python -B -m audit.pod_local_memory startup --externally-monitored
or replace startup with inference. Keep test_pod_local_smoke's opt-ins:
WDV3_LOCAL_PYTHON and, for inference, WDV3_LOCAL_INFERENCE=1.

The child itself is the smoke client. The flag acknowledges supervision; it
cannot verify it. Only the supervisor enforces stops and records forced exits.
"""
import argparse
import json
import os
import sys
import threading
import time
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout

import psutil

from wdv3_server.manifest import MIB, RESERVE


BUFFER = 256 * MIB
POLL = 0.1
METHODS = {"startup": "test_start_restart_and_close", "inference": "test_full_vit"}


def byte_count(value):
    if type(value) is not int or value < 0:
        raise ValueError
    return value


class Observation:
    def __init__(self):
        self.parent = psutil.Process()
        self.lock = threading.Lock()
        self.roots = set()
        self.servers = {}
        self.sampled = set()
        self.inference_samples = 0
        self.minimum = None
        self.peaks = dict(parent=None, descendants=None, combined=None)
        self.samples = 0
        self.error_counts = Counter()

    @property
    def errors(self):
        return sum(self.error_counts.values())

    def ready(self, generation, pid, created):
        if generation in self.servers:
            raise ValueError("duplicate smoke generation")
        identity = (pid, created)
        self.servers[generation] = identity
        if identity in self.sample("ready"):
            self.sampled.add(generation)

    def inference(self, generation):
        if self.servers.get(generation) in self.sample("inference"):
            self.inference_samples += 1

    def sample(self, phase="periodic"):
        # Serialize the periodic sweep and synchronous smoke checkpoints.
        if phase not in ("preflight", "periodic", "ready", "inference", "final"):
            raise ValueError("unknown sampling phase")
        with self.lock:
            return self._sample(phase)

    def _sample(self, phase):
        stage = "available"
        try:
            available = byte_count(psutil.virtual_memory().available)
            self.minimum = available if self.minimum is None else min(self.minimum, available)
            stage = "parent_rss"
            parent = byte_count(self.parent.memory_info().rss)
            stage = "enumerate_descendants"
            children = self.parent.children(recursive=True)
            stage = "descendant_rss"
            descendants = sum(byte_count(child.memory_info().rss) for child in children)
            stage = "identity"
            identities = {(child.pid, child.create_time()): child for child in children}
            stage = "parentage"
            roots = {identity for identity, child in identities.items()
                     if child.ppid() == self.parent.pid}
            stage = "liveness"
            if not all(child.is_running() for child in children):
                self.error_counts[phase, stage, "process_gone"] += 1
                return set()
        except Exception as exc:
            # Only fixed labels leave the sampler, never exception text or process details.
            if isinstance(exc, (psutil.NoSuchProcess, ProcessLookupError)):
                reason = "process_gone"
            elif isinstance(exc, (psutil.AccessDenied, PermissionError)):
                reason = "access_denied"
            else:
                reason = "other"
            self.error_counts[phase, stage, reason] += 1
            return set()
        self.roots.update(roots)
        self.samples += 1
        # Sum within one sweep, never add independent high-water marks.
        for key, value in (("parent", parent), ("descendants", descendants),
                           ("combined", parent + descendants)):
            self.peaks[key] = max(self.peaks[key] or 0, value)
        return identities.keys()

    def watch(self, done):
        while not done.wait(POLL):
            self.sample()

    def report(self, mode, outcome, elapsed):
        expected = {1, 2} if mode == "startup" else {1}
        complete = (outcome == "passed" and not self.errors and self.minimum is not None
                    and self.sampled == expected and self.servers.keys() == expected
                    and len(set(self.servers.values())) == len(expected)
                    and (mode != "inference" or self.inference_samples > 0))
        return dict(
            mode=mode, platform=sys.platform, elapsed_seconds=elapsed, outcome=outcome,
            supervision="external_required", reserve_bytes=RESERVE, buffer_bytes=BUFFER,
            min_available_bytes=self.minimum,
            reserve_breached=None if self.minimum is None else self.minimum < RESERVE,
            buffer_breached=None if self.minimum is None else self.minimum < RESERVE + BUFFER,
            peak_rss_bytes=self.peaks, samples=self.samples, sample_errors=self.errors,
            sample_error_breakdown=[
                dict(phase=phase, stage=stage, reason=reason, count=count)
                for (phase, stage, reason), count in sorted(self.error_counts.items())
            ],
            observed_direct_children=len(self.roots), observation_complete=complete,
            sampled_server_generations=sorted(self.sampled),
            inference_samples=self.inference_samples,
            poll_seconds=POLL,
            limitations="Sampled, non-atomic RSS; shared pages may count multiple times; "
                        "brief peaks and short-lived descendants may be missed. "
                        "Sampling at job status 'running' does not guarantee a sample "
                        "inside the model's forward pass.",
        )


def run_case(mode, observation):
    from audit import test_pod_local_smoke as smoke

    case = smoke.LocalSmokeTest(METHODS[mode])
    case.observer = observation
    if getattr(type(case), "__unittest_skip__", False) or getattr(
            getattr(case, METHODS[mode]), "__unittest_skip__", False):
        return "skipped"
    workspace = smoke.STARTUP_WORKSPACE if mode == "startup" else case.full_workspace
    observation.sample("preflight")
    if observation.errors:
        return "telemetry_error"
    if observation.minimum < RESERVE + BUFFER + workspace.ram:
        return "refused_low_memory"

    done = threading.Event()
    watcher = threading.Thread(target=observation.watch, args=(done,))
    watcher.start()
    try:
        result = case.run(unittest.TestResult())
    finally:
        done.set()
        watcher.join()
        observation.sample("final")
    if not result.wasSuccessful() or result.testsRun != 1:
        return "failed"
    return "skipped" if result.skipped else "passed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=METHODS)
    parser.add_argument("--externally-monitored", action="store_true", required=True)
    args = parser.parse_args(argv)
    start = time.monotonic()
    observation = Observation()
    # Never include smoke diagnostics, environment or exception text in JSON.
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        try:
            outcome = run_case(args.mode, observation)
        except Exception:
            outcome = "error"
    report = observation.report(args.mode, outcome, time.monotonic() - start)
    print(json.dumps(report), flush=True)
    if outcome == "skipped":
        return 77
    return 0 if report["observation_complete"] and not report["buffer_breached"] else 1


if __name__ == "__main__":
    sys.exit(main())
