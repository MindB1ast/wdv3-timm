"""Offline Linux checks on a trusted checkout, as an unprivileged user.

WDV3_PRIVATE_DELIVERY_PARENT must name an existing private directory on
the target filesystem. Optional --local-python ABSOLUTE_EXECUTABLE selects
the existing loopback lifecycle test (requires local models and full Python).
Only complete groups count. No installation, inference or GPU attestation.

The monotonic budget includes preflight, spawn and a final drain allowance.
OS calls (including exec, filesystem and procfs reads) cannot be forcibly
interrupted here. Check time again on return; this is not a hard wall-clock
or memory limit. Samples can miss transient peaks. An unknown tree requires
external reconciliation before reuse; never signal a reported numeric PID.
"""
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
import unittest


PARENT = "WDV3_PRIVATE_DELIVERY_PARENT"
MIN_FREE = 768 << 20
START_MARGIN = 128 << 20
DRAIN = 5
TOTAL = 420
ROOT = Path(__file__).resolve().parents[1]


def _ids(case, *methods):
    return tuple(f"audit.test_pod_{case}.test_{method}" for method in methods)


GROUPS = {
    "supervisor": _ids("local.LinuxSupervisorTests",
                       "setsid_orphan_keeps_supervisor_alive_until_eof"),
    "delivery": _ids("tenant_delivery.DeliveryTests",
                     "roundtrip_install_layout_and_replay", "manifest_before_mkdir",
                     "space_before_mkdir_and_after_copy",
                     "blocked_alarm_refused_without_changing_mask_or_handler",
                     "busy_timer_not_replaced", "host_under_deadline_and_restores_handler",
                     "deadline_interrupts_blocked_header_and_restores_alarm",
                     "unlisted_file_at_eof_blocks_handoff", "damaged_payload_and_permanent_claim")
    + _ids("tenant_delivery.LinuxHostTests", "receive_and_installer_space_after_claim"),
    "transfer": _ids("tenant_transfer.TransferTests",
                     "local_isolated_bootstrap_receive_and_actual_ack"),
    "venv": _ids("tenant_venv.VenvDigestTests", "exact_source_and_tree_semantics",
                 "aliases_and_special_files", "previous_file_changed_during_walk",
                 "replacement_at_open"),
    "install": _ids("tenant_install.Boundaries", "leader_status_is_observed_without_reaping",
                    "operator_inventory_and_readonly")
    + _ids("tenant_check_bundle.CheckBundle", "private_staging_under_shared_ancestor"),
    "journals": _ids("tenant_journals.TenantJournalsTest", "reject_nonprivate_permissions")
    + _ids("tenant_journal_ssh.JournalSSHTests",
           "reserve_requires_installed_layout_and_private_modes",
           "v2_private_atomic_publication_and_no_replace", "v2_receiver_checks_target_before_claim",
           "v2_refuses_existing_sessions_bad_wire_and_expiry", "run_publishes_pristine_series_once",
           "racing_empty_directory_is_not_replaced", "deadline_after_receive_blocks_publication",
           "bad_stream_never_publishes_but_keeps_claim"),
    "renameat2": _ids("cuda_bundles.LinuxRenameNoReplaceTests",
                      "real_syscall_moves_preserving_inode",
                      "real_syscall_refuses_existing_empty_target",
                      "two_competing_publications_exactly_one_winner"),
}
LOCAL = _ids("local_smoke.LocalSmokeTest", "start_restart_and_close")


def _preflight(raw, python):
    from . import pod_tenant_delivery as delivery, pod_tenant_install as install

    parent = install._root(raw)
    if len(raw + "/transfer-xxxxxxxx/slot") > 1019:
        raise ValueError
    delivery._host(parent / "slot")
    install._private(parent)
    delivery._space(parent)
    if python is not None:
        exe = Path(python)  # Preserve venv launcher identity.
        if not (exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK)):
            raise ValueError


def _available():
    from .pod_tenant_attestation import _ram

    return _ram()


class _Result(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.failfast = True
        self.passed = []

    def addSuccess(self, test):
        self.passed.append(test.id())


def _check(ids):
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(ids)
    result = _Result()
    suite.run(result)
    return (bool(ids) and not loader.errors and result.wasSuccessful()
            and not result.skipped and not result.expectedFailures
            and result.testsRun == len(ids) and tuple(result.passed) == ids)


def _proof(nonce, ids):
    return json.dumps([nonce, ids], separators=(",", ":")).encode("ascii") + b"\n"


_SUPERVISOR = """
import runpy, sys
supervise = runpy.run_path(sys.argv[1])["supervise"]
raise SystemExit(supervise(sys.argv[2:]))
"""

# Only the worker gets the start ticket. EOF requests cancellation; even
# os._exit is not proof of cleanup. The independent subreaper owns that proof.
_WORKER = """
import os, signal, sys, tempfile, threading, time
out = os.dup(1)
with open(os.devnull, "wb") as sink:
    os.dup2(sink.fileno(), 1)
sys.path.insert(0, os.getcwd())
from audit.pod_linux_acceptance import _check, _proof
deadline = float(sys.argv[1])
ids = tuple(sys.argv[2:])
nonce = os.read(0, 32)
if len(nonce) != 32 or time.monotonic() >= deadline:
    raise SystemExit(1)
def cancel():
    os.read(0, 1)
    os._exit(124)
# The receiver uses SIGALRM to interrupt blocking reads in the main thread.
# The EOF watcher must inherit the block and never restore the main mask.
previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
try:
    threading.Thread(target=cancel, name="worker-eof", daemon=True).start()
finally:
    signal.pthread_sigmask(signal.SIG_SETMASK, previous)
if tempfile.gettempdir() != os.environ["TMPDIR"]:
    raise SystemExit(1)
if time.monotonic() >= deadline or not _check(ids) or time.monotonic() >= deadline:
    raise SystemExit(1)
proof = _proof(nonce.decode("ascii"), ids)
if os.write(out, proof) != len(proof):
    raise SystemExit(1)
os.close(out)
"""


def _guard(deadline, margin=0):
    if time.monotonic() >= deadline:
        return "timeout"
    try:
        free = _available()
    except Exception:
        return "timeout" if time.monotonic() >= deadline else "memory_unknown"
    if time.monotonic() >= deadline:
        return "timeout"
    if free < MIN_FREE + margin:
        return "low_ram"
    return None


def _monitor(child, nonce, deadline):
    reason = _guard(deadline, START_MARGIN)
    if reason:
        return reason
    if child.stdin.write(nonce.encode("ascii")) != len(nonce):
        return "failed"
    while True:
        reason = _guard(deadline)
        if reason:
            return reason
        try:
            child.wait(timeout=min(0.1, max(0, deadline - time.monotonic())))
            return None
        except subprocess.TimeoutExpired:
            continue


def _drain(child, hard_stop):
    """Return the worker exit code only after bounded ECHILD confirmation."""
    child.stdin.close()
    # No signal to the subreaper, its reported PID, or any process group.
    # A stuck worker or a lingering setsid descendant leaves the result unknown.
    until = min(hard_stop, time.monotonic() + DRAIN)
    try:
        if child.wait(timeout=max(0, until - time.monotonic())) != 0:
            return None
    except subprocess.TimeoutExpired:
        return None
    status = child.stderr.read(128)
    match = re.fullmatch(rb"PID [1-9][0-9]*\nEMPTY\nEXIT (-?[0-9]+)\n", status)
    if not match or time.monotonic() >= until:
        return None
    return int(match[1])


def _finish(child, reason, expected, deadline, hard_stop):
    code = _drain(child, hard_stop)
    if code is None:
        return "unknown"
    after = _guard(hard_stop)
    if reason:
        return reason
    if time.monotonic() >= deadline:
        return "timeout"
    if after:
        return after
    if code != 0 or child.stdout.read(len(expected) + 1) != expected:
        return "failed"
    return "passed"


def _run_group(ids, parent, python, deadline, hard_stop):
    env = {"PATH": "/usr/bin:/bin", "TMPDIR": parent, PARENT: parent}
    if python is not None:
        env["WDV3_LOCAL_PYTHON"] = python
    nonce = secrets.token_hex(16)
    expected = _proof(nonce, ids)
    if len(expected) > 4096:
        return "failed"
    command = [sys.executable, "-ISB", "-c", _SUPERVISOR,
               str(ROOT / "manager/pod_supervisor.py"),
               sys.executable, "-IB", "-c", _WORKER, str(deadline), *ids]
    reason = _guard(deadline, START_MARGIN)
    if reason:
        return reason
    child = subprocess.Popen(
        command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, start_new_session=True, bufsize=0,
    )
    try:
        try:
            reason = _monitor(child, nonce, deadline)
        except (Exception, KeyboardInterrupt):
            reason = "failed"
        return _finish(child, reason, expected, deadline, hard_stop)
    finally:
        child.stdin.close()
        child.stdout.close()
        child.stderr.close()


def run(local_python=None):
    groups = dict(GROUPS)
    if local_python is not None:
        groups["loopback"] = LOCAL
    passed = 0

    def receipt(status):
        return dict(status=status, planned=sum(map(len, groups.values())), passed=passed,
                    loopback_requested=local_python is not None)

    if sys.platform != "linux":
        return receipt("unsupported")
    hard_stop = time.monotonic() + TOTAL
    deadline = hard_stop - DRAIN
    reason = _guard(deadline, START_MARGIN)
    if reason:
        return receipt(reason)
    try:
        parent = os.environ[PARENT]
        _preflight(parent, local_python)
    except Exception:
        return receipt("timeout" if time.monotonic() >= deadline else "preflight_failed")
    for name, ids in groups.items():
        now = time.monotonic()
        if now >= deadline:
            return receipt("timeout")
        python = local_python if name == "loopback" else None
        end = min(deadline, now + (240 if python else 60))
        try:
            status = _run_group(ids, parent, python, end, hard_stop)
        except Exception:
            return receipt("unknown")
        if status != "passed":
            return receipt(status)
        if time.monotonic() >= end:
            return receipt("timeout")
        passed += len(ids)
    return receipt("passed")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        result = run()
    elif len(args) == 2 and args[0] == "--local-python":
        result = run(args[1])
    else:
        result = {"status": "invalid_arguments"}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
