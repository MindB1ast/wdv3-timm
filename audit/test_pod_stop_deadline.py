"""Stop only: simulated provider, process and clocks; no live credentials or RPC."""
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from . import remote_rental_gpu as gpu
from . import remote_rental_stop as worker
from . import test_remote_rental as fixture
from .remote_rental import Blocked, EMERGENCY_WINDOW, Rental, StaleObservation, digest


class Deadline(unittest.TestCase):
    def setUp(self):
        case = self.case = fixture.Session()
        case.addCleanup = self.addCleanup
        case.setUp()
        self.initial = case.approve(plan=fixture.RESTARTABLE)
        self.r = case.r
        self.mono = 1000.
        self.r.monotonic = lambda: self.mono
        self.enterContext(patch.object(gpu, "monotonic", self.r.monotonic))
        self.enterContext(patch.object(worker, "monotonic", self.r.monotonic))
        self.enterContext(patch.object(worker, "Timer"))
        self.spawn = self.enterContext(patch.object(worker.subprocess, "Popen"))

    def test_remaining_rental_time_shared_by_reads_rpc_and_confirmation(self):
        self.case.now = self.initial["deadline"] - 5
        reads = []

        def send(path, *args):
            if path == "/mcp":
                self.mono += 2
            else:
                reads.append(gpu._deadline.get())
                self.mono += 1
            return self.case.fake(path, *args)

        self.r.gpu.send = send
        with self.assertRaises(TimeoutError):
            self.r.finish("cancel")
        self.assertEqual(reads, [1005] * 3)
        with self.r.locked() as s:
            self.assertEqual((s["status"], s["pending"]), ("unknown", "stop"))
        self.r.gpu.send = self.case.fake
        self.assertEqual(self.r.tick()["status"], "stopped")
        self.assertEqual(self.case.fake.calls, ["create", "stop"])
        self.spawn.assert_not_called()

    def test_expired_before_or_during_identity_check(self):
        for remaining in (0, 1):
            with self.subTest(remaining=remaining):
                self.case.now = self.initial["deadline"] - remaining
                first = True

                def send(path, *args):
                    nonlocal first
                    if first and remaining:
                        first = False
                        self.case.now += 1
                        self.mono += 1
                    if path == "/mcp":
                        self.mono += EMERGENCY_WINDOW - 1
                    return self.case.fake(path, *args)

                self.r.gpu.send = send
                with gpu.observation(0), gpu.recovery_reads(lambda: 0):
                    self.assertEqual(self.r.finish("deadline")["status"], "stopped")
                self.assertEqual(self.case.fake.calls.count("stop"), 1)
                self.case.fake.calls.clear()
                self.case.fake.nodes[0].update(status="running", desired_state="running")
                with self.r.locked() as state:
                    state.clear()
                    state.update(self.initial)

    def test_timeout_after_send_cannot_confirm_or_replay(self):
        self.case.now = self.initial["deadline"] - 2

        def send(path, *args):
            result = self.case.fake(path, *args)
            if path == "/mcp":
                self.mono += 2
            return result

        self.r.gpu.send = send
        with self.assertRaisesRegex(Blocked, "Stop unknown"):
            self.r.finish("cancel")
        with self.r.locked() as state:
            self.assertEqual((state["status"], state["pending"]), ("unknown", "stop"))
        self.assertEqual(self.r.reconcile()["status"], "stopped")
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_wall_expiry_during_final_get_rolls_back_confirmation(self):
        def send(path, *args):
            if path == "/api/v1/instances/n" and "stop" in self.case.fake.calls:
                self.case.now = self.initial["deadline"]
            return self.case.fake(path, *args)

        self.r.gpu.send = send
        with self.assertRaisesRegex(TimeoutError, "Late Stop"):
            self.r.finish("cancel")
        with self.r.locked() as state:
            self.assertEqual((state["status"], state["pending"]), ("unknown", "stop"))
        self.assertEqual(self.r.tick()["status"], "stopped")
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_controller_and_orphan_barriers_block_new_generation(self):
        self.r.finish("complete")
        terms = self.r.terms("start")
        for orphan in (False, True):
            with worker.barrier(self.r.path, worker=orphan), self.assertRaises(TimeoutError):
                self.r.apply(terms, "start " + digest(terms))
        self.assertEqual(self.case.fake.calls, ["create", "stop"])
        self.assertEqual(self.r.apply(terms, "start " + digest(terms))["generation"], 2)

    def test_busy_cancel_survives_pending_start_and_old_stopped_snapshot(self):
        self.r.finish("complete")

        def lose_start(action, node):
            self.case.fake.calls.append(action)
            raise TimeoutError

        with patch.object(self.r.gpu, "action", lose_start), self.assertRaises(Blocked):
            self.case.approve("start")
        node = self.case.fake.nodes[0]
        node.update(status="stopped", desired_state="stopped")
        with self.r.locked() as state:
            session = state["session"]
        with worker.barrier(self.r.path):
            with self.assertRaisesRegex(Blocked, "Stale session"):
                self.r.finish("cancel", self.initial["session"])
            with self.r.locked() as state:
                self.assertIsNone(state["reason"])
            with self.assertRaises(TimeoutError):
                self.r.finish("cancel", session)
        state = self.r.tick()
        self.assertEqual((state["reason"], state["pending"]), ("cancel", "start"))
        self.assertEqual(self.case.fake.calls, ["create", "stop", "start"])
        node.update(desired_state="running")
        self.assertEqual(self.r.tick()["status"], "stopped")
        self.assertEqual(self.case.fake.calls, ["create", "stop", "start", "stop"])

    def busy_guard_exit(self, reason, *, cancel=False):
        binding = self.r._binding(self.initial)
        with worker.barrier(self.r.path):
            with self.assertRaises(TimeoutError), self.r.guard(expected=binding):
                if cancel:
                    with self.assertRaises(TimeoutError):
                        self.r.finish("cancel", self.initial["session"])
                if reason == "failure":
                    raise RuntimeError("guard body failed")
            with self.r.locked() as state:
                self.assertEqual(self.r._binding(state), binding)
                self.assertEqual(state["claimed"], state["session"])
                self.assertEqual(state["reason"], "cancel" if cancel else reason)
                self.assertIsNone(state["pending"])
            self.assertEqual(self.case.fake.calls, ["create"])
        # The competing controller disappeared without doing anything.
        final = self.case.restart().tick()
        self.assertEqual(final["status"], "stopped")
        self.assertEqual(final["reason"], "cancel" if cancel else reason)
        self.assertEqual(self.case.fake.calls, ["create", "stop"])

    def test_busy_guard_complete_recovered_by_tick(self):
        self.busy_guard_exit("complete")

    def test_busy_guard_failure_recovered_by_tick(self):
        self.busy_guard_exit("failure")

    def test_busy_guard_preserves_cancel(self):
        self.busy_guard_exit("complete", cancel=True)

    def test_guard_does_not_record_intent_for_replaced_claim(self):
        with worker.barrier(self.r.path), self.assertRaises(StaleObservation), self.r.guard():
            with self.r.locked() as state:
                state["claimed_watch"][-1] = "other"
        with self.r.locked() as state:
            self.assertIsNone(state["reason"])
            self.assertEqual(state["claimed_watch"][-1], "other")
        self.assertEqual(self.case.fake.calls, ["create"])

    def test_cancel_without_explicit_session_cannot_cross_barrier_into_restart(self):
        def race(path):
            with self.r.locked() as state:
                self.assertEqual(state["reason"], "cancel")
                state.update(session="new", generation=2, reason=None)
            return worker.barrier(path)

        with patch("audit.remote_rental.barrier", race), self.assertRaises(StaleObservation):
            self.r.finish("cancel")
        with self.r.locked() as state:
            self.assertIsNone(state["reason"])
        self.assertEqual(self.case.fake.calls, ["create"])

    def test_send_checks_after_tls_and_again_for_body(self):
        for late_connect in (True, False):
            end = self.mono + 1
            sock = Mock()
            connection = gpu._StopConnection("fixture.invalid", before_send=lambda: worker._left(end))

            def connect():
                connection.sock = sock
                if late_connect:
                    self.mono = end

            with patch.object(connection, "connect", connect):
                if not late_connect:
                    connection.send(b"headers")
                    self.mono = end
                with self.assertRaises(TimeoutError):
                    connection.send(b"body")
            self.assertEqual(sock.sendall.call_count, int(not late_connect))

    def test_patched_provider_never_enters_worker(self):
        existing = gpu.GPU()
        with patch.object(gpu, "request", return_value={"id": "fake"}) as send, gpu.observation(stopping=True):
            self.assertEqual(gpu.GPU().account(), "fake")
            self.assertEqual(existing.account(), "fake")
            send.return_value = {"id": 1, "result": {}}
            existing.stop(self.r.path, self.r._binding(self.initial), 1, self.mono + 1)
            self.assertEqual(send.call_args.args[1]["params"]["name"], "stop_instance")
        self.spawn.assert_not_called()

    def test_process_timeout_kills_and_reaps_before_return(self):
        events = []
        child = self.spawn.return_value
        child.poll.return_value = None
        child.kill.side_effect = lambda: events.append("kill")

        def wait(timeout):
            events.append(timeout)
            if len(events) == 1:
                self.mono += timeout
                raise subprocess.TimeoutExpired("simulated", timeout)
            return -9

        child.wait.side_effect = wait
        with patch.dict(os.environ, GPUNZ_API_KEY="fixture-secret"), self.assertRaises(TimeoutError):
            gpu.GPU().stop(self.r.path, self.r._binding(self.initial), 1, self.mono + 3)
        self.assertEqual(events, [3, "kill", 1])
        self.assertNotIn("fixture-secret", repr(self.spawn.call_args.args))
        with self.assertRaises(TimeoutError):
            gpu.GPU().stop(self.r.path, self.r._binding(self.initial), 1, self.mono)
        self.spawn.assert_called_once()

    def test_worker_checks_attempt_generation_pending_and_expiry_before_write(self):
        self.case.fake.lose = "before"
        with self.assertRaises(Blocked):
            self.r.finish("cancel")
        binding = self.r._binding(self.initial)
        request = Mock(side_effect=[dict(id="acct"), dict(id=1, result={})])

        def run(expected=binding, attempt=1, end=1004):
            payload = json.dumps([str(self.r.path), expected, attempt, end])
            with patch.dict(os.environ, WDV3_STOP=payload), patch.object(gpu, "request", request):
                worker._main()

        with self.assertRaises(ValueError):
            run(expected=(*binding[:2], 2, binding[3]))
        with self.assertRaises(ValueError):
            run(attempt=2)
        with self.assertRaises(TimeoutError):
            run(end=self.mono)
        request.assert_not_called()
        run()
        self.assertEqual(request.call_args.kwargs["timeout"], 4)
        self.assertEqual(request.call_args.args[1]["params"]["name"], "stop_instance")
        self.case.fake.nodes[0].update(status="stopped", desired_state="stopped")
        self.r.reconcile()
        with self.assertRaises(ValueError):
            run()
        self.assertEqual([c.args[0] for c in request.call_args_list], ["/api/v1/me", "/mcp"])

    def test_no_write_on_foreign_key_or_change_during_account_check(self):
        self.case.fake.lose = "before"
        with self.assertRaises(Blocked):
            self.r.finish("cancel")
        payload = json.dumps([str(self.r.path), self.r._binding(self.initial), 1, 1004])

        def changed(path, **kwargs):
            with self.r.locked() as s:
                s["stop_tries"] += 1
            return {"id": "acct"}

        for send in (lambda *a, **kw: {"id": "other"}, changed):
            with patch.dict(os.environ, WDV3_STOP=payload), \
                    patch.object(gpu, "request", side_effect=send) as request, self.assertRaises(ValueError):
                worker._main()
            request.assert_called_once()
            self.assertEqual(request.call_args.args[0], "/api/v1/me")


class IsolatedTransport(unittest.TestCase):
    """Keep process creation, pipes, journal locks and cancellation real."""

    def setUp(self):
        # Keep the real request identity for routing. Block a parent fallback
        # before DNS, even if a regression moves it to a read thread.
        for module, name in ((gpu, "build_opener"), (socket, "getaddrinfo"), (socket, "socket")):
            self.enterContext(patch.object(module, name, side_effect=AssertionError("Parent network forbidden")))
        self.children = []
        self.hang = False
        popen = subprocess.Popen

        def simulated(command, **options):
            env = options["env"]
            self.assertLessEqual(set(env), {"WDV3_STOP", "SYSTEMROOT", "WINDIR", "USERPROFILE"})
            # Replace the entry point before spawning. Even an unexpected
            # fallback cannot open a socket or read the parent's API key.
            program = """
import sys, os, time
def deny(event, args):
    if event.startswith("socket."):
        os._exit(88)
sys.addaudithook(deny)
sys.path.insert(0, ".")
from audit import remote_rental_gpu as gpu, remote_rental_stop as worker
calls = []
def simulated(path, body=None, *, timeout, before_send):
    calls.append(path)
    if os.environ.get("HANG"):
        time.sleep(10)
    before_send()
    if path == "/api/v1/me":
        return {"id": "acct"}
    assert body["params"] == {"name": "stop_instance", "arguments": {"instance_id": "n"}}
    return {"id": 1, "result": {}}
gpu.request = simulated
if os.environ.get("HANG"):
    from unittest.mock import Mock
    worker.Timer = Mock()
worker._main()
assert calls == (["/api/v1/me"] if os.environ.get("READ") else ["/api/v1/me", "/mcp"])
"""
            if self.hang:
                env["HANG"] = "1"
            if options["stdout"] == subprocess.PIPE:
                env["READ"] = "1"
            child = popen([*command[:-1], program], **options)
            self.children.append(child)
            return child

        self.enterContext(patch.dict(os.environ, SSLKEYLOGFILE="excluded", UNRELATED="excluded"))
        os.environ.pop("GPUNZ_API_KEY", None)
        self.enterContext(patch.object(worker.subprocess, "Popen", simulated))

    def test_parent_fallback_is_offline(self):
        with self.assertRaisesRegex(AssertionError, "Parent network forbidden"):
            gpu.GPU().account()  # Deliberately omit the Stop lane.
        self.assertFalse(self.children)

    def test_two_stalls_reaped_and_same_lane_reusable(self):
        lane = BoundedSemaphore(2)
        with patch.object(gpu, "_stop", lane):
            self.hang = True
            for _ in range(2):
                with gpu.observation(.5, stopping=True), self.assertRaises(TimeoutError):
                    gpu.GPU().account()
                self.assertIsNotNone(self.children[-1].returncode)
                self.assertTrue(self.children[-1].stdout.closed)
            self.hang = False
            with gpu.observation(stopping=True):
                self.assertEqual(gpu.GPU().account(), "acct")
            self.assertIs(gpu._stop, lane)
            self.assertTrue(lane.acquire(False))
            self.assertTrue(lane.acquire(False))
            lane.release()
            lane.release()
        self.assertEqual(len(self.children), 3)

    def test_real_child_dispatch_and_stale_generation(self):
        with TemporaryDirectory() as tmp:
            rental = Rental(gpu.GPU(fixture.Fake()), Path(tmp) / "db")
            with rental.locked() as s:
                s.update(account="acct", session="one", generation=1, id="n",
                         pending="stop", status="unknown", stop_tries=1)
                binding = rental._binding(s)
            worker.dispatch(rental.path, binding, 1, monotonic() + 8)
            with rental.locked() as s:
                s.update(session="two", generation=2)
            with self.assertRaises(OSError):
                worker.dispatch(rental.path, binding, 1, monotonic() + 8)
            self.assertEqual([p.returncode for p in self.children], [0, 1])
