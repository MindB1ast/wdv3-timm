"""Exercise upload against a real guard and watch sharing an in-memory journal."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
from itertools import chain, repeat
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, DEFAULT, Mock, patch

from . import pod_python_live as live, remote_rental as rental, test_remote_rental as fixtures


class UploadRecovery(unittest.TestCase):
    def test_reconcile_timeout(self):
        self.transfer("recovered")

    def test_resume_after_heartbeat_ttl(self):
        self.transfer("recovered", age=89)

    def test_recovery_window_elapsed_at_90_seconds(self):
        self.transfer("window", age=90)

    def test_watch_permissions_failed(self):
        self.transfer("failed")

    def transfer(self, outcome, age=None):
        env = fixtures.Session()
        self.addCleanup(env.doCleanups)
        env.setUp()
        env.approve(plan=replace(fixtures.P, prepare_s=180, budget_kop=200))
        client, watch = env.r, env.restart()
        watch.gpu = rental.GPU(env.fake, prefix_matches=lambda value: value == "fixture")
        client.monotonic = watch.monotonic = lambda: env.now
        owner = get_ident()
        pool = self.enterContext(ThreadPoolExecutor(1))
        self.enterContext(patch.object(rental.os, "getpid",
                                       side_effect=lambda: 111111 if get_ident() == owner else 999999))
        pool.submit(watch._watch_cycle, "nonce").result(2)
        with client.locked() as initial:
            binding = client._binding(initial)
            monitor = client._watch_owner(initial, initial["watch"])
            last_ok = initial["watch"]["at"]
        paused, resume = Event(), Event()
        self.addCleanup(resume.set)
        future = None

        # Interrupt inside one hashed block, at a real paced write boundary.
        prefix = b"x" * live.WRITE_SIZE
        payload = prefix + b"remaining bytes"
        path = client.path.parent / "payload"
        path.write_bytes(payload)
        digest = hashlib.sha256(payload)
        entries = {path.name: live.Entry(path, len(payload), digest.hexdigest(), [digest.digest()])}
        sent = bytearray()
        report = dict(stage="upload", uploaded=0, bytes=len(payload))

        def wait(seconds):
            if get_ident() != owner:
                paused.set()
                self.assertTrue(resume.wait(2))
                env.now = last_ok + age if age is not None else env.now + seconds
                return
            # Only the uploader waiting inside _supervised can release the retry.
            with client.locked() as state:
                self.assertNotIn("watch", state)
                self.assertEqual(client._binding(state), binding)
                recovery = state["watch_recovery"]
                self.assertEqual(recovery["last_ok"], last_ok)
                self.assertEqual((recovery["phase"], recovery["code"], recovery["outcome"]),
                                 ("reconcile", "timeout", "retry"))
            self.assertEqual(sent, prefix)
            stdin.write_eof.assert_not_called()
            if age is not None and env.now < last_ok + 88:
                # Require another controller check while the old heartbeat is stale.
                env.now = last_ok + 88
                return
            resume.set()
            if outcome == "recovered":
                future.result(2)
            else:
                with self.assertRaises(rental.Blocked):
                    future.result(2)
                self.assertEqual(env.fake.calls, ["create", "stop"])
                with client.locked() as state:
                    self.assertEqual(state["status"], "stopped")
                    self.assertEqual(state["monitor_failure"]["phase"],
                                     "permissions" if outcome == "failed" else "reconcile")

        def write(data):
            nonlocal future
            if not sent:
                sent.extend(data)
                env.now += 10
                future = pool.submit(watch._watch_cycle, "nonce")
                self.assertTrue(paused.wait(2))
                return
            with client.locked() as state:
                recovery = state["watch_recovery"]
                self.assertEqual(recovery["outcome"], "recovered")
                self.assertEqual(state["watch"]["at"], recovery["ended"])
                self.assertEqual(client._binding(state), binding)
                self.assertEqual(client._watch_owner(state, state["watch"]), monitor)
                if age is not None:
                    self.assertEqual(recovery["ended"] - last_ok, age)
            sent.extend(data)

        def check(force=False):
            with client._supervised() as state:
                client._destination_binding(state)

        async def pace(seconds):
            env.now += seconds

        self.enterContext(patch.object(live, "time", SimpleNamespace(monotonic=client.monotonic)))
        self.enterContext(patch.object(live, "sleep", pace))
        stdin = Mock(write=write, drain=AsyncMock(),
                     write_eof=Mock(side_effect=lambda: self.assertEqual(sent, payload)))
        proc = SimpleNamespace(stdin=stdin)
        with patch.object(watch.gpu, "instance", wraps=watch.gpu.instance,
                          side_effect=chain([TimeoutError()], repeat(DEFAULT))), \
                patch.object(rental.time, "sleep", side_effect=wait):
            if outcome == "failed":
                self.enterContext(patch.object(watch.gpu, "check", side_effect=rental.Blocked))

            def run():
                with client.guard():
                    asyncio.run(live.upload(proc, {path.name: len(payload)},
                                            entries, check, report, None))

            if outcome == "recovered":
                run()
                stdin.write_eof.assert_called_once_with()
                self.assertEqual(report["stage"], "receiver")
                self.assertEqual(sent, payload)
            else:
                with self.assertRaises(rental.Blocked):
                    run()
                stdin.write_eof.assert_not_called()
                self.assertEqual(report["stage"], "upload")
                self.assertEqual(sent, prefix)
        self.assertTrue(resume.is_set())
        self.assertEqual(report["uploaded"], len(sent))
        self.assertEqual(env.fake.calls, ["create", "stop"])
        self.assertEqual(env.fake.nodes[0]["status"], "stopped")
        with client.locked() as state:
            self.assertEqual(state["status"], "stopped")
            self.assertEqual(state["watch_recovery"]["outcome"], outcome)
            if outcome == "window":
                self.assertEqual(state["watch_recovery"]["ended"] - last_ok, 90)
