"""Regression: two real processes contend for the operator-session file lock.

The lock under test is the one behind ``manager.pod_api``
(``_ConfiguredClient.call``): ``manager.locking.locked`` applied to
``<session directory>/pod-operator.lock``. The operator takes that same
file per portion in ``audit.pod_session`` (inside the portion loop).
Only the lock primitive and the file name are reused.
No lease file is created or consulted, and no Manager catalog, SSH,
network, or provider is involved: both contenders are child interpreters
running this very file, and the lock file lives in a temporary directory.
The parent additionally probes the same path itself, so hold, denial,
release, and reuse are all verified against the factual OS lock, not
against lease state.

Synchronization is by explicit signal lines on the child pipes. Every
wait shares one monotonic scenario deadline; cleanup is registered on an
``ExitStack`` as each resource opens (terminate registered right after
Popen, before the reader thread starts), runs terminate -> close pipes
-> conditional join in that order, and shares one bounded emergency
deadline across all children instead of leaking them.

Low-RAM gate: before anything is spawned, available memory must cover the
project reserve of 768 MiB plus an allowance for both child interpreters.
When it does not, the class skips at once -- it never waits for memory to
free up and never starts a child.

Run from the repository root (identical on Windows and Linux):
``python -B -m unittest -v audit.test_pod_session_lock``
"""

import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    # Children are launched by file path; make project imports work there too.
    sys.path.insert(0, str(REPO_ROOT))

from Scripts.low_ram_monitor import LowRamLimits, LowRamMonitor, LowRamRefusal
from manager.locking import locked

LOCK_NAME = "pod-operator.lock"  # same file name as in manager/pod_api.py
CHILD_FLAG = "--pod-session-lock-child"
SCENARIO_TIMEOUT_S = 60.0
EMERGENCY_GRACE_S = 5.0
RESERVE_MIB = 768
# Lean child interpreters (stdlib + manager.locking only) stay far below this
# allowance; it covers the spawn spike of each of the two processes.
CHILD_ALLOWANCE_MIB = 128
REQUIRED_MIB = RESERVE_MIB + 2 * CHILD_ALLOWANCE_MIB
_EOF = object()


def _child_main(argv):
    """Child protocol: ACQUIRE / RELEASE / DIE (hard exit while holding) / QUIT."""
    if len(argv) != 1:
        print("usage: child <lock-path>", file=sys.stderr, flush=True)
        return 2
    lock_path = Path(argv[0])

    def say(message):
        sys.stdout.write(message + "\n")
        sys.stdout.flush()

    say(f"READY {os.getpid()}")
    held = None
    while True:
        raw = sys.stdin.readline()
        if not raw:
            break
        command = raw.strip()
        if not command:
            continue
        if command == "ACQUIRE":
            if held is not None:
                say("ERROR already-held")
                continue
            context = locked(lock_path, timeout=0)
            try:
                context.__enter__()
            except TimeoutError:
                say("DENIED")
                continue
            held = context
            say(f"ACQUIRED {os.getpid()}")
        elif command == "RELEASE":
            if held is None:
                say("ERROR not-held")
                continue
            held.__exit__(None, None, None)
            held = None
            say("RELEASED")
        elif command == "DIE":
            # Abrupt owner death: exit without leaving the lock context. The
            # OS must drop the lock when this process and its handles end.
            sys.stdout.flush()
            os._exit(42)
        elif command == "QUIT":
            if held is not None:
                held.__exit__(None, None, None)
                held = None
            return 0
        else:
            say("ERROR unknown-command")
    if held is not None:
        held.__exit__(None, None, None)
    return 0


class _ChildProcess:
    """One real child interpreter; every resource is ExitStack-registered at open."""

    def __init__(self, stack, name, lock_path, deadline, emergency):
        self.name = name
        self._deadline = deadline
        self._emergency = emergency
        self._reader_started = False
        # Registered immediately on open, before Popen: if launch fails the
        # handle is still closed by the stack.
        self._stderr_handle = stack.enter_context(
            (lock_path.parent / f"{name}.stderr").open("w+b"))
        env = dict(os.environ)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(REPO_ROOT) if not existing else str(REPO_ROOT) + os.pathsep + existing
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), CHILD_FLAG, str(lock_path)],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        # Terminate/wait cleanup is registered immediately after Popen,
        # before the reader thread is created or started: even if thread
        # startup fails, stack close terminates this child first, then
        # closes pipes (unblocking any reader), then joins conditionally;
        # the stderr handle registered above closes last.
        stack.callback(self._cleanup_child)
        self._lines = queue.Queue()
        self._reader = threading.Thread(
            target=self._pump, name=f"pump-{name}", daemon=True
        )
        self._reader.start()
        self._reader_started = True

    @property
    def pid(self):
        return self.proc.pid

    def _pump(self):
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                self._lines.put(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(_EOF)
            # The reader is the sole owner of stdout: only it may close the
            # pipe it reads from. Closing it from the parent while this
            # thread sits in readline() contends on the buffered-reader
            # lock and can block without bound.
            try:
                self.proc.stdout.close()
            except (OSError, ValueError):
                pass

    def _remaining(self):
        return self._deadline - time.monotonic()

    def send(self, command):
        if self.proc.poll() is not None:
            raise AssertionError(
                f"{self.name} already exited rc={self.proc.poll()}\n{self.stderr_tail()}"
            )
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def await_signal(self, prefix):
        while True:
            remaining = self._remaining()
            if remaining <= 0:
                raise AssertionError(
                    f"scenario deadline passed waiting for {prefix!r} from "
                    f"{self.name}\n{self.stderr_tail()}"
                )
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise AssertionError(
                    f"scenario deadline passed waiting for {prefix!r} from "
                    f"{self.name}\n{self.stderr_tail()}"
                ) from None
            if line is _EOF:
                raise AssertionError(
                    f"{self.name} closed its pipe rc={self.proc.poll()} while "
                    f"waiting for {prefix!r}\n{self.stderr_tail()}"
                )
            if line.startswith(prefix):
                return line
            raise AssertionError(
                f"{self.name}: expected signal {prefix!r}, got {line!r}\n"
                f"{self.stderr_tail()}"
            )

    def wait(self):
        try:
            return self.proc.wait(timeout=max(0.0, self._remaining()))
        except subprocess.TimeoutExpired:
            raise AssertionError(
                f"{self.name} did not exit before the scenario deadline\n"
                f"{self.stderr_tail()}"
            ) from None

    def stderr_tail(self, limit=2000):
        try:
            self._stderr_handle.flush()
            self._stderr_handle.seek(0)
            return self._stderr_handle.read().decode("utf-8", "replace")[-limit:]
        except (OSError, ValueError):
            return ""

    def _emergency_remaining(self):
        # One deadline shared by every child of this scenario: cleanup of
        # all children together stays within EMERGENCY_GRACE_S, however
        # many of them are still alive when the stack closes.
        deadline = self._emergency["deadline"]
        if deadline is None:
            deadline = time.monotonic() + EMERGENCY_GRACE_S
            self._emergency["deadline"] = deadline
        return deadline - time.monotonic()

    def _cleanup_child(self):
        self._terminate_bounded()
        self._close_pipes()
        self._join_reader()

    def _terminate_bounded(self):
        if self.proc.poll() is not None:
            return
        try:
            self.proc.terminate()
        except OSError:
            return
        try:
            self.proc.wait(timeout=max(0.0, self._emergency_remaining()))
            return
        except subprocess.TimeoutExpired:
            pass
        except OSError:
            return
        try:
            self.proc.kill()
            self.proc.wait(timeout=max(0.0, self._emergency_remaining()))
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _join_reader(self):
        # Conditional: never-started readers are skipped, and a still-live
        # reader is joined only within the shared emergency budget (stdin
        # is already closed and a dead child's pipe reaches EOF, so it
        # should end at once).
        if not self._reader_started:
            return
        if self._reader is threading.current_thread():
            return
        remaining = self._emergency_remaining()
        if remaining <= 0:
            return
        self._reader.join(timeout=remaining)

    def _close_pipes(self):
        # stdin is parent-owned and safe to close here. stdout is
        # reader-owned once the reader started (see _pump): the parent
        # must never close it synchronously while the reader may be
        # blocked in readline(). Only a never-started reader falls back
        # to the parent as the closing owner.
        streams = [self.proc.stdin]
        if not self._reader_started:
            streams.append(self.proc.stdout)
        for stream in streams:
            try:
                stream.close()
            except (OSError, ValueError):
                pass


class PodSessionLock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Single immediate probe, no retry and no waiting: below the required
        # memory the whole class skips before any child interpreter starts.
        try:
            LowRamMonitor(LowRamLimits(reserve_mib=REQUIRED_MIB)).preflight()
        except LowRamRefusal as error:
            report = getattr(error, "report", None) or {}
            preflight = report.get("preflight") or {}
            raise unittest.SkipTest(
                f"low RAM: available={preflight.get('available_bytes')} bytes, "
                f"required >= {REQUIRED_MIB} MiB ({RESERVE_MIB} MiB reserve + "
                f"2 x {CHILD_ALLOWANCE_MIB} MiB child allowance); "
                f"reason={error.reason}; no child started, no waiting performed"
            ) from None

    def setUp(self):
        self.root = Path(
            self.enterContext(tempfile.TemporaryDirectory(prefix="pod-session-lock-"))
        )
        self.lock_path = self.root / LOCK_NAME
        self.assertEqual(self.lock_path.name, LOCK_NAME)
        self._stack = self.enterContext(ExitStack())
        self._deadline = time.monotonic() + SCENARIO_TIMEOUT_S
        self._emergency = {"deadline": None}

    def spawn(self, name):
        child = _ChildProcess(self._stack, name, self.lock_path,
                              self._deadline, self._emergency)
        ready = child.await_signal("READY ")
        self.assertEqual(int(ready.split()[1]), child.pid)
        self.assertIsNone(child.proc.poll())
        return child

    def assert_locked_out(self):
        # Factual OS-lock probe from the parent process: a fresh open of the
        # same path must be refused while a child holds the lock.
        with self.assertRaises(TimeoutError):
            with locked(self.lock_path, timeout=0):
                self.fail("parent acquired the operator lock while a child holds it")

    def assert_lock_free(self):
        with locked(self.lock_path, timeout=0):
            pass

    def test_operator_lock_contention_release_and_owner_death(self):
        first = self.spawn("first")
        second = self.spawn("second")
        self.assertNotEqual(first.pid, second.pid)
        self.assertIsNone(first.proc.poll())
        self.assertIsNone(second.proc.poll())

        # Hold: the first process takes the operator lock.
        first.send("ACQUIRE")
        self.assertEqual(int(first.await_signal("ACQUIRED ").split()[1]), first.pid)
        self.assert_locked_out()

        # Denial: the second process is refused on the very same lock file.
        second.send("ACQUIRE")
        self.assertEqual(second.await_signal("DENIED"), "DENIED")
        self.assertIsNone(second.proc.poll())
        self.assert_locked_out()

        # Release: clean release frees the lock, and the contender takes it.
        first.send("RELEASE")
        self.assertEqual(first.await_signal("RELEASED"), "RELEASED")
        self.assert_lock_free()
        second.send("ACQUIRE")
        self.assertEqual(int(second.await_signal("ACQUIRED ").split()[1]), second.pid)
        self.assert_locked_out()

        # Owner death: the holder exits hard without releasing; the OS must
        # drop the lock, the parent probe passes, and the first process can
        # take the same lock again.
        second.send("DIE")
        self.assertEqual(second.wait(), 42)
        self.assert_lock_free()
        first.send("ACQUIRE")
        self.assertEqual(int(first.await_signal("ACQUIRED ").split()[1]), first.pid)
        self.assert_locked_out()
        first.send("RELEASE")
        self.assertEqual(first.await_signal("RELEASED"), "RELEASED")
        self.assert_lock_free()

        first.send("QUIT")
        self.assertEqual(first.wait(), 0)


class _FakeStream:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def write(self, data):
        pass

    def flush(self):
        pass

    def readline(self, *args):
        return ""


class _FakeProc:
    """Stand-in process: terminate may hang (then only kill exits it)."""

    def __init__(self, hang=False):
        self.pid = 424242
        self.stdin = _FakeStream()
        self.stdout = _FakeStream()
        self.hang = hang
        self.exited = False
        self.terminated = False
        self.killed = False
        self.wait_timeouts = []

    def poll(self):
        return 0 if self.exited else None

    def terminate(self):
        self.terminated = True
        if not self.hang:
            self.exited = True

    def kill(self):
        self.killed = True
        self.exited = True

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self.exited:
            return 0
        raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)


class _BlockingStream:
    """stdout stand-in whose close() contends with a blocked readline()."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = False

    def readline(self, *args):
        self.entered.set()
        # Safety bound so a regression fails instead of hanging forever;
        # the test sets release explicitly in its finally block.
        self.release.wait(timeout=30)
        return ""

    def close(self):
        # Real buffered readers take the same lock readline() holds.
        self.release.wait(timeout=30)
        self.closed = True

    def write(self, data):
        pass

    def flush(self):
        pass


class _HungProc:
    """Process whose terminate/kill never finish it (wait always times out)."""

    def __init__(self):
        self.pid = 424243
        self.stdin = _FakeStream()
        self.stdout = _BlockingStream()
        self.terminated = False
        self.killed = False
        self.wait_timeouts = []

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)


class ChildCleanupFake(unittest.TestCase):
    """Cleanup regressions on fakes: no real child process, no load."""

    def setUp(self):
        self.root = Path(
            self.enterContext(tempfile.TemporaryDirectory(prefix="pod-lock-fake-")))
        self.lock_path = self.root / LOCK_NAME
        self.deadline = time.monotonic() + SCENARIO_TIMEOUT_S

    def _bare(self, proc, emergency):
        child = _ChildProcess.__new__(_ChildProcess)
        child.name = "fake"
        child.proc = proc
        child._emergency = emergency
        child._reader_started = False
        return child

    def test_reader_start_failure_still_terminates_child(self):
        fake = _FakeProc()
        captured = {}

        def fake_popen(*args, **kwargs):
            captured.update(kwargs)
            return fake

        stack = ExitStack()
        with patch("subprocess.Popen", side_effect=fake_popen), patch.object(
                threading.Thread, "start",
                side_effect=RuntimeError("no threads")):
            with self.assertRaises(RuntimeError):
                _ChildProcess(stack, "fake", self.lock_path, self.deadline,
                              {"deadline": None})
        stack.close()
        self.assertTrue(fake.terminated)
        self.assertTrue(fake.stdin.closed and fake.stdout.closed)
        self.assertTrue(captured["stderr"].closed)

    def test_cleanup_never_closes_stdout_under_live_reader(self):
        proc = _HungProc()
        stack = ExitStack()
        self.addCleanup(stack.close)
        # Emergency budget already spent: terminate/kill waits and the
        # conditional join must all return without blocking.
        emergency = {"deadline": time.monotonic() - 1.0}
        with patch("subprocess.Popen", return_value=proc):
            child = _ChildProcess(stack, "fake", self.lock_path,
                                  self.deadline, emergency)
        reader = child._reader
        self.assertTrue(proc.stdout.entered.wait(timeout=5))
        try:
            started = time.monotonic()
            child._cleanup_child()
            self.assertLess(time.monotonic() - started, 2.0)
            self.assertTrue(reader.is_alive())
            self.assertTrue(proc.stdin.closed)
            self.assertFalse(proc.stdout.closed)
            self.assertTrue(proc.terminated and proc.killed)
        finally:
            proc.stdout.release.set()
            reader.join(timeout=5)
        self.assertFalse(reader.is_alive())
        # Closed by the reader thread itself, as sole stdout owner.
        self.assertTrue(proc.stdout.closed)

    def test_hanging_children_share_one_emergency_deadline(self):
        emergency = {"deadline": None}
        first_proc, second_proc = _FakeProc(hang=True), _FakeProc(hang=True)
        self._bare(first_proc, emergency)._cleanup_child()
        shared_deadline = emergency["deadline"]
        self.assertIsNotNone(shared_deadline)
        self._bare(second_proc, emergency)._cleanup_child()
        self.assertEqual(emergency["deadline"], shared_deadline)
        for proc in (first_proc, second_proc):
            self.assertTrue(proc.terminated and proc.killed)
            self.assertTrue(proc.wait_timeouts)
            self.assertTrue(all(0.0 <= t <= EMERGENCY_GRACE_S
                                for t in proc.wait_timeouts))
        self.assertLessEqual(second_proc.wait_timeouts[0],
                             first_proc.wait_timeouts[0])


if __name__ == "__main__":
    if sys.argv[1:2] == [CHILD_FLAG]:
        raise SystemExit(_child_main(sys.argv[2:]))
    unittest.main()
