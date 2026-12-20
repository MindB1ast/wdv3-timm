"""Operator-owned Linux/CUDA only. Reconcile jobs before closing the session."""
from dataclasses import asdict, dataclass
import json
import re
import secrets
import subprocess
import time

from manager.optimizer_contract import validate_profile
from manager.pod_client import canonical
from manager.pod_local import _LIMIT, _bounded, _exchange
from manager.pod_transport import SSHTransport
from wdv3_server.contract import PROTOCOL, Plan, digest, is_hex, require
from wdv3_server.manifest import LIMITS, Memory, Original, schedule


def _command(root):
    # Only the operator's canonical install prefix enters the remote shell.
    require(type(root) is str and len(root) <= 1024
            and re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", root))
    app = root + "/standalone/app"
    python = root + "/wdv3-venv/bin/python"
    paths = (app, app + "/wdv3_server/standalone.py", python,
             root + "/wdv3-venv/pyvenv.cfg", root + "/sessions",
             root + "/models/wd", root + "/models/yolo")
    return (
        "set -eu; umask 077; test \"$(/usr/bin/id -u)\" -ne 0; "
        f'for p in {" ".join(paths)}; do test "$(/usr/bin/realpath -e -- "$p")" = "$p"; done; '
        f"test -f {python}; test -x {python}; test -f {root}/wdv3-venv/pyvenv.cfg; "
        f"cd {app}; exec /usr/bin/env -i HOME={root} PATH=/usr/bin:/bin "
        f"{python} -E -s -B -m wdv3_server.standalone remote"
    )


def _plan(config, root, versions):
    require(type(config) is dict and config.keys() == {
        "session_id", "generation", "device", "directory", "wd_models", "yolo_models",
        "workspace", "entries", "profile"})
    sid, gen = config["session_id"], config["generation"]
    require(is_hex(sid) and type(gen) is int and 0 < gen < 2**63
            and config["device"] == "cuda"
            and config["directory"] == f"{root}/sessions/{sid}-{gen}"
            and config["wd_models"] == root + "/models/wd"
            and config["yolo_models"] == root + "/models/yolo")
    memory = Memory(**config["workspace"])
    require(memory.ram > 0 and memory.vram > 0 and type(config["entries"]) is list)
    entries = tuple(Original(**row) for row in config["entries"])
    require([asdict(e) for e in entries] == config["entries"])
    profile = validate_profile(config["profile"])
    tagger = profile["tagger"]
    require(is_hex(tagger["weights_sha256"], 64))
    names = [tagger["model"]]
    for detector in profile["detectors"]:
        if detector["enabled"]:
            require(detector["kind"] == "yolo" and is_hex(detector["model_sha256"], 64))
            names.append(detector["model_path"])
    for name in names:
        require(all(part not in ("", ".", "..") and "\\" not in part and ":" not in part
                    for part in name.split("/")))
    return Plan(PROTOCOL, sid, gen, "tag", "ordinary", None,
                tuple(e.commitment for e in entries), schedule(entries), digest([profile]),
                LIMITS, versions, tagger["labels_sha256"])


@dataclass(frozen=True, repr=False)
class _Channel(SSHTransport):
    expected_node: str
    owner: "StandaloneSSHServer"

    def launch_command(self):
        require(self.node == self.expected_node)
        args = super().command()
        # Keep the exact SSH pin/options of the API tunnel; replace only -W.
        require(args[-3:-1] == ["-W", "127.0.0.1:8189"])
        return [*args[:-3], args[-1], self.owner._command]

    def command(self):
        self.owner._verify(self)
        return super().command()

    def _before_write(self):
        self.owner._verify(self)

    def put(self, ref, plan, size, blocks, deadline):
        self.owner._verify(self)
        require(self.owner.plan is not None and plan == self.owner.plan.sha256)
        return super().put(ref, plan, size, blocks, deadline)


class StandaloneSSHServer:
    """Serial, one active launch. A lost remote exit status blocks reuse."""

    def __init__(self, *, host, user, ssh_port, identity, known_hosts, root,
                 expected_node, versions_sha256, timeout=60):
        require(is_hex(expected_node, 64) and is_hex(versions_sha256, 64)
                and type(timeout) in (int, float) and 0 < timeout <= 600)
        self._command = _command(root)
        self._root = root
        self._versions = versions_sha256
        self._endpoint = (host, user, ssh_port, 8189, identity, known_hosts)
        self._expected_node = expected_node
        self._timeout = timeout
        self._generations = {}
        self._proc = self._channel = None
        self.transport = self.node = self.plan = None

    def _verify(self, channel):
        if (channel is not self._channel or self._proc is None
                or self._proc.poll() is not None or channel.node != self._expected_node):
            raise RuntimeError("standalone SSH session unavailable")

    def verify(self):
        require(self.transport is not None)
        self._verify(self.transport)

    def start(self, config):
        require(self._proc is None)
        # Freeze the exact bytes used for admission before opening SSH.
        token = secrets.token_hex(32)
        line = canonical(dict(token=token, config=config)) + b"\n"
        require(len(line) <= _LIMIT)
        plan = _plan(json.loads(line)["config"], self._root, self._versions)
        sid, gen = plan.session_id, plan.generation
        require(gen > self._generations.get(sid, 0))
        channel = _Channel(*self._endpoint, token, self._expected_node, self)
        args = channel.launch_command()
        end = time.monotonic() + self._timeout
        proc = self._proc = subprocess.Popen(
            args, shell=False, close_fds=True,
            bufsize=0, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._generations[sid] = gen
        self._channel = channel
        try:
            self._verify(channel)
            ready = _bounded(end, lambda: _exchange(proc, line))
            require(type(ready) is dict and type(ready.get("pid")) is int
                    and 0 < ready["pid"] < 2**32 and is_hex(ready.get("journal_id"))
                    and type(ready.get("generation")) is int and type(ready.get("port")) is int
                    and ready == dict(pid=ready["pid"], port=8189, session_id=sid,
                                      generation=gen, journal_id=ready["journal_id"],
                                      device="cuda", versions_sha256=self._versions,
                                      plan_sha256=plan.sha256))
            health = _bounded(end, lambda: channel.request("GET", "/v1/health"))
            require(type(health) is dict and health.get("ready") is True
                    and type(health.get("generation")) is int
                    and health == dict(protocol=PROTOCOL, session_id=sid, generation=gen,
                                       journal_id=ready["journal_id"], ready=True))
            self._verify(channel)
            if time.monotonic() >= end:
                raise TimeoutError
            self.transport, self.node, self.plan = channel, self._expected_node, plan
            return ready
        except BaseException as exc:
            self.close()
            if isinstance(exc, TimeoutError):
                raise TimeoutError("standalone SSH startup timed out") from None
            if isinstance(exc, Exception):
                raise RuntimeError("standalone SSH startup refused") from None
            raise

    def close(self):
        self.transport = self.node = self.plan = self._channel = None
        proc = self._proc
        if proc is None:
            return
        end = time.monotonic() + self._timeout

        def finish():
            proc.stdin.close()  # EOF, never signal a remote PID
            proc.stdout.close()
            return proc.wait(timeout=max(0, end - time.monotonic()))

        try:
            if _bounded(end, finish) == 0:
                self._proc = None
                return
        except (RuntimeError, TimeoutError):
            if proc.poll() is None:
                proc.kill()  # only our local SSH client; remote outcome unknown
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        raise RuntimeError("standalone SSH exit unconfirmed") from None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
