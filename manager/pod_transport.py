"""Shared bounded HTTP protocol and OpenSSH direct-tcpip transport."""

import hashlib
import http.client
import json
import re
import secrets
import subprocess
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

RESULT_BYTES = 60 * 1024
CONTROL_BYTES = 64 * 1024
INPUT_BYTES = 32 * 1024 * 1024
CHUNK = 64 * 1024
_deadline = ContextVar("pod_request_deadline", default=None)


@contextmanager
def submit_budget(session=None):
    # Leave five seconds for Manager/Dot framing, scheduling and teardown.
    end = time.monotonic() + (20 if session is None else min(20, session.deadline - time.time()))
    token = _deadline.set(min(_deadline.get() or end, end))
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining(seconds):
    end = _deadline.get()
    if end is not None:
        seconds = min(seconds, end - time.monotonic())
    if seconds <= 0:
        raise TimeoutError
    return seconds


class InvalidResult(Exception):
    pass


class Conflict(Exception):
    pass


class InputsMissing(Exception):
    """Verified pre-insertion rejection of this particular exchange."""


class _Precondition(Exception):
    pass


class Transport(Protocol):
    @property
    def node(self) -> str: ...

    def request(self, method: str, path: str, body: bytes = b"", key: str = "") -> dict: ...

    def put(self, ref: str, plan: str, size: int, blocks: Iterable[bytes], deadline: float) -> None: ...


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


class _Pipe:
    def __init__(self, stream):
        self.stream = stream

    def makefile(self, mode):
        return self.stream


class HTTPProtocol:
    """Transports supply a single-use response context for each exchange."""

    def request(self, method, path, body=b"", key=""):
        probe = path == "/v1/inputs/health"
        if not (re.fullmatch(r"GET /v1/(health|inputs/health|jobs/[a-f0-9]{32}(/(result|diagnostic))?)"
                             r"|POST /v1/jobs(/[a-f0-9]{32}/cancel)?", f"{method} {path}")
                and (not path.endswith("/diagnostic") or not body)
                and (bool(re.fullmatch("[a-f0-9]{32}", key)) if probe or path == "/v1/jobs" else not key)):
            raise ValueError("Invalid request")
        original = body
        headers = ""
        if key:
            nonce = secrets.token_hex(16)
            headers += f"Idempotency-Key: {key}\r\nX-Input-Probe: {nonce}\r\n"
        if probe:
            data = json.loads(body, object_pairs_hook=unique)
            if not (re.fullmatch("[a-f0-9]{64}", data["plan_sha256"])
                    and re.fullmatch("[a-f0-9]{32}", data["journal_id"])):
                raise ValueError("Invalid input probe")
            headers += f"X-Plan-SHA256: {data['plan_sha256']}\r\nX-Journal-Id: {data['journal_id']}\r\n"
            body = b""
        headers += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        try:
            return self._exchange(method, path, headers, (body,), len(body), 10)
        except _Precondition as exc:
            if key:
                from wdv3_server.contract import digest
                data = json.loads(original, object_pairs_hook=unique)
                proof = digest([data["journal_id"], data["plan_sha256"], key, nonce])
                if exc.args == ({"not_submitted": proof},):
                    raise InputsMissing from None
            raise InvalidResult from None

    def put(self, ref, plan, size, blocks, deadline):
        if not (re.fullmatch("[a-f0-9]{32}", ref) and re.fullmatch("[a-f0-9]{64}", plan)
                and type(size) is int and 0 < size <= INPUT_BYTES):
            raise ValueError("Invalid input request")
        seconds = self._upload_seconds(deadline)
        if seconds <= 0:
            raise TimeoutError
        headers = (f"Content-Type: application/octet-stream\r\nContent-Length: {size}\r\n"
                   f"X-Plan-SHA256: {plan}\r\n")
        self._exchange("PUT", "/v1/inputs/" + ref, headers, blocks, size, seconds)

    def _upload_seconds(self, deadline):
        return min(60, deadline - time.monotonic())

    def _exchange(self, method, path, headers, blocks, size, seconds):
        with self.response(method, path, headers, blocks, size, seconds) as response:
            if response.status == 409:
                raise Conflict
            if method == "PUT":
                if response.status != 204:
                    raise OSError("Upload rejected")
                return
            if response.status not in (200, 201, 202, 412):
                raise OSError("Unavailable")
            limit = RESULT_BYTES if path.endswith("/result") else CONTROL_BYTES
            raw = response.read(limit + 1)
            if len(raw) > limit:
                raise InvalidResult
            if response.length:
                raise ValueError("Invalid response size")
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
            if response.status == 412:
                raise _Precondition(data)
            return data


@dataclass(frozen=True, repr=False)
class SSHTransport(HTTPProtocol):
    host: str
    user: str
    ssh_port: int
    api_port: int
    identity: Path
    known_hosts: Path
    token: str = field(repr=False)

    def __post_init__(self):
        if not (re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", self.host)
                and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", self.user)
                and all(type(p) is int and 0 < p <= 65535 for p in (self.ssh_port, self.api_port))
                and re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,512}", self.token)
                and all(p.is_absolute() and not re.search(r'[%$"\r\n]', str(p))
                        for p in (self.identity, self.known_hosts))):
            raise ValueError("Invalid tunnel configuration")

    @property
    def node(self):
        # Dedicated operator-owned file, exactly one pinned key, no trust-on-first-use.
        host = self.host if self.ssh_port == 22 else f"[{self.host}]:{self.ssh_port}"
        pin = self.known_hosts.read_text("ascii").strip()
        if not re.fullmatch(re.escape(host) + r" ssh-ed25519 [A-Za-z0-9+/]+=*", pin):
            raise ValueError("Invalid host pin")
        return hashlib.sha256(f"{self.user}@{pin}:{self.api_port}".encode()).hexdigest()

    def command(self):
        return [
            "ssh", "-F", "none", "-T", "-a", "-x", "-oBatchMode=yes",
            "-oIdentitiesOnly=yes", "-oIdentityAgent=none", "-oStrictHostKeyChecking=yes",
            "-oGlobalKnownHostsFile=none", "-oUpdateHostKeys=no", "-oConnectTimeout=5",
            f'-oUserKnownHostsFile="{self.known_hosts.as_posix()}"',
            "-i", str(self.identity), "-p", str(self.ssh_port),
            "-W", f"127.0.0.1:{self.api_port}", f"{self.user}@{self.host}",
        ]

    def _before_write(self):
        """Configured clients also recheck their lease after spawning SSH."""

    @contextmanager
    def response(self, method, path, headers, blocks, size, seconds):
        end = time.monotonic() + remaining(seconds)
        head = (f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{self.api_port}\r\n"
                f"Authorization: Bearer {self.token}\r\nConnection: close\r\n{headers}\r\n")
        with subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as proc:
            timeout = None
            try:
                self._before_write()
                timeout = threading.Timer(remaining(end - time.monotonic()), proc.kill)
                timeout.start()
                remaining(end - time.monotonic())
                proc.stdin.write(head.encode("ascii"))
                for block in blocks:
                    if type(block) is not bytes or len(block) > min(size, CHUNK):
                        raise ValueError("Invalid block")
                    if proc.stdin.write(block) != len(block):
                        raise OSError("Short write")
                    size -= len(block)
                if size:
                    raise OSError("Short input")
                proc.stdin.flush()
                with http.client.HTTPResponse(_Pipe(proc.stdout)) as response:
                    response.begin()
                    yield response
            finally:
                if timeout is not None:
                    timeout.cancel()
                proc.kill()
