"""Single-use HTTP connections to an owner-verified local WDV3 Server."""

import http.client
from hmac import compare_digest
import math
import re
import socket
import threading
import time
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from typing import Protocol

from .pod_transport import CHUNK, CONTROL_BYTES, HTTPProtocol, INPUT_BYTES, remaining


_KEY = r"Idempotency-Key: [a-f0-9]{32}\r\nX-Input-Probe: [a-f0-9]{32}\r\n"
_PLAN = r"X-Plan-SHA256: [a-f0-9]{64}\r\n"
_JOURNAL = r"X-Journal-Id: [a-f0-9]{32}\r\n"
_ARCHIVE = (_JOURNAL + r"X-Archive-Offset: (?:0|[1-9][0-9]{0,18})\r\n"
            r"X-Archive-SHA256: [a-f0-9]{64}\r\n" + _PLAN)


def _validate(method, path, headers, size, *, blocks=(), bearer=""):
    """Only accept the wire forms emitted by Manager, including operator reads."""
    if not (type(method) is type(path) is type(headers) is str and type(size) is int
            and 0 <= size <= INPUT_BYTES and len(headers) <= 1024):
        raise ValueError("Invalid request")
    if re.fullmatch(r"/v1/jobs/[a-f0-9]{32}/report-preview", path):
        preview = re.fullmatch(r"X-WDV3-Preview: ([a-f0-9]{64})\r\n", headers)
        if not (method == "GET" and size == 0 and type(blocks) is tuple and not blocks
                and preview and not compare_digest(bearer.lower(), preview[1])):
            raise ValueError("Invalid preview request")
        return
    json = f"Content-Type: application/json\r\nContent-Length: {size}\r\n"
    if method == "PUT" and re.fullmatch(r"/v1/inputs/[a-f0-9]{32}", path) and size:
        expected = f"Content-Type: application/octet-stream\r\nContent-Length: {size}\r\n" + _PLAN
    elif method == "POST" and path in ("/v1/jobs", "/v1/environment") and 0 < size <= CONTROL_BYTES:
        expected = (_KEY if path == "/v1/jobs" else "") + json
    elif not size and method == "GET" and path == "/v1/inputs/health":
        expected = _KEY + _PLAN + _JOURNAL + json
    elif not size and method == "GET" and re.fullmatch(r"/v1/jobs/[a-f0-9]{32}/archive", path):
        expected = _ARCHIVE
    elif not size and method == "GET" and re.fullmatch(r"/v1/jobs/[a-f0-9]{32}/first-caption", path):
        expected = ""
    elif not size and ((method == "GET" and re.fullmatch(r"/v1/(health|jobs/[a-f0-9]{32}(/(result|diagnostic))?)", path))
                       or (method == "POST" and re.fullmatch(r"/v1/jobs/[a-f0-9]{32}/cancel", path))):
        expected = json
    else:
        raise ValueError("Invalid request")
    if not re.fullmatch(expected, headers):
        raise ValueError("Invalid headers")


def _interrupt(sock):
    # A per-recv timeout alone lets a trickling peer hold the exchange open.
    with suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


class _Response:
    def __init__(self, response, end):
        self._response = response
        self._end = end
        self.status = response.status

    @property
    def length(self):
        return self._response.length

    def getheader(self, name, default=None):
        return self._response.getheader(name, default)

    def read(self, size):
        # A compressed archive frame may be up to 64 bytes larger than CHUNK.
        if type(size) is not int or not 0 <= size <= CHUNK + 64:
            raise ValueError("Invalid read size")
        remaining(self._end - time.monotonic())
        data = self._response.read(size)
        remaining(self._end - time.monotonic())
        return data


class _VerifyOwner(Protocol):
    """Check the listener alone, then also the established TCP pair."""

    def __call__(self, sock: socket.socket | None = None, /, *, deadline: float) -> None: ...


@dataclass(frozen=True, repr=False, kw_only=True)
class LoopbackTransport(HTTPProtocol):
    port: int
    token: str = field(repr=False)
    node: str
    verify: _VerifyOwner

    def __post_init__(self):
        if not (type(self.port) is int and 0 < self.port <= 65535
                and type(self.token) is str and re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,512}", self.token)
                and type(self.node) is str and re.fullmatch("[a-f0-9]{64}", self.node)
                and callable(self.verify)):
            raise ValueError("Invalid loopback configuration")

    def _upload_seconds(self, deadline):
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise ValueError("Invalid deadline")
        return super()._upload_seconds(deadline)

    @contextmanager
    def response(self, method, path, headers, blocks, size, seconds):
        """Bound socket I/O and check the deadline when callbacks return.

        Socket shutdown cannot interrupt an arbitrary synchronous iterator or
        verifier. Callers must bound their own blocking work.
        """
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds > 60:
            raise ValueError("Invalid timeout")
        end = time.monotonic() + remaining(seconds)
        _validate(method, path, headers, size, blocks=blocks, bearer=self.token)
        with closing(http.client.HTTPConnection("127.0.0.1", self.port)) as conn:
            conn.auto_open = False
            conn.set_debuglevel(0)
            self.verify(deadline=end)
            conn.timeout = remaining(end - time.monotonic())
            conn.connect()
            if conn.sock is None:
                raise ConnectionError("Missing loopback socket")
            self.verify(conn.sock, deadline=end)
            timer = threading.Timer(remaining(end - time.monotonic()), _interrupt, (conn.sock,))
            timer.start()
            try:
                conn.putrequest(method, path, skip_accept_encoding=True)
                conn.putheader("Authorization", "Bearer " + self.token)
                conn.putheader("Connection", "close")
                for line in headers.splitlines():
                    conn.putheader(*line.split(": ", 1))
                remaining(end - time.monotonic())
                conn.endheaders()
                remaining(end - time.monotonic())
                source = iter(blocks)
                while True:
                    remaining(end - time.monotonic())
                    try:
                        block = next(source)
                    except StopIteration:
                        break
                    remaining(end - time.monotonic())
                    if type(block) is not bytes or len(block) > min(size, CHUNK):
                        raise ValueError("Invalid block")
                    if block:
                        conn.send(block)
                        size -= len(block)
                remaining(end - time.monotonic())
                if size:
                    raise OSError("Short input")
                try:
                    reply = conn.getresponse()
                except http.client.HTTPException:
                    # BadStatusLine and similar exceptions can echo arbitrary peer bytes.
                    raise OSError("Invalid HTTP response") from None
                with reply as response:
                    remaining(end - time.monotonic())
                    if 300 <= response.status < 400:
                        raise OSError("Redirect rejected")
                    yield _Response(response, end)
                    remaining(end - time.monotonic())
            finally:
                timer.cancel()
