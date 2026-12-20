"""Validated webhook transport for MCP Events callback delivery (task 5.2).

Synchronous transport (stdlib by default, optional dnspython for DoH) implementing callback verification and
signed delivery required by https://developers.openai.com/plugins/build/mcp-events.md
and the ``add-dot-task-bridge`` spec:

* HTTPS only, no credentials/fragment, no redirects, no proxies (connections
  are dialled directly to validated IP addresses; proxy environment variables
  are never consulted).
* DNS is resolved at connection time, every resolved address must be public,
  and the connection is dialled to the validated IP while the original
  hostname is preserved for TLS SNI/certificate verification (anti-rebinding).
* ``whsec_`` secrets must base64-decode (canonically) to 24-64 bytes.
* Verification sends a fresh single-use random challenge signed with
  Standard Webhooks; the echoed challenge is compared in constant time.
* Deliveries are signed per Standard Webhooks (``v1,`` HMAC-SHA256 over
  ``id.timestamp.body``); during secret rotation both the current and the
  previous secret sign (space-separated signatures).

All failures raise :class:`WebhookError` carrying only a safe categorical
``reason`` code; exception text never contains the URL, secret, body, or
underlying OS error text. ``deliver_event`` returns the HTTP status for any
non-redirect response (including 4xx/5xx) so the caller owns retry policy.

Reason codes: ``invalid_url``, ``invalid_secret``, ``invalid_event_id``,
``invalid_body``, ``payload_too_large``, ``invalid_timeout``,
``invalid_subscription``, ``dns_failed``, ``non_public_address``,
``connect_failed``, ``tls_failed``, ``timeout``, ``redirect``,
``http_error``, ``challenge_failed``, ``response_too_large``,
``protocol_error``, ``transport_error``.

The ``resolver``/``dialer``/``tls_wrap`` keyword arguments are the injection
points used by offline tests. They are synchronous callables; the overall
deadline is checked before/after each phase but a blocking custom callable
cannot be interrupted from within.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import math
import os
import secrets
import socket
import ssl
import time
from collections.abc import Callable, Iterable
from urllib.parse import urlsplit

__all__ = ["WebhookError", "verify_callback", "deliver_event"]

MAX_EVENT_BODY_BYTES = 256 * 1024
MAX_RESPONSE_BODY_BYTES = 16 * 1024
MAX_HEADER_BYTES = 64 * 1024
MAX_URL_CHARS = 2048
MAX_EVENT_ID_CHARS = 512
MAX_RESOLVED_ADDRESSES = 64
MAX_TIMEOUT_SECONDS = 120.0
_SECRET_PREFIX = "whsec_"
_SECRET_MIN_BYTES = 24
_SECRET_MAX_BYTES = 64

# Callable shapes (injection points; defaults use stdlib).
Resolver = Callable[[str, int], Iterable[object]]
Dialer = Callable[[str, int, float], object]
TlsWrap = Callable[[object, str, float], object]


class WebhookError(Exception):
    """Webhook transport failure with a safe categorical ``reason`` code.

    For ``non_public_address`` only, ``host_class``/``blocked_classes`` carry
    fixed category labels (never the raw hostname or addresses) so callers
    can journal safe diagnostics without weakening the block.
    """

    def __init__(
        self,
        reason: str,
        *,
        status: int | None = None,
        host_class: str | None = None,
        blocked_classes: tuple[str, ...] = (),
        phase: str | None = None,
        ip_family: str = "none",
        candidate_index: int = 0,
        candidate_count: int = 0,
        phase_elapsed_ms: int = 0,
    ) -> None:
        self.reason = reason
        self.status = status
        self.host_class = host_class
        self.blocked_classes = blocked_classes
        # Fixed phase-diagnostic categories only (no names/addresses).
        self.phase = phase
        self.ip_family = ip_family
        self.candidate_index = candidate_index
        self.candidate_count = candidate_count
        self.phase_elapsed_ms = phase_elapsed_ms
        super().__init__(reason)


def _fail(
    reason: str,
    *,
    status: int | None = None,
    host_class: str | None = None,
    blocked_classes: tuple[str, ...] = (),
    phase: str | None = None,
    ip_family: str = "none",
    candidate_index: int = 0,
    candidate_count: int = 0,
    phase_elapsed_ms: int = 0,
) -> None:
    raise WebhookError(
        reason,
        status=status,
        host_class=host_class,
        blocked_classes=blocked_classes,
        phase=phase,
        ip_family=ip_family,
        candidate_index=candidate_index,
        candidate_count=candidate_count,
        phase_elapsed_ms=phase_elapsed_ms,
    )


def _host_class(hostname: str) -> str:
    host = hostname.lower().rstrip(".")
    if host == "api.openai.com":
        return "api_openai_com"
    if host == "chatgpt.com":
        return "chatgpt_com"
    if host.endswith(".openai.com"):
        return "sub_openai_com"
    if host.endswith(".chatgpt.com"):
        return "sub_chatgpt_com"
    if host == "openai.org" or host.endswith(".openai.org"):
        return "openai_org"
    return "other_host"


def _blocked_class(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip in ipaddress.ip_network("198.18.0.0/15"):
        return "fake_ip_198_18_15"
    if ip.is_loopback:
        return "loopback"
    if isinstance(ip, ipaddress.IPv6Address) and ip in ipaddress.ip_network("fc00::/7"):
        return "ipv6_ula"
    if ip.is_private:
        return "private"
    return "special_other"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

_BLOCKED_V4 = tuple(
    ipaddress.ip_network(net)
    for net in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "255.255.255.255/32",
    )
)
_BLOCKED_V6 = tuple(
    ipaddress.ip_network(net)
    for net in (
        "::/128",
        "::1/128",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "100::/64",
        "2001::/23",
        "2001:db8::/32",
        "2002::/16",
        "3fff::/20",
        "fc00::/7",
        "fe80::/10",
        "ff00::/8",
    )
)
_GLOBAL_V6 = ipaddress.ip_network("2000::/3")


def _is_public_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    blocked = _BLOCKED_V4 if isinstance(ip, ipaddress.IPv4Address) else _BLOCKED_V6
    if any(ip in net for net in blocked):
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip not in _GLOBAL_V6:
        return False
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _decode_secret(secret: str) -> bytes:
    if not isinstance(secret, str) or not secret.startswith(_SECRET_PREFIX):
        _fail("invalid_secret")
    payload = secret[len(_SECRET_PREFIX) :]
    if not payload or any(ch.isspace() for ch in payload):
        _fail("invalid_secret")
    try:
        key = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        _fail("invalid_secret")
    # Canonical standard base64 only (padded, no urlsafe alphabet), so a
    # stripped-padding or rewrapped variant cannot be accepted silently.
    if base64.b64encode(key).decode("ascii") != payload:
        _fail("invalid_secret")
    if not (_SECRET_MIN_BYTES <= len(key) <= _SECRET_MAX_BYTES):
        _fail("invalid_secret")
    return key


def _check_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        _fail("invalid_timeout")
    value = float(timeout)
    if not math.isfinite(value) or value <= 0 or value > MAX_TIMEOUT_SECONDS:
        _fail("invalid_timeout")
    return value


def _check_header_token(value: str, reason: str, *, max_chars: int) -> None:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > max_chars
        or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value)
    ):
        _fail(reason)


class _Target:
    def __init__(self, url: str) -> None:
        if not isinstance(url, str) or not url or len(url) > MAX_URL_CHARS:
            _fail("invalid_url")
        if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url) or "\\" in url:
            _fail("invalid_url")
        try:
            parts = urlsplit(url)
        except ValueError:
            _fail("invalid_url")
        if parts.scheme != "https" or not parts.hostname:
            _fail("invalid_url")
        if parts.username is not None or parts.password is not None:
            _fail("invalid_url")
        if parts.fragment or "#" in url:
            _fail("invalid_url")
        try:
            port = parts.port
        except ValueError:
            _fail("invalid_url")
        if port is not None and not (1 <= port <= 65535):
            _fail("invalid_url")
        self.port = port or 443
        self.explicit_port = port
        hostname = parts.hostname
        try:
            ip_literal = ipaddress.ip_address(hostname)
        except ValueError:
            ip_literal = None
        if ip_literal is not None:
            self.host_for_resolver = hostname
            self.sni = hostname
            self.host_header = f"[{hostname}]" if ":" in hostname else hostname
        else:
            try:
                self.host_for_resolver = hostname.encode("idna").decode("ascii")
            except (UnicodeError, ValueError):
                _fail("invalid_url")
            if not self.host_for_resolver:
                _fail("invalid_url")
            self.sni = self.host_for_resolver
            self.host_header = self.host_for_resolver
        if self.explicit_port is not None and self.explicit_port != 443:
            self.host_header = f"{self.host_header}:{self.explicit_port}"
        path = parts.path or "/"
        target = f"{path}?{parts.query}" if parts.query else path
        try:
            target.encode("ascii")
        except UnicodeEncodeError:
            _fail("invalid_url")
        self.request_target = target


def _signatures(keys: list[bytes], message_id: str, timestamp: str, body: bytes) -> str:
    signed = f"{message_id}.{timestamp}.".encode("utf-8") + body
    parts = []
    seen: set[bytes] = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        digest = hmac.digest(key, signed, hashlib.sha256)
        parts.append("v1," + base64.b64encode(digest).decode("ascii"))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Default resolver / dialer / TLS (all replaceable in tests)
# ---------------------------------------------------------------------------


def _default_resolver(host: str, port: int) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        raw = sockaddr[0]
        if raw not in seen:
            seen.add(raw)
            addresses.append(ipaddress.ip_address(raw))
    return addresses


def _default_dialer(ip: str, port: int, timeout: float) -> socket.socket:
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect((ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port))
    except BaseException:
        sock.close()
        raise
    return sock


def _default_tls_wrap(sock: object, hostname: str, timeout: float) -> object:
    sock.settimeout(timeout)  # type: ignore[attr-defined]
    context = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH)
    return context.wrap_socket(sock, server_hostname=hostname)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Minimal HTTP/1.1 over the validated socket (no redirects, no proxies)
# ---------------------------------------------------------------------------


class _Reader:
    def __init__(self, sock: object, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline
        self._buf = bytearray()
        self._eof = False

    def _remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            _fail("timeout")
        return remaining

    def _fill(self) -> bool:
        if self._eof:
            return False
        try:
            self._sock.settimeout(self._remaining())  # type: ignore[attr-defined]
            chunk = self._sock.recv(65536)  # type: ignore[attr-defined]
        except (socket.timeout, TimeoutError):
            _fail("timeout")
        except OSError:
            _fail("transport_error")
        if not chunk:
            self._eof = True
            return False
        self._buf.extend(chunk)
        return True

    def read_until(self, separator: bytes, limit: int) -> bytes:
        while True:
            index = self._buf.find(separator)
            if index >= 0:
                end = index + len(separator)
                data = bytes(self._buf[:end])
                del self._buf[:end]
                return data
            if len(self._buf) > limit:
                _fail("protocol_error")
            if not self._fill():
                _fail("protocol_error")

    def read_exact(self, count: int) -> bytes:
        while len(self._buf) < count:
            if not self._fill():
                _fail("protocol_error")
        data = bytes(self._buf[:count])
        del self._buf[:count]
        return data

    def read_line(self, limit: int = MAX_HEADER_BYTES) -> bytes:
        return self.read_until(b"\r\n", limit)

    def read_to_eof(self, limit: int) -> bytes:
        while not self._eof:
            if len(self._buf) > limit:
                _fail("response_too_large")
            self._fill()
        if len(self._buf) > limit:
            _fail("response_too_large")
        data = bytes(self._buf)
        self._buf.clear()
        return data

    def read_chunked_body(self, limit: int) -> bytes:
        out = bytearray()
        while True:
            line = self.read_line()
            try:
                size = int(line.strip().split(b";", 1)[0], 16)
            except ValueError:
                _fail("protocol_error")
            if size < 0:
                _fail("protocol_error")
            if size == 0:
                while True:
                    trailer = self.read_line()
                    if trailer == b"\r\n":
                        break
                return bytes(out)
            if len(out) + size > limit:
                _fail("response_too_large")
            out.extend(self.read_exact(size))
            if self.read_exact(2) != b"\r\n":
                _fail("protocol_error")


def _parse_head(head: bytes) -> tuple[int, dict[str, str]]:
    lines = head.decode("iso-8859-1").split("\r\n")
    parts = lines[0].split()
    if len(parts) < 2 or not parts[0].startswith("HTTP/"):
        _fail("protocol_error")
    try:
        status = int(parts[1])
    except ValueError:
        _fail("protocol_error")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if not line:
            continue
        name, separator, value = line.partition(":")
        if not separator:
            _fail("protocol_error")
        key = name.strip().lower()
        headers[key] = f"{headers[key]},{value.strip()}" if key in headers else value.strip()
    return status, headers


def _doh_exchange(server: str, wire: bytes, deadline: float) -> bytes:
    def left() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return remaining

    request = (
        f"POST /dns-query HTTP/1.1\r\nHost: {server}\r\n"
        "Accept: application/dns-message\r\nContent-Type: application/dns-message\r\n"
        f"Content-Length: {len(wire)}\r\nConnection: close\r\n\r\n"
    ).encode("ascii") + wire
    context = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH)
    with _default_dialer(server, 443, left()) as raw:
        raw.settimeout(left())
        with context.wrap_socket(raw, server_hostname=server) as sock:
            sock.settimeout(left())
            sock.sendall(request)
            reader = _Reader(sock, deadline)
            head = reader.read_until(b"\r\n\r\n", MAX_HEADER_BYTES)
            status, headers = _parse_head(head)
            if (status != 200 or len(head) > MAX_HEADER_BYTES
                    or headers.get("content-type", "").lower() != "application/dns-message"
                    or "content-encoding" in headers):
                raise ValueError
            if "transfer-encoding" in headers:
                if headers["transfer-encoding"].lower() != "chunked" or "content-length" in headers:
                    raise ValueError
                return reader.read_chunked_body(MAX_RESPONSE_BODY_BYTES)
            length = headers.get("content-length", "")
            if not length.isascii() or not length.isdecimal() or int(length) > MAX_RESPONSE_BODY_BYTES:
                raise ValueError
            return reader.read_exact(int(length))


def _doh_resolver(host: str, deadline: float) -> list[str]:
    if "%" in host:
        raise ValueError
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        pass

    start = time.monotonic()
    end = min(deadline, start + 4.0)
    primary_end = start + (end - start) / 2
    from . import _doh  # optional, never needed by the system resolver

    def request(server: str, wire: bytes, limit: float) -> bytes:
        if time.monotonic() >= limit:
            raise TimeoutError
        try:
            return _doh_exchange(server, wire, limit)
        except WebhookError as exc:
            if exc.reason == "timeout":
                raise TimeoutError from None
            if exc.reason == "transport_error":
                raise OSError from None
            raise ValueError from None

    backup = False

    def exchange(wire: bytes) -> bytes:
        nonlocal backup
        # Never discard a DNS answer to try a more permissive resolver.
        if not backup:
            try:
                return request("1.1.1.1", wire, primary_end)
            except OSError:
                backup = True
        return request("8.8.8.8", wire, end)

    addresses = _doh.resolve(host, exchange)
    if time.monotonic() >= end:
        raise TimeoutError
    return addresses


class PhaseTracker:
    """Thread-safe per-call snapshot of the transport's current phase.

    One instance per call (never shared/global). ``deadline_monotonic`` is
    the caller's single absolute deadline; the transport never sends after
    it and reports this snapshot when an outer timer fires first.
    """

    def __init__(self, deadline_monotonic: float):
        import threading

        self.deadline_monotonic = deadline_monotonic
        self._lock = threading.Lock()
        self._phase = "dns"
        self._family = "none"
        self._index = 0
        self._count = 0
        self._phase_start = time.monotonic()
        self.started = False

    def update(self, phase, family=None, index=None, count=None):
        with self._lock:
            self._phase = phase
            self._phase_start = time.monotonic()
            self.started = True
            if family is not None:
                self._family = family
            if index is not None:
                self._index = index
            if count is not None:
                self._count = count

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "phase": self._phase,
                "ip_family": self._family,
                "candidate_index": self._index,
                "candidate_count": self._count,
                "phase_elapsed_ms": max(
                    0, int((time.monotonic() - self._phase_start) * 1000)
                ),
                "started": self.started,
            }

    def expired(self) -> bool:
        return time.monotonic() >= self.deadline_monotonic


def _round_trip(
    target: _Target,
    body: bytes,
    headers: list[tuple[str, str]],
    *,
    timeout: float,
    want_body: bool,
    resolver: Resolver | None,
    dialer: Dialer | None,
    tls_wrap: TlsWrap | None,
    tracker: PhaseTracker | None = None,
) -> tuple[int, bytes]:
    deadline = time.monotonic() + timeout
    if tracker is not None:
        # One absolute boundary from the caller's start: a late-starting
        # transport thread can never send past the caller's deadline.
        deadline = min(deadline, tracker.deadline_monotonic)
    # Phase diagnostics state (fixed categories only).
    state: dict = {
        "phase": "dns",
        "phase_start": time.monotonic(),
        "family": "none",
        "index": 0,
        "count": 0,
    }

    def elapsed_ms() -> int:
        return max(0, int((time.monotonic() - state["phase_start"]) * 1000))

    def fail(reason: str, *, status: int | None = None) -> None:
        _fail(
            reason,
            status=status,
            phase=state["phase"],
            ip_family=state["family"],
            candidate_index=state["index"],
            candidate_count=state["count"],
            phase_elapsed_ms=elapsed_ms(),
        )

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            fail("timeout")
        return left

    def set_phase(phase: str, family: str | None = None, index: int | None = None) -> None:
        state["phase"] = phase
        state["phase_start"] = time.monotonic()
        if family is not None:
            state["family"] = family
        if index is not None:
            state["index"] = index
        if tracker is not None:
            tracker.update(phase, family, index, state["count"])

    if tracker is not None:
        tracker.update("dns", "none", 0, 0)
    # Resolve once at connection time; every address must be public before
    # anything is dialled. The validated IP is dialled directly afterwards,
    # so a rebinding DNS answer cannot redirect the connection elsewhere.
    if resolver is None and os.environ.get("DOT_BRIDGE_DOH") == "1":
        # Leave the exception handler before raising the public error: even
        # a formatted traceback must not expose DNS names or TLS peer details.
        reason = None
        try:
            addresses = _doh_resolver(target.host_for_resolver, deadline)
        except TimeoutError:
            reason = "timeout"
        except Exception:
            reason = "dns_failed"
        if reason:
            fail(reason)
    else:
        try:
            addresses = list((resolver or _default_resolver)(target.host_for_resolver, target.port))
        except WebhookError:
            raise
        except Exception:
            fail("dns_failed")
    if time.monotonic() >= deadline:
        fail("timeout")
    if not addresses or len(addresses) > MAX_RESOLVED_ADDRESSES:
        fail("dns_failed")
    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for entry in addresses:
        try:
            ip = entry if isinstance(entry, (ipaddress.IPv4Address, ipaddress.IPv6Address)) else ipaddress.ip_address(str(entry))
        except ValueError:
            fail("dns_failed")
        ips.append(ip)
    state["count"] = len(ips)
    if tracker is not None:
        tracker.update(state["phase"], state["family"], state["index"], state["count"])
    blocked = [
        _blocked_class(ip) for ip in ips if not _is_public_address(ip)
    ]
    if blocked:
        _fail(
            "non_public_address",
            host_class=_host_class(target.sni),
            blocked_classes=tuple(sorted(set(blocked))),
        )

    resolve_fn = dialer or _default_dialer
    wrap_fn = tls_wrap or _default_tls_wrap
    sock: object = None
    last_reason = "connect_failed"
    last_info: tuple[str, str, int, int, int] | None = None
    families = {"v6" if ip.version == 6 else "v4" for ip in ips}
    for index, ip in enumerate(ips, start=1):
        family = "v6" if ip.version == 6 else "v4"
        now = time.monotonic()
        left = deadline - now
        if left <= 0:
            last_reason = "timeout"
            last_info = (state["phase"], family, index, len(ips), elapsed_ms())
            break
        # Fair share: this candidate may use only its slice of the remaining
        # budget, so a hanging first IP cannot starve later candidates.
        # The overall deadline (timeout) is unchanged.
        cand_deadline = now + left / (len(ips) - index + 1)
        candidate: object = None
        set_phase("connect", family, index)
        try:
            candidate = resolve_fn(
                str(ip), target.port, max(0.001, cand_deadline - time.monotonic())
            )
        except (socket.timeout, TimeoutError):
            last_reason = "timeout"
            last_info = ("connect", family, index, len(ips), elapsed_ms())
            continue
        except OSError:
            last_reason = "connect_failed"
            last_info = ("connect", family, index, len(ips), elapsed_ms())
            continue
        except Exception:
            last_reason = "connect_failed"
            last_info = ("connect", family, index, len(ips), elapsed_ms())
            continue
        set_phase("tls", family, index)
        tls_left = cand_deadline - time.monotonic()
        if tls_left <= 0:
            last_reason = "timeout"
            last_info = ("tls", family, index, len(ips), elapsed_ms())
            _close(candidate)
            continue
        try:
            sock = wrap_fn(candidate, target.sni, tls_left)
            break
        except WebhookError:
            _close(candidate)
            raise
        except (socket.timeout, TimeoutError):
            last_reason = "timeout"
            last_info = ("tls", family, index, len(ips), elapsed_ms())
            _close(candidate)
            continue
        except ssl.SSLError:
            last_reason = "tls_failed"
            last_info = ("tls", family, index, len(ips), elapsed_ms())
            _close(candidate)
            continue
        except OSError:
            last_reason = "tls_failed"
            last_info = ("tls", family, index, len(ips), elapsed_ms())
            _close(candidate)
            continue
        except Exception:
            last_reason = "tls_failed"
            last_info = ("tls", family, index, len(ips), elapsed_ms())
            _close(candidate)
            continue
    if sock is None:
        if last_info is not None:
            ph, fam, idx, cnt, ms = last_info
            _fail(
                last_reason,
                phase=ph,
                ip_family=fam,
                candidate_index=idx,
                candidate_count=cnt,
                phase_elapsed_ms=ms,
            )
        _fail(last_reason, phase="connect", ip_family="mixed" if len(families) > 1 else "none")

    try:
        request_lines = [
            f"POST {target.request_target} HTTP/1.1",
            f"Host: {target.host_header}",
            "Content-Type: application/json",
            f"Content-Length: {len(body)}",
            "Connection: close",
            *(f"{name}: {value}" for name, value in headers),
        ]
        request = ("\r\n".join(request_lines) + "\r\n\r\n").encode("ascii") + body
        set_phase("send")
        try:
            if tracker is not None and tracker.expired():
                fail("timeout")
            sock.settimeout(remaining())  # type: ignore[attr-defined]
            if tracker is not None and tracker.expired():
                fail("timeout")
            # Never send after the deadline; send happens exactly once
            # (no retry after a partial send).
            sock.sendall(request)  # type: ignore[attr-defined]
        except (socket.timeout, TimeoutError):
            fail("timeout")
        except OSError:
            fail("transport_error")

        set_phase("read_headers")
        reader = _Reader(sock, deadline)
        while True:
            head = reader.read_until(b"\r\n\r\n", MAX_HEADER_BYTES)
            status, response_headers = _parse_head(head)
            if 100 <= status < 200 and status != 101:
                continue
            break
        if 300 <= status < 400:
            _fail("redirect", status=status)
        if not want_body:
            return status, b""

        set_phase("read_body")
        transfer_encoding = response_headers.get("transfer-encoding", "").lower()
        if "chunked" in transfer_encoding:
            return status, reader.read_chunked_body(MAX_RESPONSE_BODY_BYTES)
        length_value = response_headers.get("content-length")
        if length_value is not None:
            try:
                length = int(length_value)
            except ValueError:
                _fail("protocol_error")
            if length < 0:
                _fail("protocol_error")
            if length > MAX_RESPONSE_BODY_BYTES:
                _fail("response_too_large")
            return status, reader.read_exact(length)
        return status, reader.read_to_eof(MAX_RESPONSE_BODY_BYTES)
    except WebhookError as exc:
        if exc.phase is None:
            raise WebhookError(
                exc.reason,
                status=exc.status,
                host_class=exc.host_class,
                blocked_classes=exc.blocked_classes,
                phase=state["phase"],
                ip_family=state["family"],
                candidate_index=state["index"],
                candidate_count=state["count"],
                phase_elapsed_ms=elapsed_ms(),
            ) from None
        raise
    finally:
        _close(sock)


def _close(sock: object) -> None:
    if sock is None:
        return
    try:
        sock.close()  # type: ignore[attr-defined]
    except Exception:
        pass


def _signed_headers(
    keys: list[bytes],
    message_id: str,
    body: bytes,
    subscription_id: str | None,
) -> list[tuple[str, str]]:
    timestamp = str(int(time.time()))
    headers = [
        ("webhook-id", message_id),
        ("webhook-timestamp", timestamp),
        ("webhook-signature", _signatures(keys, message_id, timestamp, body)),
    ]
    if subscription_id is not None:
        _check_header_token(subscription_id, "invalid_subscription", max_chars=512)
        headers.append(("X-MCP-Subscription-Id", subscription_id))
    return headers


# ---------------------------------------------------------------------------
# Public interface (task 5.2)
# ---------------------------------------------------------------------------


def verify_callback(
    url: str,
    secret: str,
    *,
    timeout: float = 10.0,
    subscription_id: str | None = None,
    resolver: Resolver | None = None,
    dialer: Dialer | None = None,
    tls_wrap: TlsWrap | None = None,
    tracker: PhaseTracker | None = None,
) -> None:
    """Verify a callback endpoint with a fresh single-use signed challenge.

    Returns ``None`` on success (2xx echoing the challenge). Raises
    :class:`WebhookError` with a safe ``reason`` otherwise. No application
    data is sent by this function.
    """
    key = _decode_secret(secret)
    timeout_value = _check_timeout(timeout)
    target = _Target(url)
    if subscription_id is not None:
        _check_header_token(subscription_id, "invalid_subscription", max_chars=512)
    challenge = secrets.token_urlsafe(32)
    body = json.dumps(
        {"type": "verification", "challenge": challenge},
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    message_id = "msg_verification_" + secrets.token_urlsafe(16)
    headers = [
        ("webhook-id", message_id),
        *([] if subscription_id is None else [("X-MCP-Subscription-Id", subscription_id)]),
    ]
    timestamp = str(int(time.time()))
    headers += [
        ("webhook-timestamp", timestamp),
        ("webhook-signature", _signatures([key], message_id, timestamp, body)),
    ]
    status, response_body = _round_trip(
        target,
        body,
        headers,
        timeout=timeout_value,
        want_body=True,
        resolver=resolver,
        dialer=dialer,
        tls_wrap=tls_wrap,
        tracker=tracker,
    )
    def _snap_fail(reason: str, **kwargs) -> None:
        snap = tracker.snapshot() if tracker is not None else {}
        _fail(
            reason,
            phase=snap.get("phase"),
            ip_family=snap.get("ip_family", "none"),
            candidate_index=snap.get("candidate_index", 0),
            candidate_count=snap.get("candidate_count", 0),
            phase_elapsed_ms=snap.get("phase_elapsed_ms", 0),
            **kwargs,
        )

    if not (200 <= status < 300):
        _snap_fail("http_error", status=status)
    try:
        payload = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        _snap_fail("challenge_failed")
    echoed = payload.get("challenge") if isinstance(payload, dict) else None
    if not isinstance(echoed, str) or not hmac.compare_digest(
        echoed.encode("utf-8"), challenge.encode("utf-8")
    ):
        _snap_fail("challenge_failed")


def deliver_event(
    url: str,
    secret: str,
    event_id: str,
    body: bytes,
    *,
    previous_secret: str | None = None,
    timeout: float = 10.0,
    subscription_id: str | None = None,
    resolver: Resolver | None = None,
    dialer: Dialer | None = None,
    tls_wrap: TlsWrap | None = None,
    tracker: PhaseTracker | None = None,
) -> int:
    """POST one signed event body to a webhook callback; return HTTP status.

    The exact ``body`` bytes are signed and sent unchanged. When
    ``previous_secret`` is given (rotation window), the signature header
    contains both the current and previous keys, space-separated. Raises
    :class:`WebhookError` on transport/validation failure; any non-redirect
    HTTP status (including 410/413) is returned to the caller.
    """
    key = _decode_secret(secret)
    keys = [key]
    if previous_secret is not None:
        keys.append(_decode_secret(previous_secret))
    timeout_value = _check_timeout(timeout)
    _check_header_token(event_id, "invalid_event_id", max_chars=MAX_EVENT_ID_CHARS)
    if not isinstance(body, (bytes, bytearray, memoryview)):
        _fail("invalid_body")
    payload = bytes(body)
    if len(payload) > MAX_EVENT_BODY_BYTES:
        _fail("payload_too_large")
    if not payload:
        _fail("invalid_body")
    target = _Target(url)
    headers = _signed_headers(keys, event_id, payload, subscription_id)
    status, _ = _round_trip(
        target,
        payload,
        headers,
        timeout=timeout_value,
        want_body=False,
        resolver=resolver,
        dialer=dialer,
        tls_wrap=tls_wrap,
        tracker=tracker,
    )
    return status
