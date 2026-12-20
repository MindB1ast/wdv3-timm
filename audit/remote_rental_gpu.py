"""gpu.nz stateless MCP and its complementary v1 tariff/instance schema."""
import json
import os
import re
import ssl
from concurrent.futures import FIRST_EXCEPTION, Future, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from http.client import HTTPSConnection
from threading import BoundedSemaphore, Lock, Thread
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener


class Blocked(ValueError):
    pass


class PriceChanged(Blocked):
    pass


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise Blocked("Invalid provider identifier")
    return value


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class _StopConnection(HTTPSConnection):
    """Only byte headers and a buffered JSON body are used by Stop."""

    def __init__(self, *args, before_send, **kwargs):
        super().__init__(*args, **kwargs)
        self.before_send = before_send

    def send(self, data):
        if self.sock is None:
            self.connect()  # DNS, TCP and verified TLS may consume the entire budget.
        self.before_send()
        self.sock.sendall(data)


class _StopHTTPS(HTTPSHandler):
    def __init__(self, before_send):
        super().__init__()
        self.before_send = before_send

    def https_open(self, req):
        return self.do_open(_StopConnection, req, before_send=self.before_send)


def request(path, body=None, key=None, *, timeout=8, before_send=None):
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if token := os.environ.get("GPUNZ_API_KEY"):
        headers["Authorization"] = "Bearer " + token
    if key:
        headers["Idempotency-Key"] = key
    data = None if body is None else json.dumps(body).encode()
    req = Request("https://gpu.nz" + path, data, headers)
    handlers = () if before_send is None else (ProxyHandler({}), _StopHTTPS(before_send))
    with build_opener(_NoRedirect, *handlers).open(req, timeout=timeout) as response:
        if response.headers.get_content_type() == "text/event-stream":
            for line in response:
                if line.startswith(b"data:"):
                    msg = json.loads(line[5:])
                    if msg.get("id") == 1:
                        return msg
            raise Blocked("No MCP reply")
        return json.load(response)


_provider_request = request


def failure_code(exc):
    """Fixed labels only: urllib messages may contain URLs or credentials."""
    if isinstance(exc, HTTPError):
        return "rate_limited" if exc.code == 429 else "http_error"
    cause = exc.reason if isinstance(exc, URLError) else exc
    if isinstance(cause, ssl.SSLEOFError) or (
            isinstance(cause, ssl.SSLError) and getattr(cause, "reason", None) == "UNEXPECTED_EOF_WHILE_READING"):
        return "tls_eof"
    if isinstance(cause, ssl.SSLError):
        return "tls_error"
    if isinstance(cause, TimeoutError):
        return "timeout"
    if isinstance(cause, ConnectionResetError):
        return "connection_reset"
    return "verification" if isinstance(exc, Blocked) else "provider_error"


_retry = ContextVar("rental_read_retry", default=None)
_remaining = ContextVar("rental_observation_remaining", default=None)
_expected_account = ContextVar("rental_expected_account", default=None)
_deadline = ContextVar("rental_check_deadline", default=None)
_serial = BoundedSemaphore(4)
_permissions = BoundedSemaphore(8)
_stop = BoundedSemaphore(2)
_lane = ContextVar("rental_read_lane", default=_serial)


def _submit(lane, read):
    """No backlog and no interpreter join on a stuck socket. Reads only."""
    if not lane.acquire(blocking=False):
        raise TimeoutError("Observation capacity exhausted")
    future = Future()
    context = copy_context()

    def run():
        try:
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(context.run(read))
                except BaseException as exc:
                    future.set_exception(exc)
        finally:
            lane.release()

    try:
        Thread(target=run, daemon=True, name="gpu-read").start()
    except BaseException:
        lane.release()
        raise
    return future


@contextmanager
def observation(seconds=8, *, stopping=False, inherit=False):
    """One finite budget shared by the sequential reads and permission batch."""
    if inherit and _deadline.get() is not None:
        yield
        return
    deadline = _deadline.set(monotonic() + (seconds if stopping else _timeout(seconds)))
    lane = _lane.set(_stop if stopping else _lane.get())
    try:
        yield
    finally:
        _lane.reset(lane)
        _deadline.reset(deadline)


def _timeout(limit):
    deadline = _deadline.get()
    if deadline is None:
        return limit
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError("Observation expired")
    return min(limit, left)


@contextmanager
def recovery_reads(remaining, *, account=None):
    """Limit individual reads as well as the whole recovery observation."""
    token = _remaining.set(remaining)
    owner = _expected_account.set(account)
    try:
        yield
    finally:
        _expected_account.reset(owner)
        _remaining.reset(token)


@contextmanager
def retry_reads(allowed):
    """One extra GET for the entire observation, isolated from other threads."""
    lock = Lock()
    used = False

    def once():
        nonlocal used
        with lock:
            if used:
                return False
            used = True
            return allowed()

    token = _retry.set(once if allowed is not None else None)
    try:
        yield
    finally:
        _retry.reset(token)


class GPU:
    def __init__(self, send=None, *, prefix_matches=None):
        self.send = request if send is None else send
        self.prefix_matches = prefix_matches

    def _observe(self, *args, limit=8):
        remaining = _remaining.get()
        timeout = _timeout(min(limit, remaining()) if remaining is not None else limit)
        end = monotonic() + timeout
        send = request if self.send is _provider_request else self.send
        if _lane.get() is _stop and send is _provider_request:
            from .remote_rental_stop import observe
            if not _stop.acquire(blocking=False):
                raise TimeoutError("Observation capacity exhausted")
            try:
                return observe(args, min(end, _deadline.get()))
            finally:
                _stop.release()

        def read():
            if monotonic() >= end:
                raise TimeoutError("Read expired")
            value = send(*args, timeout=timeout) if send is request else send(*args)
            if monotonic() >= end:
                raise TimeoutError("Late observation")
            return value

        # Parallel workers already have an outer deadline; never nest an executor.
        if _lane.get() is _permissions:
            return read()
        future = _submit(_lane.get(), read)
        try:
            value = future.result(timeout=max(0, end - monotonic()))
            if monotonic() >= end:
                raise TimeoutError("Late observation")
            return value
        finally:
            future.cancel()

    def _read(self, path):
        try:
            return self._observe(path)
        except OSError as exc:
            allowed = _retry.get()
            if (allowed is None or failure_code(exc) not in ("tls_eof", "timeout", "connection_reset")
                    or not allowed()):
                raise
            _retry.set(None)
        # New connection, same verified TLS policy. No backoff on the Stop path.
        return self._observe(path, limit=1)

    def account(self):
        return identifier(self._read("/api/v1/me")["id"])

    def rpc(self, method, **params):
        if (self.send is _provider_request and method == "tools/call"
                and params.get("name") == "stop_instance"):
            raise Blocked("Provider Stop requires supervised dispatch")
        send = self._observe if method == "tools/list" else self.send
        reply = send("/mcp", dict(jsonrpc="2.0", id=1, method=method, params=params))
        if reply.get("id") != 1 or "result" not in reply or reply["result"].get("isError"):
            raise Blocked("MCP outcome unknown")
        return reply["result"]

    def _permissions(self, checks):
        # Serialize only the short journal checks, never the network reads.
        remaining = _remaining.get()
        deadline = monotonic() + _timeout(remaining() if remaining is not None else 8)
        gate = Lock()

        def budget():
            with gate:
                _timeout(8)
                return remaining()

        token = _deadline.set(deadline)
        lane = _lane.set(_permissions)
        futures = []
        try:
            with recovery_reads(budget if remaining is not None else None):
                for check in checks:
                    futures.append(_submit(_permissions, check))
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=max(0, deadline - monotonic()),
                                     return_when=FIRST_EXCEPTION)
                if not done:
                    raise TimeoutError("Permission check expired")
                # Never turn a known denial into a retryable timeout.
                for future in done:
                    error = future.exception()
                    if error and failure_code(error) not in ("tls_eof", "timeout", "connection_reset"):
                        raise error
            if monotonic() >= deadline:
                raise TimeoutError("Permission check expired")
            return [future.result() for future in futures]
        finally:
            _lane.reset(lane)
            _deadline.reset(token)
            for future in futures:
                future.cancel()

    def _tools(self):
        tools = {t["name"] for t in self.rpc("tools/list")["tools"]}
        if not {"start_instance", "stop_instance", "destroy_instance"} <= tools:
            raise Blocked("Missing lifecycle tools")

    def _scopes(self):
        # tools/list is public; it proves neither account identity nor write scope.
        keys = self._read("/api/v1/api-keys")
        token = os.environ.get("GPUNZ_API_KEY", "") if self.send is request else ""
        matches = [k for k in keys["data"] if k["prefix"]
                   and (self.prefix_matches or token.startswith)(k["prefix"])]
        if (len(matches) != 1 or keys.get("next_cursor")
                or not {"instances:read", "instances:write", "billing:read"} <= set(matches[0]["scopes"])):
            raise Blocked("Cannot verify current provider permissions")

    def _active(self):
        return self._read("/api/v1/instances?status=active&limit=1")["data"]

    def check(self):
        expected = _expected_account.get()

        def verify_account():
            account = self.account()
            if expected is not None and account != expected:
                # Surface a denial inside FIRST_EXCEPTION, even if a sibling hangs.
                raise Blocked("Watch account mismatch")
            return account

        checks = (self._tools, verify_account, self._scopes, self._active)
        if self.send is request:
            _, account, _, _ = self._permissions(checks)
        else:
            _, account, _, _ = [check() for check in checks]
        return account

    def offer(self, offer_id):
        return self.send("/api/v1/offers/" + identifier(offer_id))

    def balance(self):
        return self.send("/api/v1/balance")

    def create(self, plan, name, key):
        # MCP create_instance cannot explicitly forbid automatic replacement.
        return self.send("/api/v1/instances", dict(
            offer_id=plan.offer_id, template=plan.template, disk_gb=plan.disk_gb,
            type=plan.type, ssh_key_ids=[plan.ssh_key_id], name=name, auto_replace=False,
        ), key)

    def instance(self, node):
        return self._read("/api/v1/instances/" + identifier(node))

    def instances(self):
        path = "/api/v1/instances?status=all&limit=200"
        page = self._read(path)
        if page["next_cursor"] is not None:
            raise Blocked("Incomplete account history; reconcile manually")
        return page["data"]

    def stop(self, path, binding, attempt, end):
        if self.send is _provider_request:
            if request is not _provider_request:
                # A fixture may have substituted request after constructing GPU.
                return GPU(request).action("stop", binding[-1])
            from .remote_rental_stop import dispatch
            return dispatch(path, binding, attempt, end)
        # Injected simulators share state with the caller; never detach them.
        self.action("stop", binding[-1])

    def action(self, action, node):
        if action == "start":
            # MCP hides the structured 409 response. Never accept a re-quote implicitly.
            try:
                return self.send("/api/v1/instances/" + identifier(node) + "/start", {})
            except HTTPError as exc:
                with exc:
                    if exc.code == 409 and json.load(exc)["error"]["code"] == "price_changed":
                        raise PriceChanged("Price changed; new approval required") from None
                raise
        if action not in ("stop", "destroy"):
            raise Blocked("Unsupported action")
        try:
            self.rpc("tools/call", name=action + "_instance", arguments={"instance_id": identifier(node)})
        except HTTPError as exc:
            exc.close()
            raise
