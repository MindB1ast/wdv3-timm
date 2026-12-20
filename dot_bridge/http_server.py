"""Streamable HTTP MCP surface for Dot (via Secure MCP Tunnel only).

Default tools are ``claim`` / ``report`` / ``snapshot``; the same endpoint
advertises ``events`` capability and implements events/list|subscribe|
unsubscribe. Every /mcp request requires a validated OAuth bearer token;
the validated subject is the only principal trusted by the handlers.
Listens on loopback by default; no public ingress.
"""

from __future__ import annotations

import functools
import inspect
import ipaddress
import json
import os
from typing import Literal
import threading
import time

from .auth import TokenVerifier
from .config import BridgeConfig
from .errors import BridgeError, CallbackError
from .store import BridgeStore

_INTERNAL_PRINCIPAL = "x-bridge-principal"


def _is_loopback(host: str) -> bool:
    if host in {"localhost", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _jsonrpc_error(code: int, message: str, req_id, reason: str | None = None) -> bytes:
    error: dict = {"code": code, "message": message}
    if reason is not None:
        error["data"] = {"reason": reason}
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "error": error}).encode("utf-8")


async def _send_json(send, status: int, payload: bytes, extra_headers=()):
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]
    headers += list(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": payload})


def metadata_path_for(resource_id: str) -> str:
    """Path of the protected-resource metadata for a resource id (any path)."""
    from urllib.parse import urlsplit

    path = urlsplit(resource_id).path.rstrip("/") if resource_id else ""
    return "/.well-known/oauth-protected-resource" + path


def metadata_url_for(resource_id: str) -> str:
    """RFC 9728 well-known insertion: https://host/mcp ->
    https://host/.well-known/oauth-protected-resource/mcp."""
    from urllib.parse import urlsplit

    parts = urlsplit(resource_id)
    if parts.scheme and parts.netloc:
        return f"{parts.scheme}://{parts.netloc}{metadata_path_for(resource_id)}"
    return resource_id.rstrip("/") + "/.well-known/oauth-protected-resource"


def _www_authenticate(config: BridgeConfig) -> bytes:
    """RFC 6750/9728 challenge: `Bearer resource_metadata="…", scope="…"`.

    The auth-scheme is separated from the first parameter by a single space;
    parameters are comma-separated. No bare `Bearer` and no `Bearer, …`.
    """
    params = []
    if config.resource_id or config.resource_metadata_url:
        # Explicit metadata URL (actual local serving origin) wins over the
        # RFC 9728 derivation from resource_id, which may be a public HTTPS
        # identifier that is not a reachable server.
        meta_url = config.resource_metadata_url or metadata_url_for(config.resource_id)
        params.append(f'resource_metadata="{meta_url}"')
    if config.jwt_required_scopes:
        scope_value = " ".join(sorted(config.jwt_required_scopes))
        params.append(f'scope="{scope_value}"')
    if not params:
        return b"Bearer"
    return ("Bearer " + ", ".join(params)).encode("utf-8")


def protected_resource_metadata(config: BridgeConfig) -> dict:
    return {
        "resource": config.resource_id,
        "authorization_servers": [config.jwt_issuer] if config.jwt_issuer else [],
        "scopes_supported": sorted(config.jwt_required_scopes),
    }


class BridgeASGI:
    """Auth + events interstitial around the FastMCP Streamable HTTP app."""

    def __init__(self, inner, store: BridgeStore, verifier: TokenVerifier, config: BridgeConfig):
        self.inner = inner
        self.store = store
        self.verifier = verifier
        self.config = config

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.inner(scope, receive, send)
            return
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        if path == "/healthz":
            await _send_json(send, 200, b'{"status":"ok"}')
            return
        if path == "/readyz":
            ready = self.store.health() and self.config.jwt_configured
            await _send_json(send, 200 if ready else 503, b'{"ready":true}' if ready else b'{"ready":false}')
            return
        metadata_path = metadata_path_for(self.config.resource_id)
        if path.rstrip("/") in {
            "/.well-known/oauth-protected-resource",
            metadata_path,
        }:
            if not self.config.resource_id:
                await _send_json(send, 503, b'{"error":"resource_not_configured"}')
                return
            payload = json.dumps(protected_resource_metadata(self.config)).encode("utf-8")
            await _send_json(send, 200, payload)
            return
        if path != "/mcp":
            await self.inner(scope, receive, send)
            return
        if method != "POST":
            # GET/DELETE are not used by this stateless surface; require auth
            # before delegating so nothing is reachable anonymously.
            auth = self._header(scope, "authorization")
            try:
                self.verifier.verify(auth)
            except BridgeError as exc:
                self.store.record_diagnostic("other", exc.reason, "auth", exc.reason)
                await _send_json(
                    send, 401, _jsonrpc_error(-32001, "unauthorized", None, exc.reason),
                    [(b"www-authenticate", _www_authenticate(self.config))],
                )
                return
            await self.inner(scope, receive, send)
            return

        lengths = self._header(scope, "content-length")
        try:
            declared = int(lengths) if lengths else 0
        except ValueError:
            declared = self.config.max_request_bytes + 1
        if declared > self.config.max_request_bytes:
            self.store.record_diagnostic("other", "other", "receive", "too_large")
            await _send_json(send, 413, _jsonrpc_error(-32013, "request too large", None, "too_large"))
            return

        started = time.monotonic()
        body = b""
        while True:
            message = await receive()
            if message.get("type") == "http.request":
                body += message.get("body", b"")
                if len(body) > self.config.max_request_bytes:
                    await _send_json(send, 413, _jsonrpc_error(-32013, "request too large", None, "too_large"))
                    return
                if not message.get("more_body"):
                    break
            else:
                break
        if time.monotonic() - started > self.config.tunnel_budget_s:
            await _send_json(send, 408, _jsonrpc_error(-32012, "request budget exceeded", None, "budget_exceeded"))
            return

        try:
            principal = self.verifier.verify(self._header(scope, "authorization"))
        except BridgeError as exc:
            # Body is not parsed before authorization; method stays "other".
            self.store.record_diagnostic("other", exc.reason, "auth", exc.reason)
            await _send_json(
                send, 401, _jsonrpc_error(-32001, "unauthorized", None, exc.reason),
                [(b"www-authenticate", _www_authenticate(self.config))],
            )
            return

        request_obj = None
        try:
            request_obj = json.loads(body.decode("utf-8")) if body else None
        except (UnicodeDecodeError, ValueError):
            request_obj = None
        rpc_method = request_obj.get("method") if isinstance(request_obj, dict) else None
        req_id = request_obj.get("id") if isinstance(request_obj, dict) else None
        # Only after successful authorization do we look at the method name.
        self.store.record_diagnostic(
            rpc_method if isinstance(rpc_method, str) else "other", "ok", "received", "ok"
        )

        # NOTE: no hand-written server/discover. The installed MCP SDK serves
        # the classic initialize handshake only (protocol <= 2025-11-25);
        # claiming 2026-07-28 here would be false. Inner app answers it.

        if isinstance(rpc_method, str) and rpc_method.startswith("events/"):
            await self._handle_events(send, principal, rpc_method, request_obj)
            return

        # Delegate to FastMCP with the validated principal injected; any
        # client-supplied principal/user headers are stripped.
        new_headers = [
            (k, v) for (k, v) in scope.get("headers", [])
            if k.lower() not in {_INTERNAL_PRINCIPAL.encode(), b"x-user", b"x-username", b"x-dot-principal"}
        ]
        new_headers.append((_INTERNAL_PRINCIPAL.encode(), principal.encode("utf-8")))
        accept = self._header(scope, "accept")
        if not accept or accept.strip() == "*/*":
            new_headers = [(k, v) for (k, v) in new_headers if k.lower() != b"accept"]
            new_headers.append((b"accept", b"application/json, text/event-stream"))
        scope = dict(scope)
        scope["headers"] = new_headers

        async def replay_receive():
            return {"type": "http.request", "body": body, "more_body": False}

        if rpc_method == "initialize":
            await self._delegate_with_events_capability(scope, replay_receive, send)
            return
        if rpc_method in {"tools/list", "tools/call"}:
            await self._delegate_with_tool_meta(scope, replay_receive, send, rpc_method)
            return
        await self.inner(scope, replay_receive, send)

    @staticmethod
    def _header(scope, name: str) -> str | None:
        for key, value in scope.get("headers", []):
            if key.lower() == name.encode():
                return value.decode("latin-1")
        return None

    async def _delegate_with_events_capability(self, scope, receive, send):
        start: dict = {}
        chunks: list[bytes] = []

        async def capture(message):
            if message["type"] == "http.response.start":
                start.update(message)
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.inner(scope, receive, capture)
        raw = b"".join(chunks)
        try:
            payload = json.loads(raw.decode("utf-8"))
            result = payload.get("result") if isinstance(payload, dict) else None
            if isinstance(result, dict):
                caps = result.get("capabilities")
                if isinstance(caps, dict):
                    caps["events"] = {}
                else:
                    result["capabilities"] = {"events": {}}
                raw = json.dumps(payload).encode("utf-8")
        except (UnicodeDecodeError, ValueError):
            pass
        headers = [
            (k, v) for (k, v) in start.get("headers", []) if k.lower() != b"content-length"
        ]
        headers.append((b"content-length", str(len(raw)).encode()))
        await send({"type": "http.response.start", "status": start.get("status", 200), "headers": headers})
        await send({"type": "http.response.body", "body": raw})

    async def _delegate_with_tool_meta(self, scope, receive, send, rpc_method: str):
        """Buffer a tools/list|call JSON response (json_response=True) and
        attach official OAuth UI hints: _meta.securitySchemes on tools/list,
        _meta['mcp/www_authenticate'] on tool-level auth errors."""
        start: dict = {}
        chunks: list[bytes] = []

        async def capture(message):
            if message["type"] == "http.response.start":
                start.update(message)
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.inner(scope, receive, capture)
        raw = b"".join(chunks)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            result = payload.get("result")
            if rpc_method == "tools/list" and isinstance(result, dict):
                tools = result.get("tools") or []
                for tool in tools:
                    if isinstance(tool, dict) and tool.get("name") in {"claim", "report", "snapshot", "pod_job"}:
                        meta = tool.get("_meta") or {}
                        meta["securitySchemes"] = [
                            {"type": "oauth2", "scopes": sorted(self.config.jwt_required_scopes)}
                        ]
                        tool["_meta"] = meta
                raw = json.dumps(payload).encode("utf-8")
            elif rpc_method == "tools/call" and isinstance(result, dict) and result.get("isError"):
                texts = [
                    c.get("text", "") for c in (result.get("content") or []) if isinstance(c, dict)
                ]
                if any("AUTH_REQUIRED" in t for t in texts):
                    result["_meta"] = {
                        "mcp/www_authenticate": _www_authenticate(self.config).decode("utf-8")
                    }
                    raw = json.dumps(payload).encode("utf-8")
            elif rpc_method == "tools/call" and isinstance(payload.get("error"), dict):
                message = str(payload["error"].get("message", ""))
                if "AUTH_REQUIRED" in message:
                    payload["result"] = {
                        "content": [{"type": "text", "text": message}],
                        "isError": True,
                        "_meta": {
                            "mcp/www_authenticate": _www_authenticate(self.config).decode("utf-8")
                        },
                    }
                    payload.pop("error", None)
                    raw = json.dumps(payload).encode("utf-8")
        headers = [
            (k, v) for (k, v) in start.get("headers", []) if k.lower() != b"content-length"
        ]
        headers.append((b"content-length", str(len(raw)).encode()))
        await send({"type": "http.response.start", "status": start.get("status", 200), "headers": headers})
        await send({"type": "http.response.body", "body": raw})

    async def _handle_events(self, send, principal: str, method_name: str, request_obj: dict):
        req_id = request_obj.get("id")
        params = request_obj.get("params") or {}
        if not isinstance(params, dict):
            await _send_json(send, 200, _jsonrpc_error(-32602, "invalid params", req_id, "invalid_params"))
            return
        try:
            if method_name == "events/list":
                result = self.store.list_events(principal)
            elif method_name == "events/subscribe":
                delivery = params.get("delivery") or {}
                if not isinstance(delivery, dict) or delivery.get("mode", "webhook") != "webhook":
                    raise CallbackError("webhook delivery required", reason="invalid_delivery")
                result = self.store.subscribe(
                    principal,
                    event_name=params.get("name"),
                    arguments=params.get("arguments"),
                    callback_url=delivery.get("url"),
                    secret=delivery.get("secret"),
                    ttl_ms=params.get("ttlMs"),
                )
            elif method_name == "events/unsubscribe":
                delivery = params.get("delivery") or {}
                if not isinstance(delivery, dict):
                    raise CallbackError("invalid delivery", reason="invalid_delivery")
                result = self.store.unsubscribe(
                    principal,
                    event_name=params.get("name"),
                    arguments=params.get("arguments"),
                    callback_url=delivery.get("url"),
                )
            else:
                await _send_json(send, 200, _jsonrpc_error(-32601, "method not found", req_id, "method_not_found"))
                return
        except CallbackError as exc:
            await _send_json(send, 200, _jsonrpc_error(-32015, "callback endpoint error", req_id, exc.reason))
            return
        except BridgeError as exc:
            await _send_json(send, 200, _jsonrpc_error(-32000, "bridge error", req_id, exc.reason))
            return
        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode("utf-8")
        await _send_json(send, 200, payload)


def build_app(store: BridgeStore, verifier: TokenVerifier, config: BridgeConfig):
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    mcp = FastMCP(
        "dot-task-bridge-dot",
        host=config.http_host,
        port=config.http_port,
        stateless_http=True,
        json_response=True,
    )

    _AUTH_REASONS = {
        "unauthorized", "insufficient_scope", "subject_not_allowed", "token_expired",
        "token_not_yet_valid", "bad_signature", "bad_issuer", "bad_audience",
        "bad_algorithm", "malformed_token", "missing_token", "auth_unconfigured",
    }
    _oauth_meta = {
        "securitySchemes": [
            {"type": "oauth2", "scopes": sorted(config.jwt_required_scopes)}
        ]
    }

    def principal() -> str:
        ctx = mcp.get_context()
        request = ctx.request_context.request
        value = request.headers.get(_INTERNAL_PRINCIPAL) if request is not None else None
        if not value:
            raise ToolError("AUTH_REQUIRED unauthorized")
        return value

    def guard(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except BridgeError as exc:
                if exc.reason in _AUTH_REASONS:
                    raise ToolError(f"AUTH_REQUIRED {exc.reason}") from None
                raise ToolError(f"{exc.reason}: {exc}") from None

        wrapped.__signature__ = inspect.signature(fn)
        wrapped.__annotations__ = dict(getattr(fn, "__annotations__", {}))
        return wrapped

    @mcp.tool(name="claim", meta=_oauth_meta)
    @guard
    def claim(task_id: str | None = None) -> dict:
        """Claim a queued task (optionally by ID from an event) under a lease."""
        return store.claim(principal(), task_id=task_id)

    @mcp.tool(name="report", meta=_oauth_meta)
    @guard
    def report(task_id: str, lease_token: str, result: str, report_key: str | None = None) -> dict:
        """Report a result only as the holder of a valid lease for the task."""
        return store.report(principal(), task_id, lease_token, result, report_key=report_key)

    @mcp.tool(name="snapshot", meta=_oauth_meta)
    @guard
    def snapshot(task_id: str, lease_token: str) -> dict:
        """Read the snapshot of a task leased to the caller."""
        return store.snapshot_for_lease(principal(), task_id, lease_token)

    subject = os.getenv("DOT_POD_SUBJECT")
    if subject:
        from .pod import pod_request

        if (subject not in config.jwt_allowed_subjects or not subject.isascii()
                or not {"dotbridge:access", "dotbridge:pod"} <= config.jwt_required_scopes
                or verifier.config != config
                or not _is_loopback(config.http_host) or not os.getenv("DOT_POD_GRANT_TOKEN")):
            raise ValueError("Invalid Dot pod configuration")

        @mcp.tool(name="pod_job", meta=_oauth_meta)
        def pod_job(ref: str, action: Literal["submit", "status", "result", "cancel"]) -> dict:
            """Use one operator-approved search job by opaque reference."""
            if principal() != subject:
                raise ToolError("AUTH_REQUIRED subject_not_allowed")
            return pod_request(ref, action)

    inner = mcp.streamable_http_app()
    return BridgeASGI(inner, store, verifier, config), mcp


def _delivery_loop(store: BridgeStore, config: BridgeConfig, stop: threading.Event) -> None:
    while not stop.wait(config.delivery_poll_s):
        try:
            store.deliver_pending()
        except Exception:
            continue


def serve(store: BridgeStore, verifier: TokenVerifier, config: BridgeConfig) -> None:
    import uvicorn

    if not _is_loopback(config.http_host) and not config.allow_nonloopback_http:
        raise SystemExit("refusing non-loopback HTTP host without DOT_BRIDGE_ALLOW_NONLOOPBACK_HTTP=1")
    app, _mcp = build_app(store, verifier, config)
    stop = threading.Event()
    worker = None
    if config.delivery_enabled:
        worker = threading.Thread(
            target=_delivery_loop, args=(store, config, stop), daemon=True, name="dot-outbox"
        )
        worker.start()
    try:
        uvicorn.run(app, host=config.http_host, port=config.http_port, log_level="warning")
    finally:
        stop.set()


def main() -> None:
    config = BridgeConfig.from_env()
    serve(BridgeStore(config), TokenVerifier(config), config)


if __name__ == "__main__":
    main()
