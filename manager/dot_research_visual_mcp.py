"""Authenticated Streamable HTTP MCP for prepared images (task 5.2).

Separate loopback server for the Tunnel. Identity comes ONLY from a
validated OAuth bearer token checked with the bridge's stock verifier
(``dot_bridge.auth.TokenVerifier``: RS256/JWKS, issuer, audience,
expiry, allowlisted subject, required scope -- here the dedicated
``dotbridge:visual`` scope). The single tool ``image_content(ref)``
receives only an opaque prepared-image reference; subject/cycle/task/
claim are never client-supplied. Every issuance is delegated to the
trusted local broker (``dot_research_visual_broker``), which re-checks
permission/cycle/task/claim/lease live. This process has no Manager,
catalog or buffer-directory access of its own.

Run: ``python -m manager.dot_research_visual_mcp`` with env
``DOT_VISUAL_JWT_ISSUER``, ``DOT_VISUAL_JWT_AUDIENCE``,
``DOT_VISUAL_JWT_JWKS_URL``, ``DOT_VISUAL_ALLOWED_SUBJECTS`` (csv),
``DOT_VISUAL_JWT_REQUIRED_SCOPE`` (default ``dotbridge:visual``),
``DOT_VISUAL_BROKER_URL``, ``DOT_VISUAL_BROKER_TOKEN`` and optional
``DOT_VISUAL_HTTP_PORT`` (default 8803, loopback only),
``DOT_VISUAL_HTTP_HOST`` (loopback only).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from dataclasses import dataclass

DEFAULT_SCOPE = "dotbridge:visual"
DEFAULT_PORT = 8803
_SUBJECT_HEADER = b"x-visual-subject"

try:  # resolved at FastMCP decoration time; absent mcp only affects make_app
    from mcp.server.fastmcp import Image
except Exception:  # pragma: no cover

    class Image:  # fallback so module import never requires mcp
        def __init__(self, *args, **kwargs):
            raise RuntimeError("mcp is not available")


class VisualAuthError(Exception):
    pass


@dataclass(frozen=True)
class VisualMcpConfig:
    issuer: str
    audience: str
    jwks_url: str
    allowed_subjects: frozenset
    required_scope: str = DEFAULT_SCOPE
    broker_url: str = ""
    broker_token: str = ""
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    # RFC 9728: published resource id (may be the public HTTPS identifier);
    # the metadata URL advertised in challenges stays on this loopback
    # origin unless explicitly overridden (the tunnel rewrites it outward).
    resource_id: str = ""
    resource_metadata_url: str = ""

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        subjects = frozenset(s.strip() for s in env.get("DOT_VISUAL_ALLOWED_SUBJECTS", "").split(",") if s.strip())
        cfg = cls(
            issuer=env.get("DOT_VISUAL_JWT_ISSUER", ""),
            audience=env.get("DOT_VISUAL_JWT_AUDIENCE", ""),
            jwks_url=env.get("DOT_VISUAL_JWT_JWKS_URL", ""),
            allowed_subjects=subjects,
            required_scope=env.get("DOT_VISUAL_JWT_REQUIRED_SCOPE", DEFAULT_SCOPE) or DEFAULT_SCOPE,
            broker_url=env.get("DOT_VISUAL_BROKER_URL", ""),
            broker_token=env.get("DOT_VISUAL_BROKER_TOKEN", ""),
            host=env.get("DOT_VISUAL_HTTP_HOST", "127.0.0.1"),
            port=int(env.get("DOT_VISUAL_HTTP_PORT", str(DEFAULT_PORT))),
            resource_id=env.get("DOT_VISUAL_RESOURCE_ID", ""),
            resource_metadata_url=env.get("DOT_VISUAL_RESOURCE_METADATA_URL", ""),
        )
        if cfg.host not in ("127.0.0.1", "localhost", "::1"):
            raise VisualAuthError("visual MCP must bind loopback only")
        if not (cfg.issuer and cfg.audience and cfg.jwks_url and cfg.allowed_subjects):
            raise VisualAuthError("visual JWT configuration incomplete")
        if not cfg.broker_url or not cfg.broker_token:
            raise VisualAuthError("visual broker configuration incomplete")
        return cfg


def make_verifier(config):
    """Stock bridge token verifier (lazy dot_bridge import)."""
    from dot_bridge.auth import TokenVerifier
    from dot_bridge.config import BridgeConfig

    bridge_cfg = BridgeConfig(
        jwt_issuer=config.issuer,
        jwt_audience=config.audience,
        jwt_jwks_url=config.jwks_url,
        jwt_allowed_subjects=config.allowed_subjects,
        jwt_required_scopes=frozenset({config.required_scope}),
    )
    return TokenVerifier(bridge_cfg)


class VisualAuthApp:
    """ASGI gate: verified Bearer -> subject header injection on /mcp,
    plus unauthenticated RFC 9728 protected-resource metadata."""

    def __init__(
        self, inner, verifier, *, required_scope=DEFAULT_SCOPE,
        issuer="", resource_id="", resource_metadata_url="", host="127.0.0.1", port=DEFAULT_PORT,
    ):
        self.inner = inner
        self.verifier = verifier
        self.required_scope = required_scope
        self.issuer = issuer
        self.resource_id = resource_id
        self.host = host
        self.port = port
        from urllib.parse import urlsplit

        path = urlsplit(resource_id).path.rstrip("/") if resource_id else "/mcp"
        self.metadata_path = "/.well-known/oauth-protected-resource" + (path or "/mcp")
        self.metadata_url = resource_metadata_url or f"http://{host}:{port}{self.metadata_path}"

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("path") == self.metadata_path and scope.get("method") == "GET":
            body = json.dumps(
                {
                    "resource": self.resource_id or f"http://{self.host}:{self.port}/mcp",
                    "authorization_servers": [self.issuer] if self.issuer else [],
                    "scopes_supported": [self.required_scope],
                }
            ).encode()
            await send({"type": "http.response.start", "status": 200, "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ]})
            await send({"type": "http.response.body", "body": body})
            return
        if scope.get("type") != "http" or scope.get("path") != "/mcp":
            await self.inner(scope, receive, send)
            return
        authorization = None
        for key, value in scope.get("headers", []):
            if key.lower() == b"authorization":
                authorization = value.decode("latin-1")
                break
        try:
            subject = self.verifier.verify(authorization)
        except Exception:
            body = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32001, "message": "unauthorized", "data": {"reason": "unauthorized"}},
                }
            ).encode()
            headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (
                    b"www-authenticate",
                    f'Bearer resource_metadata="{self.metadata_url}", scope="{self.required_scope}"'.encode(),
                ),
            ]
            await send({"type": "http.response.start", "status": 401, "headers": headers})
            await send({"type": "http.response.body", "body": body})
            return
        # Identity from the token only: strip any client-supplied copies.
        headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() != _SUBJECT_HEADER]
        headers.append((_SUBJECT_HEADER, subject.encode("utf-8")))
        scope = dict(scope)
        scope["headers"] = headers
        await self.inner(scope, receive, send)


def broker_issue_http(broker_url, broker_token, ref, subject, *, timeout_s=5.0):
    """Default broker client: POST {ref, subject}; generic errors only."""
    payload = json.dumps({"ref": ref, "subject": subject}).encode()
    req = urllib.request.Request(
        broker_url.rstrip("/") + "/issue",
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Visual-Broker-Token": broker_token,
        },
    )
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        raise VisualAuthError("issuance denied") from None
    if not data.get("ok"):
        raise VisualAuthError("issuance denied")
    try:
        raw = base64.b64decode(data["image_b64"], validate=True)
    except Exception:
        raise VisualAuthError("issuance denied") from None
    return raw


def make_app(config, *, verifier=None, broker_issue=None):
    """Build the authenticated Streamable HTTP MCP ASGI app."""
    from mcp.server.fastmcp import FastMCP, Image

    verifier = verifier or make_verifier(config)
    mcp = FastMCP("dot-research-visual", host=config.host, port=config.port, stateless_http=True)

    def issue(ref, subject):
        if broker_issue is not None:
            return broker_issue(ref, subject)
        return broker_issue_http(config.broker_url, config.broker_token, ref, subject)

    @mcp.tool(name="image_content")
    def image_content(ref: str) -> Image:
        ctx = mcp.get_context()
        request = ctx.request_context.request
        subject = request.headers.get("x-visual-subject") if request is not None else None
        if not subject:
            raise ValueError("issuance denied")
        try:
            raw = issue(ref, subject)
        except VisualAuthError:
            raise ValueError("issuance denied") from None
        return Image(data=raw, format="png")

    return VisualAuthApp(
        mcp.streamable_http_app(), verifier, required_scope=config.required_scope,
        issuer=config.issuer, resource_id=config.resource_id,
        resource_metadata_url=config.resource_metadata_url,
        host=config.host, port=config.port,
    )


def main():
    config = VisualMcpConfig.from_env()
    app = make_app(config)
    import uvicorn

    uvicorn.run(app, host=config.host, port=config.port, log_level="warning")


if __name__ == "__main__":
    main()
