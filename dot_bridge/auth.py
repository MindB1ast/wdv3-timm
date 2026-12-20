"""OAuth access-token validation for the Dot/Tunnel surface.

Fail closed: a validated JWT (RS256 signature against the configured JWKS,
issuer, audience, expiry) whose ``sub`` is in the configured allow-list.
No username headers and no shared passwords are accepted anywhere.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.request
from collections.abc import Callable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives import hashes

from .config import BridgeConfig
from .errors import AuthError


def _b64url_decode(segment: str) -> bytes:
    if not isinstance(segment, str) or not segment:
        raise AuthError("malformed token", reason="malformed_token")
    padded = segment + "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception:
        raise AuthError("malformed token", reason="malformed_token") from None


def _int_from_b64url(segment: str) -> int:
    return int.from_bytes(_b64url_decode(segment), "big")


def fetch_jwks(url: str, *, timeout: float = 10.0) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class TokenVerifier:
    def __init__(
        self,
        config: BridgeConfig,
        *,
        jwks_fetcher: Callable[[str], dict] | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.config = config
        self._fetch = jwks_fetcher or fetch_jwks
        self._clock = clock
        self._cache: dict[str, tuple[object, float]] = {}

    @classmethod
    def from_env(cls, config: BridgeConfig | None = None) -> "TokenVerifier":
        return cls(config or BridgeConfig.from_env())

    def _public_key(self, kid: str):
        now = self._clock()
        cached = self._cache.get(kid)
        if cached is not None and now - cached[1] < self.config.jwt_jwks_cache_s:
            return cached[0]
        try:
            jwks = self._fetch(self.config.jwt_jwks_url)
        except Exception:
            raise AuthError("JWKS unavailable", reason="jwks_unavailable") from None
        keys = jwks.get("keys") if isinstance(jwks, dict) else None
        if not isinstance(keys, list):
            raise AuthError("JWKS unavailable", reason="jwks_unavailable")
        for jwk in keys:
            if jwk.get("kid") != kid or jwk.get("kty") != "RSA":
                continue
            try:
                key = rsa.RSAPublicNumbers(
                    _int_from_b64url(jwk["e"]), _int_from_b64url(jwk["n"])
                ).public_key()
            except Exception:
                raise AuthError("invalid key", reason="invalid_key") from None
            self._cache[kid] = (key, now)
            return key
        self._cache.pop(kid, None)
        raise AuthError("unknown signing key", reason="unknown_key")

    def verify(self, authorization: str | None) -> str:
        """Return the validated subject (principal) or raise AuthError."""
        cfg = self.config
        if not cfg.jwt_configured:
            raise AuthError("authentication is not configured", reason="auth_unconfigured")
        if not authorization or not authorization.startswith("Bearer "):
            raise AuthError("missing bearer token", reason="missing_token")
        token = authorization[len("Bearer "):].strip()
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthError("malformed token", reason="malformed_token")
        try:
            header = json.loads(_b64url_decode(parts[0]))
            payload = json.loads(_b64url_decode(parts[1]))
        except AuthError:
            raise
        except Exception:
            raise AuthError("malformed token", reason="malformed_token") from None
        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise AuthError("malformed token", reason="malformed_token")
        if header.get("alg") != "RS256":
            raise AuthError("unexpected signing algorithm", reason="bad_algorithm")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise AuthError("missing key id", reason="missing_kid")
        key = self._public_key(kid)
        signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
        signature = _b64url_decode(parts[2])
        try:
            key.verify(signature, signing_input, padding.PKCS1v15(), hashes.SHA256())
        except InvalidSignature:
            raise AuthError("invalid signature", reason="bad_signature") from None
        except Exception:
            raise AuthError("invalid signature", reason="bad_signature") from None
        now = self._clock()
        leeway = cfg.jwt_leeway_s
        if payload.get("iss") != cfg.jwt_issuer:
            raise AuthError("invalid issuer", reason="bad_issuer")
        audience = payload.get("aud")
        audiences = [audience] if isinstance(audience, str) else audience
        if not isinstance(audiences, list) or cfg.jwt_audience not in audiences:
            raise AuthError("invalid audience", reason="bad_audience")
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or isinstance(exp, bool) or exp <= now - leeway:
            raise AuthError("token expired", reason="token_expired")
        nbf = payload.get("nbf")
        if nbf is not None and (not isinstance(nbf, (int, float)) or nbf > now + leeway):
            raise AuthError("token not yet valid", reason="token_not_yet_valid")
        sub = payload.get("sub")
        if not isinstance(sub, str) or sub not in cfg.jwt_allowed_subjects:
            raise AuthError("subject not authorized", reason="subject_not_allowed")
        token_scopes: set[str] = set()
        for claim_name in ("scope", "scp"):
            claim_value = payload.get(claim_name)
            if isinstance(claim_value, str):
                token_scopes.update(claim_value.split())
            elif isinstance(claim_value, list):
                token_scopes.update(v for v in claim_value if isinstance(v, str))
        if cfg.jwt_required_scopes and not cfg.jwt_required_scopes.issubset(token_scopes):
            raise AuthError("insufficient scope", reason="insufficient_scope")
        return sub
