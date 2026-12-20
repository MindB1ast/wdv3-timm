"""Environment-driven configuration. Secrets come only from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

TUNNEL_ENVELOPE_MAX_BYTES = 10 * 1024 * 1024
TUNNEL_REQUEST_BUDGET_S = 120.0
EVENT_MAX_BYTES = 256 * 1024


def _get_int(env: dict[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _get_float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _get_bool(env: dict[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class BridgeConfig:
    db_path: str = "dot-bridge.sqlite3"
    sender_principal: str = "opencode-sender"
    # Until the live smoke gate (task 6.2) passes, only synthetic snapshots pass.
    allow_project_materials: bool = False
    synthetic_kinds: frozenset[str] = field(default_factory=lambda: frozenset({"synthetic"}))
    max_snapshot_bytes: int = 1024 * 1024
    max_result_bytes: int = 1024 * 1024
    max_request_bytes: int = TUNNEL_ENVELOPE_MAX_BYTES - 64 * 1024
    tunnel_budget_s: float = TUNNEL_REQUEST_BUDGET_S
    event_max_bytes: int = EVENT_MAX_BYTES
    lease_ttl_s: float = 300.0
    job_deadline_s: float = 24 * 3600.0
    subscription_default_ttl_ms: int = 30 * 24 * 3600 * 1000
    subscription_max_ttl_ms: int = 90 * 24 * 3600 * 1000
    subscription_min_ttl_ms: int = 60_000
    allow_infinite_subscriptions: bool = False
    verification_cache_s: float = 3600.0
    secret_rotation_window_s: float = 3600.0
    http_timeout_s: float = 10.0
    delivery_max_attempts: int = 8
    delivery_backoff_base_s: float = 1.0
    delivery_backoff_cap_s: float = 300.0
    delivery_poll_s: float = 5.0
    delivery_enabled: bool = True
    http_host: str = "127.0.0.1"
    http_port: int = 8801
    allow_nonloopback_http: bool = False
    # JWT (OAuth access token) validation for the Dot/Tunnel surface.
    jwt_issuer: str = ""
    jwt_audience: str = ""
    jwt_jwks_url: str = ""
    jwt_allowed_subjects: frozenset[str] = field(default_factory=frozenset)
    jwt_jwks_cache_s: float = 300.0
    jwt_leeway_s: float = 30.0
    jwt_required_scopes: frozenset[str] = field(default_factory=lambda: frozenset({"dotbridge:access"}))
    # Canonical HTTPS identifier of this resource (OAuth protected-resource
    # metadata `resource`); tokens must be minted for it (aud).
    resource_id: str = ""
    # Explicit protected-resource metadata URL advertised in WWW-Authenticate
    # challenges. When set, it wins over the RFC 9728 URL derived from
    # resource_id -- used when resource_id is a public HTTPS identifier that
    # is not the local serving origin (the metadata document itself is served
    # locally; the tunnel rewrites its URL outward). Empty = derive (default).
    resource_metadata_url: str = ""
    # Default Dot subject targeted by sender-submitted jobs.
    default_target_subject: str = ""

    def __post_init__(self):
        if self.max_request_bytes > TUNNEL_ENVELOPE_MAX_BYTES:
            raise ValueError("max_request_bytes exceeds Tunnel envelope limit")
        if self.max_snapshot_bytes > TUNNEL_ENVELOPE_MAX_BYTES:
            raise ValueError("max_snapshot_bytes exceeds Tunnel envelope limit")
        if self.event_max_bytes > EVENT_MAX_BYTES:
            raise ValueError("event_max_bytes exceeds Events limit")

    @property
    def jwt_configured(self) -> bool:
        return bool(
            self.jwt_issuer and self.jwt_audience and self.jwt_jwks_url and self.jwt_allowed_subjects
        )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "BridgeConfig":
        env = dict(os.environ if env is None else env)
        subjects = frozenset(
            s.strip() for s in env.get("DOT_BRIDGE_ALLOWED_SUBJECTS", "").split(",") if s.strip()
        )
        return cls(
            db_path=env.get("DOT_BRIDGE_DB_PATH", "dot-bridge.sqlite3"),
            sender_principal=env.get("DOT_BRIDGE_SENDER_PRINCIPAL", "opencode-sender"),
            allow_project_materials=_get_bool(env, "DOT_BRIDGE_ALLOW_PROJECT_MATERIALS", False),
            max_snapshot_bytes=_get_int(env, "DOT_BRIDGE_MAX_SNAPSHOT_BYTES", 1024 * 1024),
            max_result_bytes=_get_int(env, "DOT_BRIDGE_MAX_RESULT_BYTES", 1024 * 1024),
            max_request_bytes=_get_int(
                env, "DOT_BRIDGE_MAX_REQUEST_BYTES", TUNNEL_ENVELOPE_MAX_BYTES - 64 * 1024
            ),
            lease_ttl_s=_get_float(env, "DOT_BRIDGE_LEASE_TTL_S", 300.0),
            job_deadline_s=_get_float(env, "DOT_BRIDGE_JOB_DEADLINE_S", 24 * 3600.0),
            subscription_default_ttl_ms=_get_int(
                env,
                "DOT_BRIDGE_SUBSCRIPTION_DEFAULT_TTL_MS",
                30 * 24 * 3600 * 1000,
            ),
            verification_cache_s=_get_float(env, "DOT_BRIDGE_VERIFICATION_CACHE_S", 3600.0),
            secret_rotation_window_s=_get_float(
                env, "DOT_BRIDGE_SECRET_ROTATION_WINDOW_S", 3600.0
            ),
            http_timeout_s=_get_float(env, "DOT_BRIDGE_HTTP_TIMEOUT_S", 10.0),
            delivery_max_attempts=_get_int(env, "DOT_BRIDGE_DELIVERY_MAX_ATTEMPTS", 8),
            delivery_backoff_base_s=_get_float(env, "DOT_BRIDGE_DELIVERY_BACKOFF_BASE_S", 1.0),
            delivery_backoff_cap_s=_get_float(env, "DOT_BRIDGE_DELIVERY_BACKOFF_CAP_S", 300.0),
            delivery_poll_s=_get_float(env, "DOT_BRIDGE_DELIVERY_POLL_S", 5.0),
            delivery_enabled=_get_bool(env, "DOT_BRIDGE_DELIVERY_ENABLED", True),
            http_host=env.get("DOT_BRIDGE_HTTP_HOST", "127.0.0.1"),
            http_port=_get_int(env, "DOT_BRIDGE_HTTP_PORT", 8801),
            allow_nonloopback_http=_get_bool(env, "DOT_BRIDGE_ALLOW_NONLOOPBACK_HTTP", False),
            jwt_issuer=env.get("DOT_BRIDGE_JWT_ISSUER", ""),
            jwt_audience=env.get("DOT_BRIDGE_JWT_AUDIENCE", ""),
            jwt_jwks_url=env.get("DOT_BRIDGE_JWT_JWKS_URL", ""),
            jwt_allowed_subjects=subjects,
            jwt_jwks_cache_s=_get_float(env, "DOT_BRIDGE_JWT_JWKS_CACHE_S", 300.0),
            jwt_leeway_s=_get_float(env, "DOT_BRIDGE_JWT_LEEWAY_S", 30.0),
            jwt_required_scopes=frozenset(
                s.strip()
                for s in env.get(
                    "DOT_BRIDGE_JWT_REQUIRED_SCOPES", "dotbridge:access"
                ).replace(",", " ").split()
                if s.strip()
            ),
            resource_id=env.get("DOT_BRIDGE_RESOURCE_ID", ""),
            resource_metadata_url=env.get("DOT_BRIDGE_RESOURCE_METADATA_URL", "").strip(),
            default_target_subject=env.get("DOT_BRIDGE_TARGET_SUBJECT", ""),
        )
