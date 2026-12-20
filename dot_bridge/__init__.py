"""Autonomous dot-task-bridge: OpenCode sender -> SQLite queue -> Dot (Tunnel/Events)."""

from .config import BridgeConfig
from .errors import (
    AuthError,
    BridgeError,
    CallbackError,
    ConflictError,
    JobNotAvailableError,
    LeaseError,
    LimitError,
    NotFoundError,
    PolicyError,
)
from .store import BridgeStore

__all__ = [
    "AuthError",
    "BridgeConfig",
    "BridgeError",
    "BridgeStore",
    "CallbackError",
    "ConflictError",
    "JobNotAvailableError",
    "LeaseError",
    "LimitError",
    "NotFoundError",
    "PolicyError",
]
