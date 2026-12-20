"""Typed errors for the dot-task-bridge. Reasons never contain secrets."""


class BridgeError(Exception):
    """Base bridge error with a stable machine-readable code."""

    code = "bridge_error"

    def __init__(self, message: str, *, reason: str | None = None):
        super().__init__(message)
        self.reason = reason or self.code


class PolicyError(BridgeError):
    code = "policy_error"


class LimitError(PolicyError):
    code = "limit_exceeded"


class ConflictError(BridgeError):
    code = "conflict"


class NotFoundError(BridgeError):
    code = "not_found"


class JobNotAvailableError(BridgeError):
    code = "job_not_available"


class LeaseError(BridgeError):
    code = "lease_error"


class AuthError(BridgeError):
    code = "unauthorized"


class CallbackError(BridgeError):
    """Callback verification failure; maps to JSON-RPC -32015 with data.reason."""

    code = "callback_error"
