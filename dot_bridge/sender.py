"""Local stdio MCP sender for OpenCode: submit/status/result/cancel only."""

from __future__ import annotations

import functools
import inspect

from .config import BridgeConfig
from .errors import BridgeError
from .store import BridgeStore


def build_sender(store: BridgeStore, sender_principal: str):
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    mcp = FastMCP(
        "dot-task-bridge-sender",
        instructions=(
            "Submit explicit text snapshots and read results by task ID only. "
            "No filesystem, command, edit, or Manager access exists here."
        ),
    )

    def guard(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except BridgeError as exc:
                raise ToolError(f"{exc.reason}: {exc}") from None

        wrapped.__signature__ = inspect.signature(fn)
        wrapped.__annotations__ = dict(getattr(fn, "__annotations__", {}))
        return wrapped

    @mcp.tool(name="submit")
    @guard
    def submit(
        text: str,
        idempotency_key: str,
        kind: str = "synthetic",
        label: str | None = None,
        target_subject: str | None = None,
    ) -> dict:
        """Queue an explicit text snapshot for a target Dot subject; idempotent by idempotency_key."""
        # Fail closed at the stdio surface BEFORE any write: the effective
        # target must be in the explicitly configured allow-list. Without
        # DOT_BRIDGE_ALLOWED_SUBJECTS in the sender env every submit is
        # rejected here instead of queueing a job no event can reach.
        # status/result/cancel below stay available regardless.
        effective_target = target_subject or store.config.default_target_subject
        if (
            not effective_target
            or effective_target not in store.config.jwt_allowed_subjects
        ):
            raise ToolError("target_not_allowed")
        return store.submit(
            sender_principal,
            idempotency_key=idempotency_key,
            text=text,
            kind=kind,
            label=label,
            target_subject=target_subject,
        )

    @mcp.tool(name="status")
    @guard
    def status(task_id: str) -> dict:
        return store.status(sender_principal, task_id)

    @mcp.tool(name="result")
    @guard
    def result(task_id: str) -> dict:
        return store.result(sender_principal, task_id)

    @mcp.tool(name="cancel")
    @guard
    def cancel(task_id: str) -> dict:
        return store.cancel(sender_principal, task_id)

    return mcp


def main() -> None:
    config = BridgeConfig.from_env()
    store = BridgeStore(config)
    mcp = build_sender(store, config.sender_principal)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
