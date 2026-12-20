"""Coordinator-side adapter for the standalone ``dot_bridge.sender`` (2.4).

Talks to the real stdio MCP sender (``python -m dot_bridge.sender``) over
the ``mcp`` client library. The library is imported LAZILY (only when a
call is made), so importing this module -- and therefore the Manager
core -- never requires MCP dependencies.

Isolation guarantees:
- The sender subprocess gets a minimal, explicitly built environment:
  only a few OS basics plus ``DOT_BRIDGE_DB_PATH`` /
  ``DOT_BRIDGE_TARGET_SUBJECT`` / ``DOT_BRIDGE_ALLOWED_SUBJECTS``
  (the latter makes the bridge create outbox events for our target),
  ``PYTHONPATH=<repo>`` and -- only with the explicit opt-in --
  ``DOT_BRIDGE_ALLOW_PROJECT_MATERIALS=1``. No other ``DOT_BRIDGE_*``
  or credential variables are inherited.
- The DB must already exist (the adapter never creates a new one by
  accident), the interpreter and repo entry point must exist, and the
  target subject of every call must equal the configured one.
- Texts are size-checked before any process is spawned; non-synthetic
  kinds require the explicit opt-in flag on this adapter.

``submit``/``status``/``result``/``cancel`` each run one short-lived
stdio session. Tool errors are surfaced as ``SenderToolError`` with a
sanitized reason code only (no payloads, secrets or URLs are echoed).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from pathlib import Path

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_TEXT_BYTES = 64 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 1024 * 1024
_ALLOWED_KINDS = ("synthetic", "research")
_SYNTHETIC_TEMPLATE = re.compile(r"dot-bridge synthetic smoke [A-Za-z0-9_-]{8,64}")
_REASON_TOKEN = re.compile(r"[a-z][a-z0-9_]{2,63}")


class SenderError(Exception):
    """Base failure of the sender adapter (safe messages only)."""


class SenderUnavailable(SenderError):
    """The sender process could not be spawned/connected in time."""


class SenderToolError(SenderError):
    """The sender tool returned an error; carries only a reason code."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(f"sender tool error: {reason}")


def _sanitize_reason(text):
    if not text:
        return "tool_error"
    lowered = text.lower()
    match = re.search(r"[a-z][a-z0-9_]*_[a-z0-9_]+", lowered) or _REASON_TOKEN.search(lowered)
    return match.group(0) if match else "tool_error"


def _extract(result):
    """Unwrap an MCP tool result dict (structured or text JSON)."""
    data = getattr(result, "structuredContent", None)
    if isinstance(data, dict) and data:
        if set(data.keys()) == {"result"} and isinstance(data["result"], dict):
            return data["result"]
        return data
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            try:
                parsed = json.loads(text)
            except Exception:
                raise SenderError("sender returned non-JSON tool output") from None
            if isinstance(parsed, dict) and set(parsed.keys()) == {"result"} and isinstance(parsed["result"], dict):
                return parsed["result"]
            if isinstance(parsed, dict):
                return parsed
            raise SenderError("sender returned non-object tool output")
    raise SenderError("sender returned empty tool output")


class DotResearchSender:
    """Thin, fail-closed client for one isolated bridge sender process."""

    def __init__(
        self,
        *,
        db_path,
        target_subject,
        sender_python,
        repo_root,
        allow_project_materials=False,
        timeout_s=DEFAULT_TIMEOUT_S,
        max_text_bytes=DEFAULT_MAX_TEXT_BYTES,
        max_response_bytes=DEFAULT_MAX_RESPONSE_BYTES,
    ):
        # Strict opt-in: only the literal bool True enables project
        # materials. Truthy strings like "false" must never enable it.
        if type(allow_project_materials) is not bool:
            raise SenderError("allow_project_materials: expected bool True/False")
        if type(timeout_s) is bool or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise SenderError("timeout_s: expected a finite positive number")
        if type(max_text_bytes) is not int or max_text_bytes <= 0:
            raise SenderError("max_text_bytes: expected positive integer")
        if type(max_response_bytes) is not int or max_response_bytes <= 0:
            raise SenderError("max_response_bytes: expected positive integer")
        self.db_path = Path(db_path)
        self.target_subject = target_subject
        self.sender_python = Path(sender_python)
        self.repo_root = Path(repo_root)
        self.allow_project_materials = allow_project_materials
        self.timeout_s = float(timeout_s)
        self.max_text_bytes = max_text_bytes
        self.max_response_bytes = max_response_bytes
        self._validate_config()

    def _validate_config(self):
        if not isinstance(self.target_subject, str) or not self.target_subject.strip():
            raise SenderError("target_subject: expected non-empty string")
        if not self.db_path.is_file():
            raise SenderError("db_path: bridge database file does not exist")
        if not self.sender_python.is_file():
            raise SenderError("sender_python: interpreter does not exist")
        if not (self.repo_root / "dot_bridge" / "sender.py").is_file():
            raise SenderError("repo_root: dot_bridge.sender entry point not found")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise SenderError("timeout_s: expected a finite positive number")

    def _child_env(self):
        env = {}
        for name in ("PATH", "SystemRoot", "TEMP", "TMP"):
            if os.environ.get(name):
                env[name] = os.environ[name]
        env["DOT_BRIDGE_DB_PATH"] = str(self.db_path)
        env["DOT_BRIDGE_TARGET_SUBJECT"] = self.target_subject
        env["DOT_BRIDGE_ALLOWED_SUBJECTS"] = self.target_subject
        env["PYTHONPATH"] = str(self.repo_root)
        if self.allow_project_materials:
            env["DOT_BRIDGE_ALLOW_PROJECT_MATERIALS"] = "1"
        return env

    def _check_call(self, text=None, *, kind=None, target_subject=None):
        if target_subject is not None and target_subject != self.target_subject:
            raise SenderError("target_subject: does not match the configured recipient")
        if kind is not None:
            if kind not in _ALLOWED_KINDS:
                raise SenderError(f"kind: unsupported kind {kind!r}")
            if kind != "synthetic" and not self.allow_project_materials:
                raise SenderError("kind: non-synthetic material requires the explicit opt-in")
        if text is not None:
            if not isinstance(text, str) or not text:
                raise SenderError("text: expected non-empty string")
            if len(text.encode("utf-8")) > self.max_text_bytes:
                raise SenderError(f"text: exceeds max_text_bytes={self.max_text_bytes}")
            if kind == "synthetic" and not _SYNTHETIC_TEMPLATE.fullmatch(text):
                # Adapter-side enforcement even when project opt-in is on:
                # with ALLOW=1 the bridge itself no longer checks the
                # synthetic template, so synthetic kind must not bypass it.
                raise SenderError("text: synthetic kind must match the fixed smoke template")

    async def _call(self, tool, arguments):
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except Exception as exc:  # ImportError and friends: lazy dependency
            raise SenderUnavailable("mcp client library is not available") from None
        params = StdioServerParameters(
            command=str(self.sender_python),
            args=["-m", "dot_bridge.sender"],
            cwd=str(self.repo_root),
            env=self._child_env(),
        )
        try:
            async with asyncio.timeout(self.timeout_s):
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        result = await session.call_tool(tool, arguments)
        except TimeoutError:
            raise SenderUnavailable(f"sender {tool} timed out") from None
        except SenderError:
            raise
        except Exception:
            raise SenderUnavailable(f"sender {tool} unavailable") from None
        if getattr(result, "isError", False):
            texts = []
            for block in getattr(result, "content", None) or []:
                text = getattr(block, "text", None)
                if text:
                    texts.append(text)
            raise SenderToolError(_sanitize_reason(" ".join(texts)))
        # Response-size limit: measure content texts and structured body.
        total = 0
        for block in getattr(result, "content", None) or []:
            text = getattr(block, "text", None)
            if text:
                total += len(text.encode("utf-8", "replace"))
        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            total += len(json.dumps(structured, default=str).encode("utf-8", "replace"))
        if total > self.max_response_bytes:
            raise SenderError(f"sender response exceeds max_response_bytes={self.max_response_bytes}")
        data = _extract(result)
        if not isinstance(data, dict):
            raise SenderError("sender returned non-object tool output")
        return data

    def _verify_task(self, data, task_id):
        """Cross-check a status/result/cancel payload against the request."""
        if data.get("task_id") != task_id:
            raise SenderError("sender response task_id mismatch")
        if data.get("target_principal") != self.target_subject:
            raise SenderError("sender response target mismatch")

    async def submit(self, text, *, idempotency_key, kind="synthetic", target_subject=None):
        self._check_call(text, kind=kind, target_subject=target_subject)
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise SenderError("idempotency_key: expected non-empty string")
        data = await self._call(
            "submit",
            {
                "text": text,
                "idempotency_key": idempotency_key,
                "kind": kind,
                "target_subject": self.target_subject,
            },
        )
        if not isinstance(data.get("task_id"), str) or not data["task_id"]:
            raise SenderError("sender submit response missing task_id")
        return data

    async def status(self, task_id):
        if not isinstance(task_id, str) or not task_id.strip():
            raise SenderError("task_id: expected non-empty string")
        data = await self._call("status", {"task_id": task_id})
        self._verify_task(data, task_id)
        return data

    async def result(self, task_id):
        if not isinstance(task_id, str) or not task_id.strip():
            raise SenderError("task_id: expected non-empty string")
        data = await self._call("result", {"task_id": task_id})
        self._verify_task(data, task_id)
        return data

    async def cancel(self, task_id):
        if not isinstance(task_id, str) or not task_id.strip():
            raise SenderError("task_id: expected non-empty string")
        # Confirm ownership/addressing first: never cancel a foreign task
        # that happens to share the configured principal but is not the
        # exact task this cycle submitted (status also re-verifies both).
        await self.status(task_id)
        data = await self._call("cancel", {"task_id": task_id})
        self._verify_task(data, task_id)
        return data
