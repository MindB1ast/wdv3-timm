"""Operator-only HTTP API for Dot research cycles (task 1.3).

Routes live under the optimizer operator prefix, so the existing
OptimizerAccess.protect middleware admits only the operator role;
agent tokens are denied before handlers run. No credentials are accepted
from the client: grants come from the server-side OptimizerAccess, and
request bodies are whitelisted to policy fields (token-like keys rejected).
Reconcile is read-only and never resolves an unknown outcome.
"""

from __future__ import annotations

import json

from fastapi import HTTPException, Request

from .dot_research_policy import (
    PolicyError,
    ResearchLimits,
    ResearchPolicy,
    SearchPermission,
)
from .dot_research_store import DotResearchStore, StoreError

_BASE = "/api/optimizer/operator/research"
_POLICY_FIELDS = {
    "enabled", "goal", "recipient", "split_id", "grant_name",
    "baseline_profile_id", "baseline_digest", "snapshot_digest", "versions",
    "metric_digest", "bounds_digest", "methodology_digest", "deadline_at",
    "limits", "permissions",
}
_LIMIT_FIELDS = set(ResearchLimits.__dataclass_fields__)
_PERMISSION_FIELDS = set(SearchPermission.__dataclass_fields__)
_PENDING_INTENT_KINDS = {"submit_question", "enqueue_series", "advance_series"}


def _remaining(cycle: dict) -> dict:
    limits = cycle["policy"]["limits"]
    usage = cycle["usage"]
    return {
        "turns": limits["max_dot_turns"] - usage["turns"],
        "series": limits["max_series"] - usage["series"],
        "variants": limits["max_variants"] - usage["variants"],
        "compute_seconds": limits["max_compute_seconds"] - usage["compute_seconds"],
        "payload_bytes": limits["max_payload_bytes_total"] - usage["payload_bytes"],
    }


def _summary(cycle: dict) -> dict:
    return {
        "id": cycle["id"], "state": cycle["state"], "generation": cycle["generation"],
        "owner": cycle["owner"], "recipient": cycle["recipient"],
        "split_id": cycle["split_id"], "deadline_at": cycle["deadline_at"],
        "usage": cycle["usage"], "remaining": _remaining(cycle),
        "stop_reason": cycle["stop_reason"],
        "created_at": cycle["created_at"], "updated_at": cycle["updated_at"],
    }


def _policy_from_body(body) -> tuple[ResearchPolicy, str, str | None]:
    if type(body) is not dict:
        raise PolicyError("invalid_policy", "тело запроса должно быть объектом политики")
    unknown = set(body) - _POLICY_FIELDS - {"owner", "cycle_id"}
    if unknown:
        raise PolicyError("invalid_policy", "неизвестные поля политики отклонены")
    limits = body.get("limits")
    if type(limits) is not dict or set(limits) - _LIMIT_FIELDS:
        raise PolicyError("invalid_limits", "поля лимитов содержат неизвестные ключи")
    permissions = body.get("permissions")
    if type(permissions) is not list:
        raise PolicyError("invalid_permissions", "permissions должен быть списком")
    built = []
    for entry in permissions:
        if type(entry) is not dict or set(entry) - _PERMISSION_FIELDS:
            raise PolicyError("invalid_permissions", "поля разрешений содержат неизвестные ключи")
        built.append(SearchPermission(**entry))
    fields = {k: v for k, v in body.items() if k in _POLICY_FIELDS}
    fields["limits"] = ResearchLimits(**limits)
    fields["permissions"] = tuple(built)
    owner = body.get("owner", "operator")
    if not isinstance(owner, str) or not owner.strip() or len(owner) > 128:
        raise PolicyError("invalid_policy", "owner задан неверно")
    cycle_id = body.get("cycle_id")
    if cycle_id is not None and (not isinstance(cycle_id, str) or not cycle_id):
        raise PolicyError("invalid_policy", "cycle_id задан неверно")
    return ResearchPolicy(**fields), owner, cycle_id


def dot_research_routes(app, catalog, optimizer_access) -> None:
    if optimizer_access.config is None:
        return
    store = DotResearchStore(catalog)

    def operator(request: Request):
        return optimizer_access._operator(request)

    def load(cycle_id: str) -> dict:
        cycle = store.get_cycle(cycle_id)
        if cycle is None:
            raise HTTPException(404, "Цикл исследования не найден")
        return cycle

    @app.get(_BASE + "/cycles")
    def list_cycles(request: Request):
        operator(request)
        return {"cycles": [_summary(c) for c in store.list_cycles()]}

    @app.get(_BASE + "/cycles/{cycle_id}")
    def preview_cycle(request: Request, cycle_id: str):
        operator(request)
        cycle = load(cycle_id)
        result = _summary(cycle)
        result["policy"] = cycle["policy"]
        result["permissions"] = cycle["permissions"]
        result["events"] = store.events(cycle_id, limit=50)
        result["intents"] = [
            {k: row[k] for k in ("seq", "kind", "task_ref", "run_ref", "permission_id", "created_at")}
            for row in store.intents(cycle_id, limit=50)
        ]
        # Private operator journal of validated decisions (operator role only).
        result["decisions"] = store.decisions(cycle_id, limit=50)
        return result

    @app.post(_BASE + "/cycles")
    async def create_cycle(request: Request):
        operator(request)
        raw = await request.body()
        if len(raw) > 65536:
            raise PolicyError("invalid_policy", "тело запроса слишком велико")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise PolicyError("invalid_policy", "тело запроса не является JSON") from None
        policy, owner, cycle_id = _policy_from_body(body)
        cycle = store.create_cycle(
            policy, owner=owner, cycle_id=cycle_id, access=optimizer_access
        )
        return _summary(cycle)

    def _command(cycle_id: str, action: str, reason: str | None = None) -> dict:
        """Durable operator command: enqueue, apply strictly, report both."""
        load(cycle_id)
        command = store.enqueue_operator_command(cycle_id, action, reason=reason)
        applied = store.apply_operator_command(command["id"])
        cycle = load(cycle_id)
        result = _summary(cycle)
        result["command"] = {
            "id": applied["id"], "seq": applied["seq"], "action": applied["action"],
            "status": applied["status"],
            "reason": applied["reason"] or reason,
        }
        if applied["status"] == "rejected":
            raise HTTPException(409, result["command"]["reason"] or "invalid_state")
        return result

    @app.post(_BASE + "/cycles/{cycle_id}/start")
    def start_cycle(request: Request, cycle_id: str):
        # Launch request only: no ownership capture, no generation change.
        operator(request)
        return _command(cycle_id, "start")

    @app.post(_BASE + "/cycles/{cycle_id}/stop")
    async def stop_cycle(request: Request, cycle_id: str):
        # Stop REQUEST: closes new issuance (paused) immediately, becomes
        # terminal only after coordinator confirmation.
        operator(request)
        reason = "operator_stop"
        raw = await request.body()
        if raw:
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                body = {}
            if isinstance(body, dict) and isinstance(body.get("reason"), str):
                reason = body["reason"]
        return _command(cycle_id, "stop", reason=reason)

    @app.post(_BASE + "/cycles/{cycle_id}/revoke")
    def revoke_cycle(request: Request, cycle_id: str):
        # Revoke blocks immediately and terminally, without coordinator.
        operator(request)
        return _command(cycle_id, "revoke", reason="revoked")

    @app.post(_BASE + "/cycles/{cycle_id}/resume")
    def resume_cycle(request: Request, cycle_id: str):
        # Resume only from paused and only after a clean reconciliation;
        # never captures ownership incidentally.
        operator(request)
        return _command(cycle_id, "resume", reason="resumed")

    @app.get(_BASE + "/cycles/{cycle_id}/reconcile")
    def reconcile_cycle(request: Request, cycle_id: str):
        """Read-only сверка: never resolves an unknown outcome."""
        operator(request)
        cycle = load(cycle_id)
        check = store.needs_reconciliation(cycle_id)
        intents = store.intents(cycle_id, limit=200)
        return {
            "cycle_id": cycle_id,
            "state": cycle["state"],
            "generation": cycle["generation"],
            "needs_reconciliation": check["needs_reconciliation"],
            "reasons": check["reasons"],
            "pending_intents": check["pending_intents"],
            "intents": [
                {
                    "seq": i["seq"], "kind": i["kind"],
                    "has_task_ref": i["task_ref"] is not None,
                    "has_run_ref": i["run_ref"] is not None,
                    "permission_id": i["permission_id"],
                }
                for i in intents
            ],
            "usage": cycle["usage"],
            "remaining": _remaining(cycle),
        }
