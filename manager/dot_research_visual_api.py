"""Operator-only visual preparation routes (task 5.1).

Separate router, operator role only (same middleware state as
optimizer_review). Prepares exact previews/crops of explicitly
selected search frames into the local buffer; the prepared handle is
the only thing the visual MCP surface (5.2) can later issue.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from .dot_research_store import DotResearchStore
from .dot_research_visual import VisualBuffer, VisualError, prepare_control_form, prepare_search_image

PREFIX = "/api/dot-research/visual"


def _check_payload(payload, required, optional=()):
    if not isinstance(payload, dict):
        raise HTTPException(422, "payload must be an object")
    allowed = set(required) | set(optional)
    if set(payload) - allowed:
        raise HTTPException(422, "unknown fields")
    if any(k not in payload for k in required):
        raise HTTPException(422, "missing fields")
    return payload


def _entry_public(entry):
    """Public prepare response: NO digest (operator computes it from the
    previewed bytes before POST /confirm)."""
    return {
        "handle": entry.handle,
        "width": entry.width,
        "height": entry.height,
        "expires_at": entry.expires_at,
        "bbox": list(entry.bbox) if entry.bbox else None,
        "kind": entry.kind,
    }


def dot_research_visual_routes(app, cat, optimizer):
    router = APIRouter(prefix=PREFIX)
    buffer = VisualBuffer(cat.data / "dot-research-visual")
    app.state.dot_visual_buffer = buffer
    _store_holder = []

    def coordinator_store():
        if not _store_holder:
            _store_holder.append(DotResearchStore(cat))
        return _store_holder[0]

    def authorize(request: Request, response: Response):
        if getattr(request.state, "optimizer_role", None) != "operator":
            raise HTTPException(403, "Требуется вход оператора")
        response.headers["Cache-Control"] = "no-store"

    @router.post("/prepare", dependencies=[Depends(authorize)])
    def prepare(request: Request, payload: dict):
        _check_payload(
            payload,
            ("grant_name", "run_id", "frame_ref", "cycle_ref", "task_id", "claim_no", "subject"),
            ("bbox", "ttl_s"),
        )
        bbox = payload.get("bbox")
        if isinstance(bbox, dict):
            if set(bbox) != {"x0", "y0", "x1", "y1"}:
                raise HTTPException(422, "bbox must have x0,y0,x1,y1")
            bbox = (bbox["x0"], bbox["y0"], bbox["x1"], bbox["y1"])
        try:
            entry = prepare_search_image(
                optimizer,
                payload["grant_name"],
                payload["run_id"],
                payload["frame_ref"],
                buffer,
                cycle_ref=payload["cycle_ref"],
                task_id=payload["task_id"],
                claim_no=payload["claim_no"],
                subject=payload["subject"],
                bbox=bbox,
                ttl_s=payload.get("ttl_s"),
                coordinator_store=coordinator_store(),
            )
        except VisualError as exc:
            raise HTTPException(409, str(exc)) from None
        return _entry_public(entry)

    @router.post("/prepare-control", dependencies=[Depends(authorize)])
    def prepare_control(payload: dict):
        # Control entries come ONLY from locally generated synthetic forms,
        # never from project pixels and never via /prepare kind forgery.
        _check_payload(
            payload,
            ("cycle_ref", "claim_no", "subject", "shape", "color", "position"),
            ("crop", "ttl_s", "task_id"),
        )
        crop = payload.get("crop")
        if isinstance(crop, dict):
            if set(crop) != {"x0", "y0", "x1", "y1"}:
                raise HTTPException(422, "crop must have x0,y0,x1,y1")
            crop = (crop["x0"], crop["y0"], crop["x1"], crop["y1"])
        try:
            entry = prepare_control_form(
                buffer,
                cycle_ref=payload["cycle_ref"],
                task_id=payload.get("task_id", ""),
                claim_no=payload["claim_no"],
                subject=payload["subject"],
                shape=payload["shape"],
                color=payload["color"],
                position=payload["position"],
                crop=crop,
                ttl_s=payload.get("ttl_s"),
            )
        except VisualError as exc:
            raise HTTPException(409, str(exc)) from None
        return _entry_public(entry)

    @router.post("/confirm", dependencies=[Depends(authorize)])
    def confirm(payload: dict):
        # Explicit operator confirmation of exactly the previewed bytes.
        _check_payload(payload, ("handle", "digest"))
        try:
            entry = buffer.confirm(payload["handle"], payload["digest"])
        except VisualError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"handle": entry.handle, "confirmed_sha256": entry.confirmed_sha256}

    @router.get("/preview/{handle}", dependencies=[Depends(authorize)])
    def preview(handle: str):
        try:
            raw, _entry = buffer.load(handle)
        except VisualError:
            raise HTTPException(404, "prepared image unavailable") from None
        return Response(raw, media_type="image/png", headers={"Cache-Control": "no-store"})

    @router.post("/revoke", dependencies=[Depends(authorize)])
    def revoke(payload: dict):
        _check_payload(payload, (), ("handle", "cycle_ref", "task_id"))
        if not any(k in payload for k in ("handle", "cycle_ref", "task_id")):
            raise HTTPException(422, "revoke requires handle, cycle_ref or task_id")
        try:
            removed = buffer.revoke(
                handle=payload.get("handle"),
                cycle_ref=payload.get("cycle_ref"),
                task_id=payload.get("task_id"),
            )
        except VisualError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"revoked": removed}

    app.include_router(router)
    return buffer
