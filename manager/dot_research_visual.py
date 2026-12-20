"""Operator-prepared visual buffer and issuance checks (tasks 5.1-5.2).

Only images explicitly prepared by the operator (exact preview or a
crop of a search frame) can enter the buffer. Every issuance re-checks
subject, cycle, task, claim number, expiry and a live permission
predicate -- fail closed on any mismatch, missing state, or expiry.
The buffer directory is per-user local storage; entries hold only the
prepared PNG bytes plus opaque metadata (no paths, no frame ids).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from manager import optimizer_data as data
from manager import optimizer_store as store_module
from manager.optimizer_contract import ContractError, digest as contract_digest, snapshot_digest

try:
    from fastapi import HTTPException as _HttpDenied
except Exception:  # pragma: no cover
    _HttpDenied = ()

MAX_IMAGE_BYTES = 256 * 1024
MAX_ITEMS_PER_CLAIM = 4
MAX_TTL_S = 120
_HANDLE_RE = re.compile(r"^[0-9a-f]{32}$")


class VisualError(Exception):
    """Visual preparation/issuance denied (safe message only)."""


@dataclass(frozen=True)
class BufferEntry:
    handle: str
    cycle_ref: str
    task_id: str
    claim_no: int
    subject: str
    expires_at: float
    width: int
    height: int
    sha256: str
    bbox: object = None  # tuple(x0,y0,x1,y1) or None
    kind: str = "user"  # "control" (locally generated blind forms) | "user" (project pixels)
    confirmed_sha256: str = ""  # set ONLY by explicit operator confirmation after preview
    ttl_s: int = 120
    grant_name: str = ""
    run_id: str = ""
    snapshot_digest: str = ""
    versions_digest: str = ""


class VisualBuffer:
    """Filesystem buffer of operator-prepared images (owner-local)."""

    def __init__(self, root, *, max_bytes=MAX_IMAGE_BYTES, max_per_claim=MAX_ITEMS_PER_CLAIM, default_ttl_s=MAX_TTL_S):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.max_per_claim = int(max_per_claim)
        self.default_ttl_s = int(default_ttl_s)

    # -- internals ---------------------------------------------------------
    def _paths(self, handle):
        return self.root / f"{handle}.png", self.root / f"{handle}.json"

    def _read_entry(self, handle):
        if not _HANDLE_RE.fullmatch(handle or ""):
            raise VisualError("invalid handle")
        meta_path = self._paths(handle)[1]
        if not meta_path.is_file():
            raise VisualError("unknown handle")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            raise VisualError("corrupt buffer entry") from None
        bbox = meta.get("bbox")
        return BufferEntry(
            handle=handle,
            cycle_ref=str(meta["cycle_ref"]),
            task_id=str(meta["task_id"]),
            claim_no=int(meta["claim_no"]),
            subject=str(meta["subject"]),
            expires_at=float(meta["expires_at"]),
            width=int(meta["width"]),
            height=int(meta["height"]),
            sha256=str(meta["sha256"]),
            bbox=tuple(bbox) if isinstance(bbox, list) and len(bbox) == 4 else None,
            kind=str(meta.get("kind") or "user"),
            confirmed_sha256=str(meta.get("confirmed_sha256") or ""),
            ttl_s=int(meta.get("ttl_s") or 120),
            grant_name=str(meta.get("grant_name") or ""),
            run_id=str(meta.get("run_id") or ""),
            snapshot_digest=str(meta.get("snapshot_digest") or ""),
            versions_digest=str(meta.get("versions_digest") or ""),
        )

    def _entries(self):
        entries = []
        for meta_path in sorted(self.root.glob("*.json")):
            try:
                entries.append(self._read_entry(meta_path.stem))
            except Exception:
                continue
        return entries

    def _purge(self, handle):
        for path in self._paths(handle):
            try:
                path.unlink()
            except OSError:
                pass

    # -- API -----------------------------------------------------------------
    def put(self, png, *, cycle_ref, task_id, claim_no, subject, width, height, bbox=None, ttl_s=None, now=None, kind="user", grant_name="", run_id="", snapshot_digest="", versions_digest=""):
        if not isinstance(png, (bytes, bytearray)) or not png:
            raise VisualError("image bytes expected")
        if len(png) > self.max_bytes:
            raise VisualError("prepared image exceeds size limit")
        for label, value in (("cycle_ref", cycle_ref), ("subject", subject)):
            if not isinstance(value, str) or not value.strip():
                raise VisualError(f"{label}: expected non-empty string")
        if not isinstance(task_id, str):
            raise VisualError("task_id: expected string (empty = reserved, bind later)")
        if type(claim_no) is not int or claim_no < 1:
            raise VisualError("claim_no: expected positive integer")
        if kind not in ("control", "user"):
            raise VisualError("kind: expected 'control' or 'user'")
        ttl = self.default_ttl_s if ttl_s is None else ttl_s
        if type(ttl) is not int or not 1 <= ttl <= MAX_TTL_S:
            raise VisualError(f"ttl_s: expected integer 1..{MAX_TTL_S}")
        moment = time.time() if now is None else float(now)
        active = [
            e for e in self._entries()
            if e.expires_at > moment and e.cycle_ref == cycle_ref and e.task_id == task_id and e.claim_no == claim_no
        ]
        if len(active) >= self.max_per_claim:
            raise VisualError("per-claim image limit reached")
        handle = uuid.uuid4().hex
        digest = sha256(bytes(png)).hexdigest()
        entry = BufferEntry(
            handle=handle, cycle_ref=cycle_ref, task_id=task_id, claim_no=claim_no,
            subject=subject, expires_at=moment + ttl, width=int(width), height=int(height),
            sha256=digest, bbox=tuple(bbox) if bbox else None,
            kind=kind, confirmed_sha256="", ttl_s=ttl,
            grant_name=grant_name, run_id=run_id,
            snapshot_digest=snapshot_digest, versions_digest=versions_digest,
        )
        data_path, meta_path = self._paths(handle)
        meta_path.write_text(
            json.dumps(
                {
                    "cycle_ref": entry.cycle_ref,
                    "task_id": entry.task_id,
                    "claim_no": entry.claim_no,
                    "subject": entry.subject,
                    "expires_at": entry.expires_at,
                    "width": entry.width,
                    "height": entry.height,
                    "sha256": entry.sha256,
                    "kind": entry.kind,
                    "confirmed_sha256": entry.confirmed_sha256,
                    "ttl_s": entry.ttl_s,
                    "grant_name": entry.grant_name,
                    "run_id": entry.run_id,
                    "snapshot_digest": entry.snapshot_digest,
                    "versions_digest": entry.versions_digest,
                    "bbox": list(entry.bbox) if entry.bbox else None,
                }
            ),
            encoding="utf-8",
        )
        data_path.write_bytes(bytes(png))
        return entry

    def load(self, handle, *, now=None):
        entry = self._read_entry(handle)
        moment = time.time() if now is None else float(now)
        if entry.expires_at <= moment:
            self._purge(handle)
            raise VisualError("prepared image expired")
        data_path, _meta = self._paths(handle)
        if not data_path.is_file():
            raise VisualError("unknown handle")
        raw = data_path.read_bytes()
        if sha256(raw).hexdigest() != entry.sha256:
            self._purge(handle)
            raise VisualError("prepared image integrity check failed")
        return raw, entry

    def confirm(self, handle, digest, *, now=None):
        """Explicit operator confirmation of exactly this prepared bytes.

        Must be called after the operator previewed the entry; the
        digest must equal the entry's actual sha256. Until this succeeds
        (and whenever it does not match), issuance is denied.
        """
        raw, entry = self.load(handle, now=now)
        if not isinstance(digest, str) or digest != entry.sha256:
            raise VisualError("confirmation digest mismatch")
        _data_path, meta_path = self._paths(handle)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["confirmed_sha256"] = digest
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return entry

    def bind(self, handle, *, task_id, claim_no=None, now=None):
        """Bind a reserved entry (task_id="") to its confirmed bridge task.

        Refs must reach Dot inside the immutable submit text BEFORE the
        bridge assigns task_id, so entries are reserved pre-submit and
        bound immediately after submit returns (by idempotency key) --
        no issuance is possible before binding. TTL restarts at bind
        time (the claim window), not at reservation time. Binding an
        already-bound entry, or with a claim number different from the
        reserved expected claim, is refused.
        """
        if not isinstance(task_id, str) or not task_id.strip():
            raise VisualError("bind: task_id expected non-empty string")
        moment = time.time() if now is None else float(now)
        entry = self._read_entry(handle)
        if entry.task_id:
            raise VisualError("entry already bound")
        if claim_no is not None and claim_no != entry.claim_no:
            raise VisualError("bind claim_no does not match reservation")
        _data_path, meta_path = self._paths(handle)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["task_id"] = task_id
        meta["expires_at"] = moment + entry.ttl_s
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return self._read_entry(handle)

    def verify_and_load(self, handle, *, subject, cycle_ref, task_id, claim_no, permission_check, now=None):
        """Re-verify every binding at issuance time; fail closed."""
        if not callable(permission_check):
            raise VisualError("permission check unavailable")
        raw, entry = self.load(handle, now=now)
        if not entry.confirmed_sha256 or entry.confirmed_sha256 != entry.sha256:
            raise VisualError("preview not confirmed by operator")
        if entry.subject != subject:
            raise VisualError("subject mismatch")
        if entry.cycle_ref != cycle_ref:
            raise VisualError("cycle mismatch")
        if entry.task_id != task_id:
            raise VisualError("task mismatch")
        if entry.claim_no != claim_no:
            raise VisualError("claim mismatch")
        if permission_check(entry) is not True:
            raise VisualError("permission denied")
        return raw, entry

    def revoke(self, *, handle=None, cycle_ref=None, task_id=None):
        if handle is None and cycle_ref is None and task_id is None:
            raise VisualError("revoke requires handle, cycle_ref or task_id")
        removed = 0
        for entry in self._entries():
            if handle is not None and entry.handle != handle:
                continue
            if cycle_ref is not None and entry.cycle_ref != cycle_ref:
                continue
            if task_id is not None and entry.task_id != task_id:
                continue
            self._purge(entry.handle)
            removed += 1
        return removed

    def purge_expired(self, *, now=None):
        moment = time.time() if now is None else float(now)
        removed = 0
        for entry in self._entries():
            if entry.expires_at <= moment:
                self._purge(entry.handle)
                removed += 1
        return removed


def prepare_search_image(api, grant_name, run_id, frame_ref, buffer, *, cycle_ref, task_id, claim_no, subject, bbox=None, ttl_s=None, coordinator_store=None):
    """Prepare (orient, optional crop, strip metadata) one search frame
    into the buffer as a USER entry (kind is never caller-selectable;
    control entries come only from prepare_control_form). Operator-only
    entry point (router enforces role); frame access is re-checked with
    run_access(search=True) and bound to this cycle's permission pins."""
    from io import BytesIO

    from PIL import Image, ImageOps

    name = grant_name
    snap_dig = ""
    vers_dig = ""
    try:
        with api.catalog.open(True) as db:
            db.execute("BEGIN")
            name, access = api.run_access(db, grant_name, run_id, "api", search=True)
            if coordinator_store is not None:
                # Bind the choice to this cycle's authorized task: the cycle
                # must exist, be live for the same recipient, and already
                # carry this task as an attached intent reference.
                cycle = coordinator_store.get_cycle(cycle_ref)
                if cycle is None or cycle.get("recipient") != subject:
                    raise VisualError("cycle/recipient mismatch")
                if cycle.get("state") in ("finished", "stopped", "paused"):
                    raise VisualError("cycle is not active")
                if float(cycle.get("deadline_at") or 0) <= time.time():
                    raise VisualError("cycle deadline passed")
                intents = coordinator_store.intents(cycle_ref, limit=1000)
                if not any(i.get("task_ref") == task_id for i in intents):
                    raise VisualError("task is not attached to this cycle")
                perm = next(
                    (
                        p for p in (cycle.get("permissions") or [])
                        if p.get("grant_name") == name and p.get("run_id") == run_id
                    ),
                    None,
                )
                if perm is None:
                    raise VisualError("grant/run are not permissions of this cycle")
                snap_dig = snapshot_digest(data.search_snapshot(db, access.split_id))
                if perm.get("snapshot_digest") and snap_dig != perm["snapshot_digest"]:
                    raise VisualError("snapshot pin mismatch")
                run_row = store_module.run(db, run_id)
                vers_dig = contract_digest(run_row.get("versions") or {})
                if perm.get("versions_digest") and vers_dig != perm["versions_digest"]:
                    raise VisualError("versions pin mismatch")
            data.guard_api_params(db, access, {"frame_ref": frame_ref})
            frame = data.resolve_frame(db, access, frame_ref)
            root = Path(api.queues[name].worker.settings["dataset_root"])
            path = (root / frame["id"]).resolve(strict=True)
            if not path.is_relative_to(root) or path.relative_to(root).as_posix() != frame["id"]:
                raise VisualError("frame path escapes dataset root")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != frame["image_sha256"]:
                raise VisualError("frame bytes do not match the pinned snapshot")
    except VisualError:
        raise
    except (data.AccessDenied, data.SplitError, ContractError, KeyError, TypeError, ValueError, OSError) + ((_HttpDenied,) if isinstance(_HttpDenied, type) else ()):  # noqa: E501
        raise VisualError("prepare denied") from None

    with Image.open(BytesIO(raw)) as original:
        oriented = ImageOps.exif_transpose(original)
        with oriented.convert("RGBA") as rgba, Image.new("RGBA", rgba.size, "white") as base:
            base.alpha_composite(rgba)
            with base.convert("RGB") as image:
                view = image
                crop_box = None
                if bbox is not None:
                    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or any(type(v) is not int for v in bbox):
                        raise VisualError("bbox: expected four integers")
                    x0, y0, x1, y1 = bbox
                    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                        raise VisualError("bbox outside frame")
                    crop_box = (x0, y0, x1, y1)
                    view = image.crop(crop_box)
                encoded, enc_w, enc_h = _encode_clean(view, buffer.max_bytes)
                entry = buffer.put(
                    encoded,
                    cycle_ref=cycle_ref,
                    task_id=task_id,
                    claim_no=claim_no,
                    subject=subject,
                    width=enc_w,
                    height=enc_h,
                    bbox=crop_box,
                    ttl_s=ttl_s,
                    kind="user",
                    grant_name=name,
                    run_id=run_id,
                    snapshot_digest=snap_dig,
                    versions_digest=vers_dig,
                )
                return entry


def _encode_clean(image, max_bytes):
    from io import BytesIO

    from PIL import Image

    view = image
    for _ in range(20):
        view.info.clear()
        out = BytesIO()
        view.save(out, format="PNG", optimize=True)
        if len(out.getvalue()) <= max_bytes:
            return out.getvalue(), view.width, view.height
        if view.width <= 1 or view.height <= 1:
            break
        view = view.resize((max(1, int(view.width * 0.8)), max(1, int(view.height * 0.8))))
    raise VisualError("prepared image exceeds size limit")


CONTROL_SHAPES = ("circle", "square", "triangle", "diamond")
CONTROL_COLORS = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 180, 60), "yellow": (230, 200, 30), "black": (20, 20, 20)}
CONTROL_POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right", "center")


def prepare_control_form(buffer, *, cycle_ref, task_id, claim_no, subject, shape, color, position, crop=None, ttl_s=None):
    """Generate a synthetic control form locally (never project pixels).

    This is the ONLY source of kind="control" entries. The caller
    (coordinator, before the claim) preallocates refs with the expected
    next claim number; the broker re-verifies the actual claim_count.
    """
    from io import BytesIO

    from PIL import Image, ImageDraw

    if shape not in CONTROL_SHAPES:
        raise VisualError("shape: unsupported control shape")
    if color not in CONTROL_COLORS:
        raise VisualError("color: unsupported control color")
    if position not in CONTROL_POSITIONS:
        raise VisualError("position: unsupported control position")
    size = 96
    with Image.new("RGB", (size, size), "white") as image:
        draw = ImageDraw.Draw(image)
        cx, cy = {
            "top-left": (24, 24),
            "top-right": (72, 24),
            "bottom-left": (24, 72),
            "bottom-right": (72, 72),
            "center": (48, 48),
        }[position]
        r = 16
        fill = CONTROL_COLORS[color]
        if shape == "circle":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
        elif shape == "square":
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill)
        elif shape == "triangle":
            draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=fill)
        else:  # diamond
            draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=fill)
        view = image
        if crop is not None:
            if not isinstance(crop, (list, tuple)) or len(crop) != 4 or any(type(v) is not int for v in crop):
                raise VisualError("crop: expected four integers")
            x0, y0, x1, y1 = crop
            if not (0 <= x0 < x1 <= size and 0 <= y0 < y1 <= size):
                raise VisualError("crop outside form")
            view = image.crop((x0, y0, x1, y1))
        encoded, enc_w, enc_h = _encode_clean(view, buffer.max_bytes)
        return buffer.put(
            encoded,
            cycle_ref=cycle_ref,
            task_id=task_id,
            claim_no=claim_no,
            subject=subject,
            width=enc_w,
            height=enc_h,
            bbox=tuple(crop) if crop else None,
            ttl_s=ttl_s,
            kind="control",
        )
