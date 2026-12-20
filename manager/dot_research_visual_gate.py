"""Offline blind-gate mechanism for task 5.3 (does NOT close 5.3).

Two RANDOM control frames and two crops OF THOSE SAME frames, generated
locally (never project pixels), with an unpredictable key committed by
digest BEFORE submit. The submit text carries only opaque refs (no
hints). Refs are reserved before submit (the bridge assigns task_id
later) and bound to the confirmed task/claim immediately after submit
returns -- no issuance is possible before binding, and the entry TTL
runs from bind time. Answers are scored exactly against the hidden
key AND cross-checked against the broker journal (four distinct
issuances for this task): correct guesses without actually receiving
the images do not pass.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

from manager.dot_research_visual import CONTROL_COLORS, prepare_control_form
from manager.optimizer_contract import canonical

_SHAPES = ("circle", "square", "triangle", "diamond")
_COLORS = tuple(CONTROL_COLORS)
_POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right", "center")
_CROP_BY_POSITION = {
    "top-left": (0, 0, 48, 48),
    "top-right": (48, 0, 96, 48),
    "bottom-left": (0, 48, 48, 96),
    "bottom-right": (48, 48, 96, 96),
    "center": (24, 24, 72, 72),
}


def generate_blind_key(rng=None):
    """Unpredictable key: two scenes, each used once whole and once cropped."""
    rng = rng or secrets.SystemRandom()
    scenes = []
    used = set()
    while len(scenes) < 2:
        scene = {
            "shape": rng.choice(_SHAPES),
            "color": rng.choice(_COLORS),
            "position": rng.choice(_POSITIONS),
        }
        marker = (scene["shape"], scene["color"], scene["position"])
        if marker not in used:
            used.add(marker)
            scenes.append(scene)
    items = []
    for index, scene in enumerate(scenes):
        items.append({"id": f"c{index + 1}", "kind": "frame", **scene})
    for index, scene in enumerate(scenes):
        items.append(
            {
                "id": f"c{index + 3}",
                "kind": "crop",
                "scene": index,
                "crop": list(_CROP_BY_POSITION[scene["position"]]),
                # The shape sits at the crop center by construction.
                "shape": scene["shape"],
                "color": scene["color"],
                "position": "center",
            }
        )
    return {"items": items}


def key_digest(key):
    return hashlib.sha256(canonical(key).encode("utf-8")).hexdigest()


def results_digest(answers):
    material = {str(k): dict(v or {}) for k, v in sorted((answers or {}).items())}
    return hashlib.sha256(canonical(material).encode("utf-8")).hexdigest()


def score_answers(key, answers):
    """Exact scoring: shape+color+position must all match per item."""
    answers = answers or {}
    per_item = {}
    for item in key.get("items", []):
        got = answers.get(item["id"]) or {}
        per_item[item["id"]] = (
            str(got.get("shape", "")).lower() == item["shape"]
            and str(got.get("color", "")).lower() == item["color"]
            and str(got.get("position", "")).lower() == item["position"]
        )
    correct = sum(1 for ok in per_item.values() if ok)
    return {
        "passed": correct == len(per_item) == 4,
        "correct_count": correct,
        "total": len(per_item),
        "per_item": per_item,
    }


def prepare_blind_forms(buffer, *, cycle_ref, subject, ttl_s=120):
    """Reserve the four control refs BEFORE submit (task_id unbound).

    Returns (key, {item_id: handle}). The caller embeds only the opaque
    handles in the submit text, then binds them via ``buffer.bind``
    once the bridge task_id is known -- issuance is impossible before.
    """
    key = generate_blind_key()
    scenes = []
    items = key["items"]
    for item in items[:2]:
        scenes.append(item)
    refs = {}
    for item in items:
        source = scenes[item["scene"]] if item["kind"] == "crop" else item
        entry = prepare_control_form(
            buffer,
            cycle_ref=cycle_ref,
            task_id="",
            claim_no=1,  # expected first claim of the freshly submitted task
            subject=subject,
            shape=source["shape"],
            color=source["color"],
            position=source["position"],
            crop=tuple(item["crop"]) if item["kind"] == "crop" else None,
            ttl_s=ttl_s,
        )
        refs[item["id"]] = entry.handle
    return key, refs


def analyze_form(png_bytes):
    """Simulated vision for offline tests: read shape/color/position."""
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(png_bytes)) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        pixels = rgb.load()
        points = []
        color_sums = [0, 0, 0]
        for y in range(height):
            for x in range(width):
                r, g, b = pixels[x, y][:3]
                if r < 250 or g < 250 or b < 250:
                    points.append((x, y))
                    color_sums[0] += r
                    color_sums[1] += g
                    color_sums[2] += b
    if not points:
        return {"shape": "unknown", "color": "unknown", "position": "center"}
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    fill = len(points) / max(bw * bh, 1)
    rows = {}
    for x, y in points:
        rows.setdefault(y, []).append(x)
    top_w = len(rows.get(y0, []))
    mid_w = len(rows.get((y0 + y1) // 2, []))
    bot_w = len(rows.get(y1, []))
    if fill > 0.9:
        shape = "square"
    elif top_w < 0.35 * bw and bot_w > 0.8 * bw:
        shape = "triangle"
    elif fill < 0.65 and mid_w > top_w and mid_w > bot_w:
        shape = "diamond"
    else:
        shape = "circle"
    avg = tuple(c / len(points) for c in color_sums)
    color = min(CONTROL_COLORS, key=lambda name: sum((a - b) ** 2 for a, b in zip(avg, CONTROL_COLORS[name])))
    cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
    if 0.35 <= cx <= 0.65 and 0.35 <= cy <= 0.65:
        position = "center"
    else:
        position = ("top" if cy < 0.5 else "bottom") + "-" + ("left" if cx < 0.5 else "right")
    return {"shape": shape, "color": color, "position": position}


@dataclass(frozen=True)
class GateRunReport:
    passed: bool
    correct_count: int
    journal_complete: bool
    journal_refs: tuple
    task_id: object = None
    gate_record: object = None
    reason: str = ""


def _signing_material(record):
    return canonical(
        {
            "passed": record.get("passed"),
            "subject": record.get("subject"),
            "cycle_ref": record.get("cycle_ref"),
            "integration_version": record.get("integration_version"),
            "key_digest": record.get("key_digest"),
            "results_digest": record.get("results_digest"),
        }
    ).encode("utf-8")


def sign_gate_record(key, answers, *, subject, cycle_ref, integration_version, signing_key):
    """Score answers and emit a signed gate record for this gate cycle."""
    score = score_answers(key, answers)
    record = {
        "passed": bool(score["passed"]),
        "subject": subject,
        "cycle_ref": cycle_ref,
        "integration_version": integration_version,
        "key_digest": key_digest(key),
        "results_digest": results_digest(answers),
        "correct_count": score["correct_count"],
        "total": score["total"],
    }
    record["signature"] = hmac.new(bytes(signing_key), _signing_material(record), hashlib.sha256).hexdigest()
    return record


def verify_gate_record(record, signing_key, *, subject, integration_version):
    """Broker-side verification: signature + bound subject/version.

    The gate cycle being separate from the user cycle is enforced by
    the broker (record cycle_ref must differ from the user entry's
    cycle); here we verify authenticity and binding fields only.
    """
    if not isinstance(record, dict) or record.get("passed") is not True:
        return False
    if record.get("subject") != subject or record.get("integration_version") != integration_version:
        return False
    if not signing_key:
        return False
    expected = hmac.new(bytes(signing_key), _signing_material(record), hashlib.sha256).hexdigest()
    given = record.get("signature")
    return isinstance(given, str) and hmac.compare_digest(given, expected)


def write_gate_record(path, key, answers, *, subject, cycle_ref, integration_version, signing_key):
    record = sign_gate_record(
        key, answers, subject=subject, cycle_ref=cycle_ref,
        integration_version=integration_version, signing_key=signing_key,
    )
    Path(path).write_text(json.dumps(record), encoding="utf-8")
    return record


def _parse_answers(result_text):
    if not isinstance(result_text, str):
        return {}
    start = result_text.find("{")
    end = result_text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        parsed = json.loads(result_text[start : end + 1])
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def run_blind_gate(
    *,
    buffer,
    sender,
    broker,
    subject,
    gate_cycle_ref,
    signing_key,
    integration_version="1",
    gate_path=None,
    idempotency_key=None,
    timeout_s=120,
    poll_s=2,
    dot_actor=None,
    intent_store=None,
    key_journal_path=None,
):
    """Full offline-capable 5.3 run: key -> reserve refs -> submit ->
    bind -> wait result -> score + broker journal -> signed record.

    ``sender`` is a DotResearchSender (real stdio); ``broker`` is the
    VisualBroker whose journal proves the four distinct issuances.
    The answerer (Dot) is external in live operation; ``dot_actor``
    (async callable(refs, task_id)) is the offline simulation hook
    invoked after binding, exactly where the real Dot would claim
    via the tunnel and report through the bridge.
    """
    if intent_store is None or key_journal_path is None:
        raise ValueError("run_blind_gate requires intent_store and key_journal_path (fail closed)")
    key, refs = prepare_blind_forms(buffer, cycle_ref=gate_cycle_ref, subject=subject)
    # Operator preview + confirm (offline driver: loads each prepared
    # image and confirms its digest; live operators do GET /preview then
    # POST /confirm with the digest of the bytes they actually received).
    for handle in refs.values():
        raw, entry = buffer.load(handle)
        buffer.confirm(handle, hashlib.sha256(raw).hexdigest())
    refs_text = ", ".join(f"{item}={refs[item]}" for item in sorted(refs))
    text = (
        "Blind visual check. Call image_content for each ref in order and "
        f"report JSON answers by item id (shape, color, position): {refs_text}"
    )
    # Random independent idempotency key (never derived from the blind
    # key), and the key itself is journaled to trusted local storage
    # BEFORE submit -- if the journal cannot be written, nothing is sent.
    idem = idempotency_key or f"visual-gate-{secrets.token_hex(12)}"
    journal = {
        "key": key,
        "key_digest": key_digest(key),
        "idempotency_key": idem,
        "refs": dict(refs),
        "subject": subject,
        "cycle_ref": gate_cycle_ref,
    }
    journal_path = Path(key_journal_path)
    try:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = journal_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(journal), encoding="utf-8")
        tmp.replace(journal_path)
    except OSError:
        raise RuntimeError("key journal unavailable; refusing to submit") from None
    sub = await sender.submit(
        text, idempotency_key=idem, kind="research", target_subject=subject
    )
    task_id = sub.get("task_id")
    if not task_id:
        return GateRunReport(False, 0, False, (), None, None, "submit_failed")
    status = await sender.status(task_id)
    claim_count = status.get("claim_count")
    if claim_count not in (0, 1):
        return GateRunReport(False, 0, False, (), task_id, None, "claim_count_unexpected")
    try:
        intent_store.attach_task(gate_cycle_ref, task_id, claim_no=1)
    except Exception:
        buffer.revoke(cycle_ref=gate_cycle_ref)
        return GateRunReport(False, 0, False, (), task_id, None, "intent_attach_failed")
    for handle in refs.values():
        buffer.bind(handle, task_id=task_id, claim_no=1)
    if dot_actor is not None:
        try:
            await dot_actor(dict(refs), task_id)
        except Exception:
            return GateRunReport(False, 0, False, tuple(broker.journal(gate_cycle_ref)), task_id, None, "actor_failed")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    state = status.get("state")
    while state not in ("reported", "cancelled", "expired") and loop.time() < deadline:
        await asyncio.sleep(poll_s)
        state = (await sender.status(task_id)).get("state")
    journal = tuple(broker.journal(gate_cycle_ref))
    journal_complete = set(refs.values()) <= set(journal) and len(set(journal) & set(refs.values())) == 4
    if state != "reported":
        return GateRunReport(False, 0, journal_complete, journal, task_id, None, f"not_reported:{state}")
    result = await sender.result(task_id)
    try:
        intent_store.settle_task(gate_cycle_ref, task_id)
    except Exception:
        pass
    buffer.revoke(cycle_ref=gate_cycle_ref)
    answers = _parse_answers(result.get("result") or "")
    score = score_answers(key, answers)
    passed = bool(score["passed"] and journal_complete)
    record = None
    if passed and gate_path:
        record = write_gate_record(
            gate_path, key, answers, subject=subject, cycle_ref=gate_cycle_ref,
            integration_version=integration_version, signing_key=signing_key,
        )
    return GateRunReport(
        passed=passed,
        correct_count=score["correct_count"],
        journal_complete=journal_complete,
        journal_refs=journal,
        task_id=task_id,
        gate_record=record,
        reason="" if passed else ("journal_incomplete" if not journal_complete else "answers_mismatch"),
    )
