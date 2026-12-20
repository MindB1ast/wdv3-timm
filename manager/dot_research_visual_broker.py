"""Trusted local issuance broker for prepared visual images (task 5.2).

Separate loopback HTTP process, isolated from the MCP surface: the MCP
server holds NO Manager access and NO buffer files -- it only forwards
``(ref, token subject)`` here. For EVERY issuance this broker
re-checks, live and fail-closed:

- buffer entry integrity/expiry and its EXPLICIT operator confirmation
  (``confirmed_sha256`` must equal the entry digest);
- coordinator cycle: recipient == token subject, state is an active
  waiting state (never paused/finished/stopped), no pending stop
  command, deadline unexpired, task attached as intent ``task_ref``;
- grant/run pins: run_access(search=True) repeated now, permission row
  for (grant, run) in this cycle, snapshot_digest recomputed == pin,
  versions_digest == pin;
- the real sender's current status: claimed, claim_count == prepared
  claim number, lease unexpired;
- for user-pixel entries, a signed gate record bound to a SEPARATE
  gate cycle (same subject + integration version, HMAC-verified);
- per-cycle issuance budget (default 4 TOTAL per cycle, persisted in a
  locked ledger; corrupt ledger = deny, never reset).

After the blocking sender.status call, time, cycle state, stop
pending, revocation and entry binding are all re-verified before a
single byte is returned. Run: ``python -m
manager.dot_research_visual_broker`` with env
``DOT_VISUAL_BUFFER_DIR``, ``DOT_VISUAL_BROKER_TOKEN``,
``DOT_VISUAL_MANAGER_DATA``, ``DOT_VISUAL_BRIDGE_DB``,
``DOT_VISUAL_SENDER_PYTHON``, ``DOT_VISUAL_GATE_FILE``,
``DOT_VISUAL_GATE_KEY``, ``DOT_VISUAL_INTEGRATION_VERSION``,
``DOT_VISUAL_BROKER_PORT`` (default 8804, loopback only).
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from manager import optimizer_data as data
from manager import optimizer_store as store_mod
from manager.dot_research_visual import MAX_IMAGE_BYTES, VisualBuffer, VisualError
from manager.dot_research_visual_gate import verify_gate_record
from manager.optimizer_contract import digest as contract_digest
from manager.optimizer_contract import snapshot_digest

WAITING_STATES = ("awaiting_dot", "checking", "series", "reconciling")
TERMINAL_OR_PAUSED = ("finished", "stopped", "paused")


class BrokerDenied(Exception):
    pass


def _parse_iso(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


class VisualBroker:
    def __init__(
        self,
        *,
        buffer,
        store,
        sender_status,
        gate_loader=None,
        gate_key=b"",
        integration_version="1",
        api=None,
        max_per_cycle=4,
        ledger_path=None,
        now_fn=None,
    ):
        self.buffer = buffer
        self.store = store
        self.sender_status = sender_status  # async callable(task_id, subject) -> dict
        self.gate_loader = gate_loader or (lambda: None)
        self.gate_key = bytes(gate_key) if isinstance(gate_key, (bytes, bytearray)) else str(gate_key).encode()
        self.integration_version = str(integration_version)
        self.api = api
        self._now_fn = now_fn or time.time
        self.max_per_cycle = int(max_per_cycle)
        self.ledger_path = Path(ledger_path) if ledger_path else Path(buffer.root) / "issuance-ledger.json"

    # -- ledger: interprocess-locked, fail-closed --------------------------
    @contextmanager
    def _ledger_lock(self):
        lock_path = self.ledger_path.with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        try:
            if os.name == "nt":
                import msvcrt

                for _ in range(100):
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.01)
                else:
                    raise BrokerDenied("ledger lock unavailable")
                try:
                    yield
                finally:
                    try:
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _load_ledger(self):
        """Strict ledger parse: v2 {counts, refs}; v1 {cycle: int} migrates
        counts only (refs unknown). Anything else is corruption -> deny."""
        if not self.ledger_path.is_file():
            return {"counts": {}, "refs": {}}
        try:
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except Exception:
            raise BrokerDenied("ledger corrupt") from None
        if not isinstance(raw, dict):
            raise BrokerDenied("ledger corrupt")
        if set(raw) <= {"counts", "refs"} and ("counts" in raw or "refs" in raw):
            counts, refs = raw.get("counts", {}), raw.get("refs", {})
            if not isinstance(counts, dict) or not isinstance(refs, dict):
                raise BrokerDenied("ledger corrupt")
            if any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in counts.items()):
                raise BrokerDenied("ledger corrupt")
            if any(not isinstance(k, str) or not isinstance(v, list) or any(not isinstance(x, str) for x in v)
                   for k, v in refs.items()):
                raise BrokerDenied("ledger corrupt")
            return {"counts": dict(counts), "refs": {k: list(v) for k, v in refs.items()}}
        if any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in raw.items()):
            raise BrokerDenied("ledger corrupt")
        return {"counts": dict(raw), "refs": {}}

    def journal(self, cycle_ref):
        """Handles successfully issued for one cycle (corrupt ledger = deny)."""
        with self._ledger_lock():
            return tuple(self._load_ledger()["refs"].get(cycle_ref, []))

    def _consume_budget(self, cycle_ref, ref):
        with self._ledger_lock():
            ledger = self._load_ledger()
            count = ledger["counts"].get(cycle_ref, 0)
            if count >= self.max_per_cycle:
                raise BrokerDenied("per-cycle issuance limit reached")
            ledger["counts"][cycle_ref] = count + 1
            ledger["refs"].setdefault(cycle_ref, []).append(ref)
            tmp = self.ledger_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ledger), encoding="utf-8")
            tmp.replace(self.ledger_path)
            return count + 1

    # -- live cycle/permission checks ----------------------------------------
    def _check_cycle(self, cycle, subject, moment, cycle_id=None):
        if cycle is None or cycle.get("recipient") != subject:
            raise BrokerDenied("denied")
        if cycle.get("state") not in WAITING_STATES:
            raise BrokerDenied("denied")
        deadline = cycle.get("deadline_at")
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not deadline > moment:
            raise BrokerDenied("denied")
        pending = self.store.pending_commands(cycle_id) if hasattr(self.store, "pending_commands") else []
        if any(isinstance(c, dict) and c.get("action") == "stop" for c in pending):
            raise BrokerDenied("denied")
        try:
            recon = self.store.needs_reconciliation(cycle_id)
        except Exception:
            raise BrokerDenied("denied") from None
        if "stop_pending_confirmation" in (recon.get("reasons") or []):
            raise BrokerDenied("denied")

    def _check_pins(self, entry, cycle):
        if entry.kind == "control":
            return  # generated forms have no Manager run pins by design
        if self.api is None or not entry.grant_name or not entry.run_id:
            raise BrokerDenied("denied")
        perm = next(
            (
                p for p in (cycle.get("permissions") or [])
                if p.get("grant_name") == entry.grant_name and p.get("run_id") == entry.run_id
            ),
            None,
        )
        if perm is None:
            raise BrokerDenied("denied")
        if entry.snapshot_digest != perm.get("snapshot_digest") or entry.versions_digest != perm.get("versions_digest"):
            raise BrokerDenied("denied")
        try:
            with self.api.catalog.open() as db:
                db.execute("BEGIN")
                _name, access = self.api.run_access(
                    db, entry.grant_name, entry.run_id, "api", search=True
                )
                snap_dig = snapshot_digest(data.search_snapshot(db, access.split_id))
                run = store_mod.run(db, entry.run_id)
                vers_dig = contract_digest(run.get("versions") or {})
        except BrokerDenied:
            raise
        except Exception:
            raise BrokerDenied("denied") from None
        if snap_dig != perm.get("snapshot_digest") or vers_dig != perm.get("versions_digest"):
            raise BrokerDenied("denied")

    # -- core issuance -------------------------------------------------------
    def issue(self, ref, subject, *, now=None):
        moment = time.time() if now is None else float(now)
        if not isinstance(ref, str) or not ref or not isinstance(subject, str) or not subject:
            raise BrokerDenied("denied")
        try:
            raw, entry = self.buffer.load(ref, now=moment)
        except VisualError:
            raise BrokerDenied("denied") from None
        if not entry.task_id:
            raise BrokerDenied("denied")  # reserved but not yet bound to a task
        if not entry.confirmed_sha256 or entry.confirmed_sha256 != entry.sha256:
            raise BrokerDenied("denied")
        if entry.subject != subject:
            raise BrokerDenied("denied")
        try:
            cycle = self.store.get_cycle(entry.cycle_ref)
            self._check_cycle(cycle, subject, moment, entry.cycle_ref)
            self._check_pins(entry, cycle)
            intents = self.store.intents(entry.cycle_ref, limit=1000)
        except BrokerDenied:
            raise
        except Exception:
            raise BrokerDenied("denied") from None
        pending = [
            i for i in intents
            if i.get("task_ref") == entry.task_id and i.get("status", "pending") == "pending"
        ]
        if len(pending) != 1:
            raise BrokerDenied("denied")  # only the current pending task may issue
        if entry.kind == "user":
            record = self.gate_loader()
            if (
                not isinstance(record, dict)
                or record.get("cycle_ref") == entry.cycle_ref
                or not verify_gate_record(
                    record, self.gate_key, subject=subject, integration_version=self.integration_version
                )
            ):
                raise BrokerDenied("denied")
        elif entry.kind != "control":
            raise BrokerDenied("denied")
        try:
            status = asyncio.run(self.sender_status(entry.task_id, subject))
        except BrokerDenied:
            raise
        except Exception:
            raise BrokerDenied("denied") from None
        if not isinstance(status, dict):
            raise BrokerDenied("denied")
        if status.get("task_id") != entry.task_id or status.get("target_principal") != subject:
            raise BrokerDenied("denied")
        if status.get("state") != "claimed" or status.get("claim_count") != entry.claim_no:
            raise BrokerDenied("denied")
        lease_until = _parse_iso(status.get("lease_expires_at"))
        if lease_until is None or not lease_until > moment:
            raise BrokerDenied("denied")

        # Post-status re-verification (fresh time, cycle, revocation,
        # entry binding) -- nothing is issued on stale checks.
        moment2 = float(self._now_fn())
        try:
            raw2, entry2 = self.buffer.load(ref, now=moment2)
        except VisualError:
            raise BrokerDenied("denied") from None
        if (
            entry2.sha256 != entry.sha256
            or entry2.confirmed_sha256 != entry.confirmed_sha256
            or entry2.kind != entry.kind
            or entry2.subject != entry.subject
            or entry2.cycle_ref != entry.cycle_ref
            or entry2.task_id != entry.task_id
            or entry2.claim_no != entry.claim_no
            or entry2.grant_name != entry.grant_name
            or entry2.run_id != entry.run_id
            or entry2.snapshot_digest != entry.snapshot_digest
            or entry2.versions_digest != entry.versions_digest
        ):
            raise BrokerDenied("denied")
        try:
            cycle2 = self.store.get_cycle(entry.cycle_ref)
            self._check_cycle(cycle2, subject, moment2, entry.cycle_ref)
            self._check_pins(entry2, cycle2)
            intents2 = self.store.intents(entry.cycle_ref, limit=1000)
        except BrokerDenied:
            raise
        except Exception:
            raise BrokerDenied("denied") from None
        pending2 = [
            i for i in intents2
            if i.get("task_ref") == entry.task_id and i.get("status", "pending") == "pending"
        ]
        if len(pending2) != 1:
            raise BrokerDenied("denied")
        if not lease_until > moment2:
            raise BrokerDenied("denied")
        if len(raw2) > MAX_IMAGE_BYTES:
            raise BrokerDenied("denied")
        self._consume_budget(entry.cycle_ref, entry.handle)
        return raw2, entry2


def make_real_sender_status(*, db_path, sender_python, repo_root):
    """Live sender status via the real stdio sender (per-call process)."""
    from manager.dot_research_sender import DotResearchSender

    async def status(task_id, subject):
        sender = DotResearchSender(
            db_path=db_path,
            target_subject=subject,
            sender_python=sender_python,
            repo_root=repo_root,
        )
        return await sender.status(task_id)

    return status


def load_gate_file(path):
    def loader():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    return loader


def make_server(broker, token, host="127.0.0.1", port=8804):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/healthz":
                self._reply(200, {"ok": True})
            else:
                self._reply(404, {"ok": False, "error": "denied"})

        def do_POST(self):
            if self.path.split("?")[0] != "/issue":
                self._reply(404, {"ok": False, "error": "denied"})
                return
            given = self.headers.get("X-Visual-Broker-Token") or ""
            if not token or not hmac.compare_digest(given, token):
                self._reply(403, {"ok": False, "error": "denied"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            except Exception:
                self._reply(400, {"ok": False, "error": "denied"})
                return
            if not isinstance(payload, dict) or set(payload) != {"ref", "subject"}:
                self._reply(400, {"ok": False, "error": "denied"})
                return
            try:
                raw, entry = broker.issue(payload["ref"], payload["subject"])
            except BrokerDenied:
                self._reply(403, {"ok": False, "error": "denied"})
                return
            except Exception:
                self._reply(403, {"ok": False, "error": "denied"})
                return
            self._reply(
                200,
                {
                    "ok": True,
                    "image_b64": base64.b64encode(raw).decode("ascii"),
                    "sha256": entry.sha256,
                    "width": entry.width,
                    "height": entry.height,
                },
            )

    return ThreadingHTTPServer((host, port), Handler)


def main():
    buffer_dir = os.environ.get("DOT_VISUAL_BUFFER_DIR")
    token = os.environ.get("DOT_VISUAL_BROKER_TOKEN")
    manager_data = os.environ.get("DOT_VISUAL_MANAGER_DATA")
    bridge_db = os.environ.get("DOT_VISUAL_BRIDGE_DB")
    sender_python = os.environ.get("DOT_VISUAL_SENDER_PYTHON")
    gate_file = os.environ.get("DOT_VISUAL_GATE_FILE")
    gate_key = os.environ.get("DOT_VISUAL_GATE_KEY", "")
    integration_version = os.environ.get("DOT_VISUAL_INTEGRATION_VERSION", "1")
    port_raw = os.environ.get("DOT_VISUAL_BROKER_PORT", "8804")
    if not all([buffer_dir, token, manager_data, bridge_db, sender_python, gate_key]):
        raise SystemExit(
            "DOT_VISUAL_BUFFER_DIR/BROKER_TOKEN/MANAGER_DATA/BRIDGE_DB/SENDER_PYTHON/GATE_KEY are required"
        )
    from manager.catalog import Catalog
    from manager.dot_research_store import DotResearchStore
    from manager.optimizer_api import OptimizerAccess

    repo_root = Path(__file__).resolve().parents[1]
    catalog = Catalog(Path(manager_data))
    broker = VisualBroker(
        buffer=VisualBuffer(Path(buffer_dir)),
        store=DotResearchStore(catalog),
        sender_status=make_real_sender_status(
            db_path=Path(bridge_db), sender_python=Path(sender_python), repo_root=repo_root
        ),
        gate_loader=load_gate_file(gate_file) if gate_file else (lambda: None),
        gate_key=gate_key.encode(),
        integration_version=integration_version,
        api=OptimizerAccess(catalog),
    )
    server = make_server(broker, token, host="127.0.0.1", port=int(port_raw))
    server.serve_forever()


if __name__ == "__main__":
    main()
