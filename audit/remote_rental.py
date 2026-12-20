"""Operator CLI for a single supervised rental. All monetary values in kopecks."""
import argparse
from copy import deepcopy
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
import uuid
from urllib.error import HTTPError

from manager.locking import locked

from .remote_rental_gpu import (Blocked, GPU, PriceChanged, failure_code, identifier,
                                observation, recovery_reads, retry_reads)
from .remote_rental_stop import barrier


def number(n, minimum=0):
    if type(n) is not int or not minimum <= n <= 10**15:
        raise Blocked("Missing or invalid amount/rate")
    return n


def up(n, unit):
    return (n + unit - 1) // unit


@dataclass(frozen=True)
class Plan:
    offer_id: str
    template: str
    ssh_key_id: str
    disk_bytes: int
    upload_bytes: int
    download_bytes: int
    prepare_s: int
    work_s: int
    export_s: int
    stop_s: int
    retain_s: int
    budget_kop: int
    type: str = "on_demand"
    max_running_kop_h: int | None = None
    max_stopped_kop_h: int | None = None
    expected_traffic_kop_gb: int | None = None
    max_traffic_kop_gb: int | None = None

    def __post_init__(self):
        if self.expected_traffic_kop_gb is not None and self.max_traffic_kop_gb is not None:
            raise Blocked("Choose either exact or maximum traffic rate")
        if (self.max_running_kop_h is None) != (self.max_stopped_kop_h is None):
            raise Blocked("Both hourly limits are required together")
        for field, value in self.terms().items():
            if field in ("offer_id", "template", "ssh_key_id", "type"):
                identifier(value)
            else:
                zero_allowed = field in ("upload_bytes", "download_bytes", "expected_traffic_kop_gb",
                                         "max_traffic_kop_gb")
                number(value, 0 if zero_allowed else 1)
        if self.type != "on_demand" or self.disk_gb > 2000:
            raise Blocked("Only on-demand, up to 2000 GB")

    def check_restart(self, previous):
        if self.stop_s < 120:
            raise Blocked("Start requires stop_s >= 120")
        limits = {"prepare_s", "work_s", "export_s", "stop_s", "retain_s",
                  "upload_bytes", "download_bytes", "budget_kop"}
        for field, value in asdict(self).items():
            old = getattr(previous, field)
            if field in limits:
                if value > old:
                    raise Blocked(f"Start cannot increase {field}")
            elif value != old:
                raise Blocked(f"Start cannot change {field}")

    def terms(self):
        # Preserve the original approval payload when the optional pins are absent.
        data = asdict(self)
        for field in ("max_running_kop_h", "max_stopped_kop_h", "expected_traffic_kop_gb",
                      "max_traffic_kop_gb"):
            if data[field] is None:
                del data[field]
        return data

    @property
    def disk_gb(self):
        return max(10, up(self.disk_bytes, 10**9))

    @property
    def duration(self):
        return self.prepare_s + self.work_s + self.export_s + self.stop_s


def hardware(row):
    gpu = row["gpu"]
    country = row["country"]
    if (number(gpu["count"], 1) != 1 or number(gpu["vram_gb"]) < 12
            or not isinstance(country, str) or len(country) != 2 or not country.isalpha()):
        raise Blocked("Unsupported GPU or country")
    return identifier(gpu["slug"]), gpu["count"], gpu["vram_gb"], country


def estimate(p, offer, instance=None):
    offer = deepcopy(offer)
    chosen = hardware(offer)
    if number(offer["ram_gb"]) < 16 or (instance is not None and hardware(instance) != chosen):
        raise Blocked("Changed hardware or insufficient RAM")
    price = offer["price"]
    if (offer["id"] != p.offer_id or offer["available"] is not True
            or price["currency"] != "RUB" or number(offer["disk"]["max_gb"]) < p.disk_gb
            or number(offer["max_duration_days"]) * 86400 < p.duration + p.retain_s):
        raise Blocked("Offer unavailable, wrong currency, disk or duration")
    base = number(price.get("on_demand_kop_h"), 1)
    # Local approval limits only. Offer.storage prices extra space, not stopped storage.
    disk = up(number(price.get("storage_kop_gb_month")) * p.disk_gb, 28 * 24)
    traffic = number(price.get("traffic_kop_gb"))
    running = base + disk
    source = "offer_policy_limits"
    assumptions = ("RUB; offer includes base disk; whole disk/28 days is a local allowance, "
                   "not a provider quote or upper bound; stopped price unknown")
    if p.expected_traffic_kop_gb is not None and traffic != p.expected_traffic_kop_gb:
        raise Blocked("Offer traffic rate changed")
    if p.max_traffic_kop_gb is not None and traffic > p.max_traffic_kop_gb:
        raise Blocked("Offer exceeds approved traffic limit")
    if p.max_running_kop_h is not None:
        if base > p.max_running_kop_h:
            raise Blocked("Offer base exceeds approved running limit")
        running, disk = p.max_running_kop_h, p.max_stopped_kop_h
        source = "operator_limits"
        assumptions = "RUB; hourly operator limits, not provider prices or guaranteed caps"
    if instance is not None:
        rates = instance["price"]
        running = number(rates["running_kop_h"], 1)
        disk = number(rates["stopped_kop_h"])
        traffic = number(rates["traffic_kop_gb"])
        if p.max_running_kop_h is not None and (running > p.max_running_kop_h or disk > p.max_stopped_kop_h):
            raise Blocked("Instance exceeds approved hourly limits")
        if p.expected_traffic_kop_gb is not None and traffic != p.expected_traffic_kop_gb:
            raise Blocked("Instance traffic rate changed")
        source = "instance_before_start"
        assumptions = "RUB; observed instance rates; start may reprice"
    if p.max_traffic_kop_gb is not None:
        if traffic > p.max_traffic_kop_gb:
            raise Blocked("Instance exceeds approved traffic limit")
        assumptions += f"; observed traffic {traffic} kop/GB; reserved at operator limit"
        traffic = p.max_traffic_kop_gb
    minutes = up(p.duration, 60)
    transfer = (up(p.upload_bytes, 10**9) + up(p.download_bytes, 10**9)) * traffic
    storage = up(up(p.retain_s, 60) * disk, 60)
    total = up(minutes * running, 60) + transfer + storage
    return dict(plan=p.terms(), gpu=offer["gpu"], ram_gb=offer["ram_gb"],
                country=offer["country"], rates=price, disk_gb=p.disk_gb,
                minutes=minutes, running_kop_h=running, stopped_kop_h=disk,
                traffic_kop_gb=traffic, transfer_kop=transfer, storage_kop=storage,
                total_kop=total, within_budget=total <= p.budget_kop,
                rate_source=source,
                exact_launch_rates=False,
                assumptions=assumptions + "; decimal GB each way; no hard timer")


def rate_delta(quote, price):
    """Signed actual minus approved, never a source of approval."""
    if not isinstance(price, dict):
        return None
    fields = ("running_kop_h", "stopped_kop_h", "traffic_kop_gb")
    if any(type(price.get(k)) is not int or price[k] < 0 for k in fields):
        return None
    return {k: price[k] - quote[k] for k in fields}


def digest(terms):
    return hashlib.sha256(json.dumps(terms, sort_keys=True, allow_nan=False).encode()).hexdigest()


JOURNAL = Path.home() / ".wdv3" / "rental.sqlite"
WATCH_INTERVAL = 8
CREATE_VISIBILITY_S = 60
STARTUP_STALE_RETRIES = 2
STOP_MARGIN = 10  # In addition to plan.stop_s, independent of polling cadence.
STOP_WINDOW = 24  # Ownership, RPC and confirmation share one upper bound.
EMERGENCY_WINDOW = 16
WATCH_TTL = 25
RECOVERY_WINDOW = 90
RECOVERY_DELAYS = (1, 4, 8) + (10,) * 8
WATCH_READ_LIMITS = (4, 6, 8)
INACTIVE = ("empty", "destroyed", "stopped", "failed")


def _watch_interval(state):
    session = state.get("session")
    installation = state.get("installation") or {}
    if (state["status"] == "running" and session and state.get("claimed") == session
            and not state.get("pending") and not state.get("reason") and not state.get("monitor_failure")
            and isinstance(installation, dict) and installation.get("session") == session
            and type(installation.get("bytes")) is int and installation["bytes"] >= 1_000_000_000):
        # Six reads per healthy cycle: at most 72/min of the shared 120/min.
        return 5
    return WATCH_INTERVAL


def execution_lock(rental):
    """One local execution lane per journal, independent of receipt and work paths."""
    path = rental.path.resolve()
    return locked(path.with_name(path.name + ".execution.lock"))


class StaleObservation(Blocked):
    """Another controller committed a newer observation or operator intent."""


class _CreateNotVisible(Blocked):
    """Verified account and complete history, but no matching create yet."""


class RecoveryLimit(Blocked):
    """Local Stop boundary reached while the provider was unavailable."""


@dataclass(frozen=True)
class _WatchAnchor:
    nonce: str
    binding: tuple
    monotonic: float
    wall: float
    cost: int


class Rental:
    _recovery_stop_reasons = frozenset({"deadline", "budget"})

    def __init__(self, gpu, path=JOURNAL, clock=time.time, *, monotonic=time.monotonic):
        self.gpu, self.path, self.clock = gpu, path, clock
        self.monotonic = monotonic
        self._last_watch = None
        path.parent.mkdir(parents=True, exist_ok=True)

    def _live(self, beat, account):
        return (self._monitor_alive(beat, account)
                and 0 <= self.clock() - beat["at"] <= WATCH_TTL)

    def _monitor_alive(self, beat, account):
        """Process evidence only. A withdrawn heartbeat never authorizes work."""
        if (not isinstance(beat, dict) or beat.get("account") != account or not beat.get("nonce")
                or type(beat.get("at")) not in (int, float)
                or type(beat.get("pid")) is not int or beat["pid"] <= 0
                or beat["pid"] == os.getpid()):
            return False
        # A nonce-specific lock is released by the OS even on abrupt process death.
        try:
            with locked(self.path.with_suffix("." + identifier(beat["nonce"]) + ".lock")):
                return False
        except TimeoutError:
            return True

    @contextmanager
    def locked(self):
        with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS journal(at REAL, state TEXT)")
            row = db.execute("SELECT state FROM journal ORDER BY rowid DESC LIMIT 1").fetchone()
            state = json.loads(row[0]) if row else {"status": "empty"}
            yield state
            text = json.dumps(state, sort_keys=True)
            if not row or text != row[0]:
                db.execute("INSERT INTO journal VALUES (?,?)", (self.clock(), text))

    def own(self, s):
        with observation(inherit=True):
            return self._owned_node(s)

    def _owned_node(self, s):
        if self.gpu.account() != s["account"]:
            raise Blocked("Provider account changed")
        if not s.get("id"):
            history = self.gpu.instances()
            matches = [i for i in history if i["name"] == s["name"]]
            if (not matches and s.get("pending") == "create" and s.get("id") is None
                    and isinstance(history, list)
                    and all(isinstance(i["name"], str) and i["name"] for i in history)):
                raise _CreateNotVisible("Unknown creation; possible billing, check console")
            if len(matches) != 1:
                raise Blocked("Unknown creation; possible billing, check console")
            node = identifier(matches[0]["id"])
        else:
            node = s["id"]
        i = self.gpu.instance(node)
        if i["id"] != node or i["name"] != s["name"]:
            raise Blocked("Identity mismatch; check console immediately")
        s["id"] = node
        return i

    @staticmethod
    def compatible(s, i):
        q = s["quote"]
        p = q["plan"]
        try:
            return (hardware(i) == hardware(q) and i["type"] == p["type"]
                    and i["disk_gb"] == q["disk_gb"] and i["template"]["slug"] == p["template"]
                    and not i.get("replaces") and not i.get("replaced_by") and i["currency"] == "RUB")
        except (KeyError, TypeError, Blocked):
            return False

    @contextmanager
    def _observed(self, expected=None, *, stop_only=False):
        # Never hold the journal writer lock across a provider call.
        with self.locked() as s:
            if expected is not None and self._binding(s) != expected:
                raise StaleObservation("Rental changed before observation")
            snapshot = s.copy()
        node = None if s["status"] in ("empty", "destroyed", "failed") else self.own(s)
        with self.locked() as current:
            if stop_only and node:
                # Stop consumes only the verified identity and lifecycle. A concurrent
                # cost increase cannot invalidate those, but never import that GET's
                # billing, configuration or status into the journal.
                node = {"status": node["status"], "desired_state": node.get("desired_state")}
                old, new = snapshot.get("cost_kop"), current.get("cost_kop")
                if type(old) is int and type(new) is int and 0 <= old < new <= 10**15:
                    snapshot["cost_kop"] = new
            self._validate_observation(snapshot, current)
            if node:
                current["id"] = s["id"]
            yield current, node

    @staticmethod
    def _validate_observation(snapshot, current):
        before = {k: v for k, v in snapshot.items() if k != "watch"}
        if before != {k: v for k, v in current.items() if k != "watch"}:
            raise StaleObservation("Stale provider response; reconcile again")

    def reconcile(self, *, expected=None, stop_remaining=None, watch_check=None):
        with self._observed(expected) as (s, i):
            if watch_check is not None:
                watch_check(s)
            if stop_remaining is not None and stop_remaining() <= 0:
                # The final journal acquisition can outlive a timely GET.
                raise TimeoutError("Late Stop confirmation")
            if i is None:
                return s.copy()
            status = i["status"]
            desired = i.get("desired_state")
            cost = i.get("cost_so_far_kop")
            # Cumulative across restarts of the same instance. Only create clears it.
            previous = s.get("cost_kop")
            floor = max(s.get("initial_cost", 0), previous if type(previous) is int else 0)
            compatible = self.compatible(s, i)
            if compatible and type(cost) is int and floor <= cost <= 10**15:
                s["cost_kop"] = cost
                s.pop("billing_unverified", None)
            else:
                s["billing_unverified"] = True
            s.update(observed=status, desired=desired, compatible=compatible, currency=i.get("currency"),
                     price=i.get("price"))
            s["rate_delta"] = rate_delta(s["quote"], s["price"]) if i.get("currency") == "RUB" else None
            pending = s.get("pending")
            if (status == "destroyed"
                    or (status == desired == "running" and pending in (None, "create", "start"))
                    or (status == desired == "stopped" and pending in (None, "stop", "create"))):
                s.update(status=status, pending=None)
            else:
                s["status"] = "unknown"
                if pending in ("create", "start"):
                    s["watch_startup"] = s["session"]
            if s["status"] == "stopped":
                rate = i["price"].get("stopped_kop_h") if isinstance(i.get("price"), dict) else None
                rate = rate if compatible and type(rate) is int and rate >= 0 else None
                s.update(disk_kop_h=rate, disk_kop_day=None if rate is None else 24*rate,
                         notice="Disk billed until confirmed destruction; separate approval required")
            elif status == "destroyed":
                s.update(disk_kop_h=0, disk_kop_day=0, notice="Destroyed")
            else:
                s.update(notice="Possible ongoing GPU and disk charges")
            return s.copy()

    def _refund_evidence(self, state):
        # gpu.nz OpenAPI Instance.failure: host failed, charges returned.
        # desired_state alone is never evidence of deletion or of a refund.
        with observation():
            node = self._owned_node(state)
            failure = node.get("failure")
            if (not self.compatible(state, node) or node.get("status") != "failed"
                    or node.get("desired_state") != "destroyed"
                    or not isinstance(failure, dict) or failure.get("code") != "host_offline"
                    or failure.get("retry_elsewhere") is not True
                    or node.get("started_at", False) is not None
                    or node.get("replaces") is not None or node.get("replaced_by") is not None
                    or number(node.get("cost_so_far_kop")) != 0):
                raise Blocked("Unconfirmed failed create")
            active = self.gpu._active()
            balance = self.gpu.balance()
            if (type(active) is not list or active or not isinstance(balance, dict)
                    or balance.get("currency") != "RUB" or number(balance.get("burn_kop_h")) != 0
                    or self.gpu.account() != state["account"]):
                raise Blocked("Unconfirmed account or billing")
        return dict(id=state["id"], generation=state["generation"], session=state["session"],
                    account=state["account"], code="host_offline", retry_elsewhere=True,
                    started_at=None, active=0, burn_kop_h=0, cost_so_far_kop=0,
                    peak_kop=number(state.get("cost_kop", 0)))

    def reconcile_refund(self, instance_id, generation):
        """Operator only. Never let a pre-upgrade watch reopen this generation."""
        identifier(instance_id)
        number(generation, 1)
        uri = self.path.resolve().as_uri() + "?mode=rw"
        try:
            with locked(self.path.with_suffix(".watch")), execution_lock(self), \
                    barrier(self.path), barrier(self.path, worker=True), \
                    closing(sqlite3.connect(uri, uri=True, timeout=1)) as db, db:
                latest = "SELECT rowid, state FROM journal ORDER BY rowid DESC LIMIT 1"
                row = db.execute(latest).fetchone()
                if not row:
                    raise Blocked("Missing rental history")
                s = json.loads(row[1])
                if (s.get("id") != instance_id or number(s.get("generation"), 1) != generation
                        or s.get("status") != "unknown" or s.get("pending") not in ("create", "stop")
                        or not s.get("approval", "").startswith("create ")
                        or s.get("name") != "wdv3-" + identifier(s.get("key"))
                        or number(s.get("initial_cost")) != 0 or "refund" in s):
                    raise Blocked("Expected an unresolved create for this ID and generation")
                identifier(s.get("session"))
                identifier(s.get("account"))
                # Check the whole generation back to the committed create intent.
                for (text,) in db.execute("SELECT state FROM journal WHERE rowid <= ? ORDER BY rowid DESC",
                                          (row[0],)):
                    old = json.loads(text)
                    # A pending Stop masks even a provider-reported running
                    # instance as local unknown. Check each observation itself.
                    phase = (old.get("observed"), old.get("desired"), old.get("pending"))
                    if phase not in ((None, None, "create"),
                                     ("creating", "running", "create"),
                                     ("creating", "running", "stop"),
                                     ("creating", "stopped", "stop"),
                                     ("failed", "destroyed", "stop")):
                        raise Blocked("Conflicting provider history during create")
                    if (any(old.get(k) != s[k] for k in ("account", "session", "generation",
                                                          "approval", "key", "name", "quote"))
                            or old.get("id", instance_id) != instance_id
                            or old.get("status") != "unknown"
                            or any(k in old for k in ("claimed", "claimed_watch", "installation"))
                            or number(old.get("cost_kop", 0)) > number(s.get("cost_kop", 0))):
                        raise Blocked("Conflicting session history or work")
                    if (phase == (None, None, "create") and "id" not in old
                            and old.get("reason") is None and old.get("stop_tries") == 0):
                        break
                else:
                    raise Blocked("Missing create intent")
                evidence = self._refund_evidence(s)
                # No SQLite writer lock across provider reads. Include heartbeat
                # and intervening writes even if the latest values match again.
                db.execute("BEGIN IMMEDIATE")
                if db.execute(latest).fetchone() != row:
                    raise StaleObservation("Journal changed during refund verification")
                s.pop("watch", None)
                s.pop("billing_unverified", None)
                s.update(status="failed", observed="failed", desired="destroyed", pending=None,
                         refund=evidence, disk_kop_h=0, disk_kop_day=0,
                         notice="Failed create; prior cost refunded, net charge 0 RUB")
                db.execute("INSERT INTO journal VALUES (?,?)", (self.clock(), json.dumps(s, sort_keys=True)))
                return s
        except (sqlite3.Error, OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
            raise Blocked("Refund verification unavailable or busy") from exc

    def terms(self, action, plan=None, disposition=None):
        current = self._terms(action, plan, disposition)
        return dict(current, issued=self.clock(), nonce=uuid.uuid4().hex)

    def _terms(self, action, plan, disposition):
        s = self.reconcile()
        account = self.gpu.check()
        if s.get("account", account) != account:
            raise Blocked("Different provider account")
        common = dict(account=account, generation=s.get("generation", 0), action=action, id=s.get("id"))
        if action == "create":
            if s["status"] not in ("empty", "destroyed", "failed") or not plan:
                raise Blocked("Existing or uncertain rental")
            if s["status"] == "failed":
                evidence = self._refund_evidence(s)
                if (s.get("pending") is not None or s.get("billing_unverified")
                        or any(k in s for k in ("claimed", "claimed_watch", "installation"))
                        or digest(s.get("refund")) != digest(evidence)):
                    raise Blocked("Refund not verified")
                common["refund"] = evidence
                common["refund_state"] = digest({k: v for k, v in s.items() if k != "watch"})
            q = estimate(plan, self.gpu.offer(plan.offer_id))
        elif action in ("start", "destroy") and s["status"] == "stopped":
            i = self.own(s)
            if i["status"] != "stopped" or i.get("desired_state") != "stopped" or not self.compatible(s, i):
                raise Blocked("State changed")
            if action == "destroy":
                if disposition not in ("copy-verified", "accept-loss"):
                    raise Blocked("Verify copy or explicitly accept loss")
                return dict(**common, name=s["name"], disposition=disposition,
                            running_kop_h=number(i["price"]["running_kop_h"]),
                            stopped_kop_h=number(i["price"]["stopped_kop_h"]))
            if s.get("billing_unverified") or number(i.get("cost_so_far_kop")) < s["cost_kop"]:
                raise Blocked("Unverified cumulative cost")
            previous = Plan(**s["quote"]["plan"])
            if plan is None:
                plan = previous
            plan.check_restart(previous)
            q = estimate(plan, self.gpu.offer(plan.offer_id), i)
        else:
            raise Blocked("Action requires confirmed stopped state")
        balance = self.gpu.balance()
        if (not q["within_budget"] or balance["currency"] != "RUB"
                or ("refund" in common and number(balance.get("burn_kop_h")) != 0)
                or number(balance["available_kop"]) < max(q["total_kop"], 2*q["running_kop_h"])):
            raise Blocked("Budget or available RUB balance insufficient")
        return dict(**common, quote=q, supervised=True)

    def apply(self, terms, confirmation):
        action = terms["action"]
        if confirmation != action + " " + digest(terms):
            raise Blocked("Explicit action and current digest required")
        plan = Plan(**terms["quote"]["plan"]) if action != "destroy" else None
        fresh = self._terms(action, plan, terms.get("disposition"))
        if dict(fresh, issued=terms["issued"], nonce=terms["nonce"]) != terms:
            raise Blocked("Changed terms; request new approval")
        with barrier(self.path), barrier(self.path, worker=True), self.locked() as s:
            expected = ("empty", "destroyed", "failed") if action == "create" else ("stopped",)
            if (s["status"] not in expected or s.get("id") != terms["id"]
                    or (s["status"] == "failed") != ("refund" in terms)
                    or ("refund" in terms and terms["refund_state"] !=
                        digest({k: v for k, v in s.items() if k != "watch"}))
                    or s.get("generation", 0) != terms["generation"]
                    or not 0 <= self.clock() - terms["issued"] <= 60):
                raise Blocked("Rental changed")
            now = self.clock()
            if plan and not self._live(s.get("watch"), terms["account"]):
                raise Blocked("Start independent watch first")
            if action == "create":
                key = uuid.uuid4().hex
                watch = s["watch"]
                s.clear()
                s.update(name="wdv3-" + key, key=key, watch=watch)
            if plan:
                s.pop("monitor_failure", None)
                s.pop("watch_recovery", None)
                s.update(quote=terms["quote"], since=now, since_mono=self.monotonic(), deadline=now+plan.duration,
                         reason=None, session=uuid.uuid4().hex,
                         initial_cost=number(s.get("cost_kop", 0)))
                # The pre-launch heartbeat authorized only this write. Even an
                # immediate running GET cannot attest permissions for the new session.
                s["watch_startup"] = s["session"]
            s.update(status="unknown", pending=action, approval=confirmation, account=terms["account"],
                     generation=terms["generation"]+1, stop_tries=0, retry_after=0,
                     disposition=terms.get("disposition"))
        # Commit before the call. Never retry even if the response is lost.
        try:
            if action == "create":
                result = self.gpu.create(plan, s["name"], key)
                with self.locked() as current:
                    node = identifier(result["id"])
                    if (current.get("key") != key or self._binding(current)[:3] != self._binding(s)[:3]
                            or current.get("id") not in (None, node)):
                        raise StaleObservation("Create identity changed")
                    current["id"] = node
                    s["id"] = node
            else:
                self.gpu.action(action, s["id"])
        except PriceChanged:
            with self.locked() as current:
                if current.get("approval") == confirmation and current.get("pending") == "start":
                    current.update(pending=None, notice="Price changed; reconcile and approve again")
            raise
        except Exception:
            raise Blocked("Unknown outcome; possible billing, reconcile before any action") from None
        try:
            state = self.reconcile(expected=self._binding(s))
        except StaleObservation:
            # A concurrent watch may already have committed a newer snapshot.
            with self.locked() as current:
                if (self._binding(current) != self._binding(s) or not plan
                        or current.get("observed") not in ("creating", "starting", "running")
                        or current.get("compatible") is not True or current.get("reason")
                        or current.get("monitor_failure") or self._stop_reason(current, self.clock())):
                    raise
                state = current.copy()
        if plan and plan.max_traffic_kop_gb is not None and state.get("session") == s["session"]:
            reason = self._stop_reason(state, self.clock())
            if reason:
                return self.finish(reason, s["session"])
        return state

    def _read_budget(self):
        used = False

        def allowed():
            nonlocal used
            if used:
                return False
            used = True
            with self.locked() as s:
                if s.get("reason") or s.get("pending"):
                    return False
                if s["status"] in INACTIVE:
                    return True
                now = self.clock()
                return (s["since"] <= now and
                        now + s["quote"]["plan"]["stop_s"] + STOP_MARGIN + 1 < s["deadline"])
        return allowed

    def tick(self):
        with self.locked() as s:
            binding = self._binding(s)
        try:
            with retry_reads(self._read_budget()):
                state = self.reconcile(expected=binding)
        except StaleObservation:
            state, reason = self._stop_after_conflict(binding)
            if not reason:
                raise
            return self.finish(reason, state["session"])
        except Exception as exc:
            self._monitor_failure("reconcile", exc, expected=binding)
            raise
        reason = self._stop_reason(state, self.clock())
        return self.finish(reason, state["session"]) if reason else state

    def _stop_after_conflict(self, binding):
        """Only the current journal can mandate Stop after a discarded GET."""
        with self.locked() as current:
            if self._binding(current) != binding:
                raise StaleObservation("Rental changed during observation")
            return current.copy(), self._stop_reason(current, self.clock())

    @staticmethod
    def _stop_reason(state, now, *, unobserved=0, last_cost=0):
        if state["status"] in INACTIVE:
            return None
        q = state["quote"]
        p = Plan(**q["plan"])
        if state.get("reason"):
            return state["reason"]
        if now + p.stop_s + STOP_MARGIN >= state["deadline"] or now < state["since"]:
            return "deadline"
        # A committed create precedes the first provider snapshot. It cannot
        # be claimed; keep enforcing time limits while reconciliation is pending.
        if (state["status"] == "unknown" and state.get("pending") == "create"
                and "observed" not in state and "compatible" not in state
                and not state.get("billing_unverified")):
            return None
        if state.get("compatible") is not True:
            return "configuration"
        if state.get("billing_unverified"):
            return "billing_unknown"
        try:
            price = state["price"]
            rate = number(price["running_kop_h"], 1)
            traffic = number(price["traffic_kop_gb"])
            stopped = number(price["stopped_kop_h"])
            cost = max(last_cost, number(state["cost_kop"]))
        except (KeyError, TypeError, Blocked):
            return "billing_unknown"
        elapsed = max(0, int(now - state["since"]) + 1)
        forecast_rate = q["running_kop_h"] if unobserved else rate
        projected = max(up(up(elapsed + p.stop_s + STOP_MARGIN, 60)*forecast_rate, 60),
                        cost - state["initial_cost"]
                        + up(up(p.stop_s + unobserved, 60)*forecast_rate, 60))
        projected += q["transfer_kop"] + q["storage_kop"]
        reason = state.get("reason")
        if projected >= p.budget_kop:
            reason = "budget"
        elif (rate > q["running_kop_h"] or traffic > q["traffic_kop_gb"]
              or (p.max_traffic_kop_gb is None and traffic != q["traffic_kop_gb"])
              or stopped > q["stopped_kop_h"]):
            reason = "tariff"
        elif state["observed"] in ("failed", "outbid"):
            reason = "failure"
        return reason

    def finish(self, reason, session=None, claim=None):
        expected = None
        if reason == "cancel" or claim is not None:
            # The barrier owner might die before writing its own Stop intent.
            # A successful guard can commit only for the claim it acquired.
            with self.locked() as state:
                if session is not None and session != state.get("session"):
                    raise Blocked("Stale session")
                if claim is not None:
                    self._check_stop_claim(state, claim)
                if state["status"] in INACTIVE and state.get("pending") != "start":
                    return state.copy()
                expected = self._binding(state)
                if state.get("reason") != "cancel":
                    state["reason"] = reason
        with barrier(self.path), retry_reads(None), recovery_reads(None):
            return self._finish(reason, session, expected, claim)

    def _check_stop_claim(self, state, claim):
        if (self._binding(state) != self._binding(claim)
                or state.get("claimed") != claim["session"]
                or state.get("claimed_watch") != claim["claimed_watch"]):
            raise StaleObservation("Guard claim changed before Stop")

    def _finish(self, reason, session, expected, claim):
        started = self.monotonic()
        with self.locked() as s:
            if expected is not None and self._binding(s) != expected:
                raise StaleObservation("Rental changed after Stop intent")
            if claim is not None:
                self._check_stop_claim(s, claim)
            if session is not None and session != s.get("session"):
                raise Blocked("Stale session")
            if s["status"] in INACTIVE and s.get("pending") != "start":
                return s.copy()
            session = s["session"]
            binding = self._binding(s)
            if s.get("reason") == "cancel":
                reason = "cancel"
            s["reason"] = reason
        now = self.clock()
        emergency = not s["since"] <= now < s["deadline"]
        end = started + (EMERGENCY_WINDOW if emergency else
                         min(STOP_WINDOW, s["quote"]["plan"]["stop_s"]))
        if not emergency:
            end = min(end, self.monotonic() + (s["deadline"] - now))

        def left():
            remaining = end - self.monotonic()
            return remaining if emergency else min(remaining, s["deadline"] - self.clock())

        # Exclude an orphan worker throughout the fresh identity/status check
        # and intent commit. Only the worker takes this second lock during RPC.
        with barrier(self.path, worker=True):
            try:
                state, send = self._stop_intent(binding, session, reason, left())
            except TimeoutError:
                if emergency or self.clock() < s["deadline"]:
                    raise
                # Only the read phase may be repeated. No RPC has been issued.
                emergency, end = True, self.monotonic() + EMERGENCY_WINDOW
                state, send = self._stop_intent(binding, session, reason, left())
        if not send:
            return state
        expected = self._binding(state)
        try:
            origin = time.monotonic()
            seconds = left()
            if not emergency and seconds <= 0 and self.clock() >= s["deadline"]:
                emergency, end = True, self.monotonic() + EMERGENCY_WINDOW
                seconds = left()
            if seconds <= 0:
                raise TimeoutError
            self.gpu.stop(self.path, expected, state["stop_tries"], origin + seconds)
            if left() <= 0:
                raise TimeoutError
        except Exception:
            raise Blocked("Stop unknown; possible billing, check console immediately") from None
        with observation(min(8, left()), stopping=True):
            return self.reconcile(expected=expected, stop_remaining=left)

    def _stop_intent(self, binding, session, reason, seconds):
        with observation(min(8, seconds), stopping=True), \
                self._observed(binding, stop_only=True) as (s, node):
            if (not node or s.get("session") != session or s.get("reason") != reason
                    or s.get("pending") == "destroy"):
                return s.copy(), False
            desired = node.get("desired_state")
            if (node["status"] in ("stopping", "destroyed", "destroying")
                    or desired in ("stopped", "destroyed")
                    or (node["status"] == "stopped" and desired != "running")):
                return s.copy(), False
            if s.get("pending") == "stop" and (
                    desired != "running" or node["status"] != "running" or self.clock() < s["retry_after"]):
                return s.copy(), False
            tries = s.get("stop_tries", 0)
            s.update(status="unknown", pending="stop", stop_tries=tries+1,
                     retry_after=self.clock()+min(30, 2**min(tries+1, 5)))
        return s, True

    def _watch_owner(self, state, beat):
        return [*self._binding(state), beat["pid"], beat["nonce"]]

    def _same_monitor(self, state, beat):
        return (not state.get("watch_startup") and self._live(beat, state.get("account"))
                and (state.get("claimed") != state.get("session")
                     or state.get("claimed_watch") == self._watch_owner(state, beat)))

    def _supervision_key(self, state, beat):
        fixed = {k: v for k, v in state.items() if k not in ("watch", "watch_recovery", "cost_kop")}
        return fixed, self._watch_owner(state, beat)

    def _recovery_anchor(self, state, recovery):
        beat = recovery.get("previous_watch") or {}
        if (recovery.get("binding") != list(self._binding(state))
                or not all(type(recovery.get(k)) in (float, int) and math.isfinite(recovery[k])
                           for k in ("at", "last_ok", "last_mono"))
                or not self._monitor_alive(beat, state.get("account"))
                or (state.get("claimed") == state.get("session")
                    and state.get("claimed_watch") != self._watch_owner(state, beat))
                or beat["at"] != recovery["last_ok"]
                or recovery.get("code") not in ("timeout", "tls_eof", "connection_reset")
                or recovery.get("phase") not in ("permissions", "reconcile")
                or not 1 <= number(recovery.get("failures")) <= len(RECOVERY_DELAYS)
                or not beat["at"] <= recovery["at"] <= self.clock()
                or state.get("monitor_failure")
                or number(state["cost_kop"]) < number(recovery.get("last_cost"))):
            raise Blocked("Unverified monitor recovery")
        return _WatchAnchor(beat["nonce"], self._binding(state), recovery["last_mono"],
                            beat["at"], recovery["last_cost"])

    @contextmanager
    def _supervised(self, *, expected=None):
        """Yield under the journal lock only after a live, fully verified heartbeat."""
        waiting = None
        while True:
            with self.locked() as s:
                if expected is not None and self._binding(s) != expected:
                    raise StaleObservation("Rental changed before claim")
                recovery = s.get("watch_recovery") or {}
                beat = s.get("watch")
                if waiting is not None or not beat:
                    anchor = self._recovery_anchor(s, recovery)
                    key = self._supervision_key(s, recovery["previous_watch"])
                    if waiting is None:
                        waiting = anchor, key, recovery["at"]
                        cost = s["cost_kop"]
                    if waiting != (anchor, key, recovery["at"]) or s["cost_kop"] < cost:
                        raise Blocked("Rental changed during monitor recovery")
                    cost = s["cost_kop"]
                    left = RECOVERY_WINDOW - max(self.clock() - anchor.wall,
                                                 self.monotonic() - anchor.monotonic)
                    if left <= 0:
                        raise RecoveryLimit("window")
                    delay = min(.1, left)
                    self._remaining(anchor, s, 0 if beat else delay)
                    if beat:
                        if (recovery["outcome"] != "recovered" or recovery.get("ended") != beat["at"]
                                or beat["at"] < recovery["at"] or self._supervision_key(s, beat) != key):
                            raise Blocked("Monitor recovery not confirmed")
                    elif recovery["outcome"] != "retry" or "ended" in recovery:
                        raise Blocked("Monitor recovery failed")
                if beat:
                    if (not self._same_monitor(s, beat) or s.get("monitor_failure")
                            or s.get("pending") in ("create", "start")
                            or (recovery and recovery.get("outcome") != "recovered")):
                        raise Blocked("No independent monitor")
                    yield s
                    return
            # No transaction, provider request or caller action during the wait.
            time.sleep(delay)

    def _recovered_since(self, before, current):
        recovery = current.get("watch_recovery") or {}
        if recovery == before.get("watch_recovery") or recovery.get("outcome") != "recovered":
            return False
        anchor = self._recovery_anchor(current, recovery)
        self._remaining(anchor, current)
        return (anchor.wall >= before["watch"]["at"]
                and recovery["at"] <= recovery.get("ended", 0) == current["watch"]["at"]
                and self.clock() - anchor.wall < RECOVERY_WINDOW
                and self._supervision_key(current, recovery["previous_watch"])
                == self._supervision_key(before, before["watch"]))

    def _claim(self, binding, *, series_locks=None):
        with self._supervised(expected=binding) as initial:
            if initial.get("claimed") == initial.get("session"):
                raise StaleObservation("Session changed before claim")
            owner = self._watch_owner(initial, initial["watch"])
        try:
            # Do not let tick's failure handler stop a competing claimant.
            with retry_reads(self._read_budget()):
                self.reconcile(expected=binding)
        except StaleObservation:
            # A completed recovery already performed a fresh reconcile and permissions check.
            with self._supervised(expected=binding) as current:
                if not self._recovered_since(initial, current):
                    raise
        with self._supervised(expected=binding) as s:
            if (self._watch_owner(s, s["watch"]) != owner or s["status"] != "running" or s.get("pending")
                    or self._stop_reason(s, self.clock()) or s.get("claimed") == s["session"]
                    or s["deadline"] != initial["deadline"] or s["quote"] != initial["quote"]):
                raise Blocked("Session unavailable or already claimed")
            if series_locks is not None:
                # Nonblocking, before destination() can observe the claim. The
                # series owns this lock through guard exit and billing checks.
                series_locks.enter_context(execution_lock(self))
            s["claimed"] = s["session"]
            s["claimed_watch"] = owner
            return s

    @contextmanager
    def guard(self, *, expected=None, series_locks=None):
        """Claim only the caller's snapshot, or the current binding if omitted."""
        initial = None
        binding = expected
        try:
            with self.locked() as initial:
                if expected is not None and self._binding(initial) != expected:
                    raise StaleObservation("Rental changed before guard")
                binding = self._binding(initial)
            # A legacy delivery guard must admit its separate pilot controller.
            s = self._claim(binding) if series_locks is None else self._claim(binding, series_locks=series_locks)
        except (Exception, KeyboardInterrupt) as exc:
            # Fail closed on loss of supervision before claim, but never stop a new
            # session, another claimant, or replay a Stop already issued by tick.
            def unclaimed(state):
                return (self._binding(state) == binding and state["status"] == "running"
                        and not state.get("pending") and not state.get("reason")
                        and not (state.get("watch_startup") and not isinstance(exc, KeyboardInterrupt)
                                 and self._monitor_alive(state.get("watch"), state.get("account")))
                        and state.get("claimed") != state["session"])

            if not binding or not all(binding) or (initial is not None and not unclaimed(initial)):
                raise
            with self.locked() as current:
                if not unclaimed(current):
                    raise
                current["reason"] = "cancel" if isinstance(exc, KeyboardInterrupt) else "failure"
            self.finish(current["reason"], current["session"])
            raise
        reason = "failure"
        try:
            yield s["id"]
            reason = "complete"
        except KeyboardInterrupt:
            reason = "cancel"
            raise
        finally:
            self.finish(reason, s["session"], s)

    def installation_limits(self, binding, upload_bytes, timeout_s, *, reserve=None):
        """Check the current quote, including inbound dependencies and stop reserve."""
        with self._supervised() as s:
            now = self.clock()
            if (s["status"] != "running" or s.get("claimed") != s["session"]
                    or s["id"] != binding["instance_id"]
                    or any(s[k] != binding[k] for k in ("generation", "session", "deadline"))
                    or s.get("pending") or self._stop_reason(s, now)):
                raise Blocked("Inactive installation binding")
            quote = s["quote"]
            plan = Plan(**quote["plan"])
            previous = s.get("installation", {})
            used = previous["bytes"] if previous.get("session") == s["session"] else 0
            total = number(used) + number(upload_bytes, 1)
            if (quote["within_budget"] is not True or quote["total_kop"] > plan.budget_kop
                    or total > plan.upload_bytes):
                raise Blocked("New rental quote required for installation traffic or budget")
            deadline = min(s["since"] + plan.prepare_s,
                           s["deadline"] - plan.export_s - plan.stop_s - STOP_MARGIN)
            if now + number(timeout_s, 1) >= deadline:
                raise Blocked("Insufficient supervised preparation time")
            limits = dict(quote_sha256=digest(quote), upload_bytes=upload_bytes, reserved_before=used,
                          max_upload_bytes=plan.upload_bytes, prepare_deadline=deadline,
                          disk_bytes=plan.disk_bytes, traffic_kop_gb=quote["traffic_kop_gb"],
                          total_kop=quote["total_kop"], budget_kop=plan.budget_kop)
            if reserve is not None:
                if reserve != limits:
                    raise Blocked("Installation limits changed")
                # Commit before the SSH write. An unknown outcome still uses the reservation.
                s["installation"] = dict(session=s["session"], bytes=total)
            return limits

    def approved_gpu(self, binding):
        with self._supervised() as s:
            self._destination_binding(s)
            if (s["id"] != binding["instance_id"] or any(
                    s[k] != binding[k] for k in ("session", "generation", "deadline"))):
                raise Blocked("Inactive GPU binding")
            return s["quote"]["gpu"]["slug"]

    def _destination_binding(self, state):
        if (state["status"] != "running" or state.get("pending") or not state.get("session")
                or state.get("claimed") != state["session"] or self._stop_reason(state, self.clock())):
            raise Blocked("No active supervised rental")
        return self._supervision_key(state, state["watch"])

    def destination(self, host, port, user):
        # One node read for both billing and SSH. Never retry tick/finish or the caller.
        with self._supervised() as state:
            binding = self._destination_binding(state)
        for attempt in range(2):
            if attempt and self.gpu.check() != state["account"]:
                raise Blocked("Provider account changed")
            node = self.own(state.copy())
            ssh = node["ssh"]
            if (not self.compatible(state, node) or node["status"] != "running"
                    or node["desired_state"] != "running" or node["price"] != state["price"]
                    or rate_delta(state["quote"], node["price"]) is None
                    or (host, port, user) != (
                        ssh["host"], ssh["port"], ssh.get("user", ssh.get("username")))):
                raise Blocked("SSH destination mismatch")
            cost = number(node.get("cost_so_far_kop"))
            if cost < state["cost_kop"] or self._stop_reason(state, self.clock(), last_cost=cost):
                raise Blocked("Unsafe SSH billing observation")
            with self._supervised() as current:
                try:
                    self._validate_observation(state, current)
                except StaleObservation:
                    if (attempt or self._destination_binding(current) != binding
                            or current["cost_kop"] < state["cost_kop"]):
                        raise
                    if current.get("watch_recovery") != state.get("watch_recovery"):
                        if not self._recovered_since(state, current):
                            raise
                    elif current["cost_kop"] == state["cost_kop"]:
                        raise
                    state = current
                    continue
                current["cost_kop"] = cost
                if self._destination_binding(current) != binding:
                    raise Blocked("Rental changed during SSH verification")
                return dict(instance_id=current["id"], generation=current["generation"],
                            session=current["session"], deadline=current["deadline"])

    def _monitor_failure(self, phase="watch_exit", exc=None, *, expected=None):
        with self.locked() as s:
            if expected is not None and self._binding(s) != expected:
                raise StaleObservation("Rental changed during failed observation") from None
            self._last_watch = None
            s.pop("watch", None)
            session = s.get("session")
            if session and s["status"] not in INACTIVE:
                recovery = s.get("watch_recovery")
                if recovery and recovery["outcome"] == "retry":
                    recovery.update(outcome="failed", ended=self.clock())
                code = failure_code(exc) if exc is not None else "watch_exit"
                if isinstance(exc, _CreateNotVisible):
                    code = "create_not_visible"
                s.setdefault("monitor_failure", dict(phase=phase, at=self.clock(), code=code))
                if not s.get("reason"):
                    s["reason"] = "monitor_failure"
            reason = s.get("reason") or "monitor_failure"
        if session:
            self.finish(reason, session)

    @staticmethod
    def _binding(s):
        return tuple(s.get(k) for k in ("account", "session", "generation", "id"))

    def _remaining(self, anchor, s, ahead=0, *, read_limit=0):
        if self._binding(s) != anchor.binding:
            raise StaleObservation("Changed rental during recovery")
        if s["status"] != "running" or s.get("pending") or s.get("reason") or s.get("monitor_failure"):
            raise RecoveryLimit(s.get("reason") or "inactive")
        age = self.monotonic() - anchor.monotonic
        now = self.clock()
        if age < 0 or now < anchor.wall:
            raise RecoveryLimit("clock")
        left = RECOVERY_WINDOW - max(age, now - anchor.wall)
        timeout = max(0, min(left, read_limit))
        horizon = ahead + timeout
        reason = self._stop_reason(s, max(now, anchor.wall + age) + horizon,
                                   unobserved=int(max(age, now-anchor.wall) + horizon) + 1 + STOP_MARGIN,
                                   last_cost=anchor.cost)
        if reason:
            raise RecoveryLimit(reason)
        if left <= ahead:
            raise RecoveryLimit("window")
        return timeout

    def _startup_budget(self, initial, current, seconds, *, waiting=False, stale=False):
        """Only the committed launch can gain an ID. Neither clock nor quote can be rebased."""
        fixed = ("account", "session", "generation", "key", "name", "approval", "quote",
                 "since", "since_mono", "deadline", "initial_cost", "watch")
        if (any(initial.get(k) != current.get(k) for k in fixed)
                or (initial.get("id") and current.get("id") != initial["id"])):
            raise StaleObservation("Launch changed during startup")
        if (current.get("claimed") == current["session"] or current.get("monitor_failure")
                or current.get("watch_startup") != current["session"]
                or current.get("pending") not in (None, initial.get("pending"))):
            raise RecoveryLimit(current.get("reason") or "inactive")
        wall = self.clock() - initial["since"]
        mono = self.monotonic() - initial["since_mono"]
        if not (math.isfinite(wall) and math.isfinite(mono) and min(wall, mono) >= 0):
            raise RecoveryLimit("clock")
        age = max(wall, mono)
        left = CREATE_VISIBILITY_S - age
        unseen = current.get("pending") == "create" and "observed" not in current
        # A journal collision on an already visible node has its own retry
        # count. It must neither consume nor renew the visibility grace.
        bounded = unseen or (waiting and not stale)
        if bounded:
            seconds = min(seconds, max(0, left))
        q = current["quote"]
        p = Plan(**q["plan"])
        while True:
            horizon = age + seconds
            reason = self._stop_reason(current, initial["since"] + horizon,
                                       unobserved=math.ceil(horizon) + STOP_MARGIN)
            if reason != "prepare_deadline" or waiting or unseen or seconds <= .25:
                break
            seconds /= 2
        minutes = up(math.ceil(horizon) + p.stop_s + STOP_MARGIN, 60)
        if reason:
            raise RecoveryLimit(reason)
        if (not q["within_budget"] or up(minutes * q["running_kop_h"], 60)
                + q["transfer_kop"] + q["storage_kop"] >= p.budget_kop):
            raise RecoveryLimit("budget")
        if bounded and left <= 0:
            if unseen:
                raise _CreateNotVisible("Create visibility expired")
            raise RecoveryLimit("window")
        return seconds

    def _watch_startup(self, initial, nonce):
        """Retry only reads, without borrowing a running session's recovery or heartbeat."""
        phase = "reconcile"
        previous = None
        conflicts = 0
        binding = self._binding(initial)
        self._last_watch = None

        def verify(current, limit=0):
            utc, mono = self.clock() - wall, self.monotonic() - start
            if min(utc, mono) < 0:
                raise RecoveryLimit("clock")
            elapsed = max(utc, mono)
            if elapsed >= duration:
                raise TimeoutError("Late startup observation")
            return self._startup_budget(initial, current, min(limit, duration - elapsed))

        def read_timeout():
            with self.locked() as current:
                if self._binding(current) != binding:
                    raise StaleObservation("Launch changed before read")
                return verify(current, read_limit)

        try:
            beat = initial.get("watch") or {}
            if beat.get("nonce") != nonce or beat.get("account") != binding[0]:
                raise Blocked("Startup monitor changed")
            for attempt in range(len(RECOVERY_DELAYS) + 1):
                stale = isinstance(previous, StaleObservation)
                if attempt:
                    with self.locked() as current:
                        delay = self._startup_budget(initial, current, RECOVERY_DELAYS[attempt-1],
                                                     waiting=True, stale=stale)
                    time.sleep(delay)
                with self.locked() as current:
                    self._startup_budget(initial, current, 0, waiting=bool(attempt), stale=stale)
                    binding = self._binding(current)
                    if binding[-1]:
                        initial["id"] = binding[-1]
                phase = "reconcile"
                read_limit = WATCH_READ_LIMITS[min(attempt, len(WATCH_READ_LIMITS)-1)]
                duration = (3 if binding[-1] else 4) * read_limit
                wall, start = self.clock(), self.monotonic()
                try:
                    with observation(duration), recovery_reads(read_timeout, account=binding[0]), retry_reads(None):
                        state = self.reconcile(expected=binding, watch_check=verify)
                        binding = self._binding(state)
                        initial["id"] = state["id"]
                        if state["status"] in INACTIVE:
                            return state
                        verify(state)
                        phase = "permissions"
                        account = self.gpu.check()
                        if account != binding[0]:
                            raise Blocked("Watch account mismatch")
                    with self.locked() as current:
                        self._validate_observation(state, current)
                        verify(current)
                        if current["status"] == "running" and not current.get("pending"):
                            current.pop("watch_startup", None)
                            now = self.clock()
                            current["watch"] = dict(at=now, account=account, pid=os.getpid(), nonce=nonce)
                            self._last_watch = _WatchAnchor(nonce, binding, self.monotonic(), now, current["cost_kop"])
                        return current.copy()
                except Exception as exc:
                    if (not isinstance(exc, (_CreateNotVisible, StaleObservation))
                            and failure_code(exc) not in ("timeout", "connection_reset", "tls_eof")):
                        raise
                    previous = exc
                    if isinstance(exc, StaleObservation):
                        conflicts += 1
                        if conflicts > STARTUP_STALE_RETRIES or attempt == len(RECOVERY_DELAYS):
                            raise RecoveryLimit("stale") from None
                    if attempt == len(RECOVERY_DELAYS):
                        raise
        except StaleObservation:
            raise
        except Exception as exc:
            with self.locked() as current:
                latest = self._binding(current)
                if latest[:3] != binding[:3] or (binding[-1] and binding != latest):
                    raise StaleObservation("Launch changed during failed startup") from None
                if current["status"] in INACTIVE:
                    return current.copy()
                reason = current.get("reason") or self._stop_reason(current, self.clock())
                if isinstance(exc, RecoveryLimit) and str(exc) in self._recovery_stop_reasons:
                    reason = reason or str(exc)
                stop = reason and (latest[-1] or reason == "prepare_deadline")
                if stop:
                    current.pop("watch", None)
            if stop:
                return self.finish(reason, current["session"])
            if isinstance(exc, RecoveryLimit) and str(exc) == "window" and previous:
                exc = previous
            self._monitor_failure(phase, exc, expected=latest)
            raise

    def _watch_cycle(self, nonce):
        anchor = self._last_watch
        resume = 0
        with self.locked() as s:
            binding = self._binding(s)
            recovery = s.get("watch_recovery") or {}
            startup = (s["status"] not in INACTIVE and not s.get("reason") and not s.get("monitor_failure")
                       and not recovery and (s.get("pending") in ("create", "start") or s.get("watch_startup")))
            if startup:
                s["watch_startup"] = s["session"]
            if (not anchor or s["status"] in INACTIVE
                    or anchor.nonce != nonce or anchor.binding != binding):
                anchor = None
            if recovery.get("outcome") == "retry" and s["status"] not in INACTIVE:
                # A concurrent write may discard a retry response after watch was
                # withdrawn. Only this process can continue the original window.
                if (not anchor or s.get("watch") or recovery.get("binding") != list(binding)
                        or recovery.get("last_ok") != anchor.wall or recovery.get("last_mono") != anchor.monotonic
                        or (recovery.get("previous_watch") or {}).get("nonce") != nonce
                        or recovery.get("failures") not in range(1, len(RECOVERY_DELAYS)+1)):
                    resume = -1
                else:
                    resume = recovery["failures"]
            elif anchor and (s.get("watch") or {}).get("nonce") != nonce:
                raise StaleObservation("Monitor replaced")

        if startup:
            return self._watch_startup(s, nonce)
        if resume < 0:
            self._monitor_failure("reconcile", Blocked(), expected=binding)
            raise Blocked("Unowned pending recovery")

        def verify(current, limit=0):
            now, mono = self.clock(), self.monotonic()
            if now < wall or mono < start:
                raise RecoveryLimit("clock")
            left = duration - max(now - wall, mono - start)
            if anchor:
                self._remaining(anchor, current)
                if attempt:
                    if current.get("watch") or current.get("watch_recovery") != recovery:
                        raise RecoveryLimit("monitor")
                else:
                    # Withdraw before expiry, even if the previous poll was delayed.
                    left = min(left, WATCH_TTL - 1 - max(now - anchor.wall, mono - anchor.monotonic))
            if left <= 0:
                raise TimeoutError("Watch pass expired")
            timeout = min(limit, left)
            if anchor:
                return self._remaining(anchor, current, read_limit=timeout)
            if current["status"] not in INACTIVE:
                # Cold start has no recovery privilege. Protect Stop even on the
                # first read, before a provider snapshot is available.
                while True:
                    elapsed = mono - current.get("since_mono", start)
                    horizon = max(now, wall + (mono - start), current["since"] + elapsed) + timeout
                    reason = self._stop_reason(current, horizon,
                                               unobserved=math.ceil(horizon - wall) + STOP_MARGIN)
                    if not reason:
                        break
                    if (reason not in ("deadline", "prepare_deadline") or timeout <= .25
                            or (current.get("pending") == "create" and not current.get("id"))):
                        raise RecoveryLimit(reason)
                    timeout /= 2
                if current.get("pending") == "create":
                    q = current["quote"]
                    p = Plan(**q["plan"])
                    minutes = up(math.ceil(horizon - current["since"]) + p.stop_s + STOP_MARGIN, 60)
                    if (not q["within_budget"] or up(minutes * q["running_kop_h"], 60)
                            + q["transfer_kop"] + q["storage_kop"] >= p.budget_kop):
                        raise RecoveryLimit("budget")
            return timeout

        def read_timeout():
            with self.locked() as current:
                if self._binding(current) != binding:
                    raise StaleObservation("Rental changed before read")
                return verify(current, read_limit)

        budget = self._read_budget() if not anchor else None
        phase = "reconcile"
        failure = (recovery["phase"], TimeoutError()) if resume else None
        for attempt in range(resume, len(RECOVERY_DELAYS) + 1):
            try:
                if attempt:
                    delay = RECOVERY_DELAYS[attempt-1]
                    with self.locked() as current:
                        self._remaining(anchor, current, delay)
                        if current.get("watch") or current.get("watch_recovery") != recovery:
                            raise RecoveryLimit("monitor")
                    time.sleep(delay)
                phase = "reconcile"
                read_limit = WATCH_READ_LIMITS[min(attempt, len(WATCH_READ_LIMITS)-1)]
                # Account and node are serial; four permissions run in parallel.
                duration = 3 * read_limit
                wall, start = self.clock(), self.monotonic()
                end = start + duration
                if not anchor and s.get("reason") and s["status"] not in INACTIVE:
                    # The provider may already have stopped, even if connectivity
                    # failed before we could commit a Stop intent.
                    with observation(8, stopping=True), retry_reads(None), recovery_reads(None):
                        state = self.reconcile(expected=binding,
                                               stop_remaining=lambda: 8 - max(self.clock() - wall,
                                                                              self.monotonic() - start))
                    if state["status"] in INACTIVE:
                        return state
                    reason = state["reason"]
                    break
                with observation(duration), recovery_reads(read_timeout), retry_reads(budget):
                    state = self.reconcile(expected=binding, watch_check=verify)
                binding = self._binding(state)
                reason = self._stop_reason(state, self.clock())
                if reason:
                    break
                phase = "permissions"
                with observation(end - self.monotonic()), \
                        recovery_reads(read_timeout, account=state.get("account")), retry_reads(budget):
                    account = self.gpu.check()
                with self.locked() as s:
                    if self._binding(state) != self._binding(s):
                        raise StaleObservation("Changed rental during checks")
                    verify(s)
                    self._validate_observation(state, s)
                    if s.get("account", account) != account:
                        raise Blocked("Watch account mismatch")
                    now = self.clock()
                    reason = self._stop_reason(s, now)
                    if reason:
                        break
                    if attempt:
                        s["watch_recovery"].update(outcome="recovered", ended=now)
                    s["watch"] = dict(at=now, account=account, pid=os.getpid(), nonce=nonce)
                    self._last_watch = (_WatchAnchor(nonce, self._binding(s), self.monotonic(), now, s["cost_kop"])
                                        if s["status"] == "running" and not s.get("pending") else None)
                return state
            except StaleObservation as exc:
                # A stale GET cannot refresh supervision. Enforce the journal's
                # own limits even before the first successful watch cycle.
                state, reason = self._stop_after_conflict(binding)
                if reason:
                    break
                if anchor and max(self.monotonic() - anchor.monotonic,
                                  self.clock() - anchor.wall) >= RECOVERY_WINDOW:
                    self._monitor_failure(phase, exc, expected=binding)
                raise
            except RecoveryLimit as limit:
                with self.locked() as s:
                    if self._binding(s) != binding:
                        raise StaleObservation("Changed rental during recovery") from None
                    if failure and s.get("watch_recovery"):
                        s["watch_recovery"].update(outcome=str(limit), ended=self.clock())
                    if s["status"] in INACTIVE:
                        self._last_watch = None
                        return s.copy()
                    reason = s.get("reason") or self._stop_reason(s, self.clock())
                    if not reason and str(limit) in self._recovery_stop_reasons:
                        reason = str(limit)
                    if s.get("pending") == "create" and not s.get("id") and not s.get("monitor_failure"):
                        # Stop still needs to discover the unobserved instance.
                        s["monitor_failure"] = dict(phase=phase, at=self.clock(), code=failure_code(limit))
                        s.pop("watch", None)
                        reason = reason or "monitor_failure"
                    state = s.copy()
                if reason:
                    break
                self._monitor_failure(*(failure or (phase, limit)), expected=binding)
                raise
            except Exception as exc:
                code = failure_code(exc)
                if anchor and code in ("tls_eof", "connection_reset", "timeout"):
                    failure = phase, exc
                    with self.locked() as s:
                        if self._binding(s) != anchor.binding:
                            raise StaleObservation("Changed rental during outage") from None
                        previous = s.pop("watch", None)
                        if not attempt:
                            s["watch_recovery"] = dict(at=self.clock(), last_ok=anchor.wall,
                                                       previous_watch=previous, binding=list(anchor.binding),
                                                       last_mono=anchor.monotonic, last_cost=anchor.cost)
                        s["watch_recovery"].update(phase=phase, code=code, failures=attempt+1,
                                                   outcome="retry" if attempt < len(RECOVERY_DELAYS) else "exhausted")
                        recovery = s["watch_recovery"]
                    if attempt < len(RECOVERY_DELAYS):
                        continue
                self._monitor_failure(phase, exc, expected=binding)
                raise
        # Stop and its ownership checks never run under a read-retry policy.
        self._last_watch = None
        if attempt:
            with self.locked() as s:
                if self._binding(s) == anchor.binding:
                    s["watch_recovery"].update(outcome=reason, ended=self.clock())
        return self.finish(reason, state["session"])

    def watch(self):
        nonce = uuid.uuid4().hex
        lock = self.path.with_suffix("." + nonce + ".lock")
        try:
            with locked(self.path.with_suffix(".watch")), locked(lock):
                try:
                    self._watch_loop(nonce)
                finally:
                    self._monitor_failure()
        finally:
            lock.unlink(missing_ok=True)

    def _watch_pause(self, delay):
        """Do not spend the Stop reserve between cycles, including stale reads."""
        anchor = self._last_watch
        with self.locked() as current:
            if anchor and self._binding(current) != anchor.binding:
                self._last_watch = None
                return 0
            if current["status"] in INACTIVE:
                return delay
            if current.get("reason"):
                # An intent that raced this pass takes priority over polling.
                # Keep the error backoff after a failed Stop.
                return 0 if anchor else delay
            if current.get("watch_startup"):
                try:
                    return self._startup_budget(current, current, delay)
                except RecoveryLimit as limit:
                    if str(limit) not in self._recovery_stop_reasons:
                        return 0
                    reason = str(limit)
            elif not anchor:
                reason = self._stop_reason(current, self.clock() + delay,
                                           unobserved=delay + STOP_MARGIN)
            else:
                retry = (current.get("watch_recovery") or {}).get("outcome") == "retry"
                if not retry:
                    age = max(self.clock() - anchor.wall, self.monotonic() - anchor.monotonic)
                    delay = min(delay, max(0, WATCH_TTL - 1 - age))
                try:
                    self._remaining(anchor, current, delay)
                    return delay
                except RecoveryLimit as limit:
                    if str(limit) not in self._recovery_stop_reasons:
                        return 0
                    reason = str(limit)
        if not reason:
            return delay
        self._last_watch = None
        self.finish(reason, current["session"])
        return WATCH_INTERVAL

    def _watch_loop(self, nonce):
        previous = None
        delay = WATCH_INTERVAL
        while True:
            try:
                try:
                    s = self._watch_cycle(nonce)
                except StaleObservation:
                    delay = WATCH_INTERVAL
                else:
                    delay = _watch_interval(s)
                    # Even alternating fast failure/success must leave headroom
                    # for the controller and Stop: 12 reads per 1 + 8 seconds.
                    if (s.get("watch_recovery") or {}).get("outcome") == "retry":
                        delay = WATCH_INTERVAL
                    summary = (s["status"], s.get("notice"), s.get("disk_kop_h"))
                    if summary != previous:
                        print(*summary, flush=True)
                        previous = summary
                delay = self._watch_pause(delay)
            except Exception as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                delay = min(30, max(20, delay * 2))
                print("Unknown provider state; possible billing, check console", file=sys.stderr)
            if delay:
                time.sleep(delay)


def main(argv=None, gpu=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["quote", "create", "start", "destroy", "status",
                                             "watch", "cancel", "complete", "failure", "reconcile-refund"])
    parser.add_argument("--instance-id")
    parser.add_argument("--generation", type=int)
    parser.add_argument("plan", type=Path, nargs="?")
    parser.add_argument("--disposition", choices=["copy-verified", "accept-loss"])
    parser.add_argument("--offer", type=Path, help="offline v1 response")
    args = parser.parse_args(argv)
    if args.command == "reconcile-refund":
        if (not args.instance_id or args.generation is None or args.plan or args.offer or args.disposition):
            parser.error("reconcile-refund requires only --instance-id and --generation")
        rental = Rental(gpu or GPU())
        print(json.dumps(rental.reconcile_refund(args.instance_id, args.generation), indent=2))
        return
    if args.instance_id is not None or args.generation is not None:
        parser.error("instance ID and generation only for reconcile-refund")
    gpu = gpu or GPU()
    p = Plan(**json.loads(args.plan.read_text("utf8"))) if args.plan else None
    if args.command == "quote":
        if not p:
            parser.error("plan required")
        offer = json.loads(args.offer.read_text("utf8")) if args.offer else gpu.offer(p.offer_id)
        print(json.dumps(estimate(p, offer), indent=2))
        return
    if args.offer or (p and args.command not in ("create", "start")):
        parser.error("offline offer only for quote; plan only for quote/create/start")
    rental = Rental(gpu)
    if args.command == "watch":
        return rental.watch()
    if args.command in ("complete", "failure", "cancel"):
        print(json.dumps(rental.finish(args.command), indent=2))
        return
    if args.command == "status":
        print(json.dumps(rental.reconcile(), indent=2))
        return
    terms = rental.terms(args.command, p, args.disposition)
    print(json.dumps(terms, indent=2))
    expected = args.command + " " + digest(terms)
    answer = input("Confirm supervised risk/action by typing " + expected + ": ")
    print(json.dumps(rental.apply(terms, answer), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(str(exc) if isinstance(exc, Blocked) else "Invalid input or provider failure")
