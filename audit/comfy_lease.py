"""Comfy-only lease. No implicit default to the inference journal."""
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from manager.locking import locked

from .comfy_pair import fingerprint, resources
from .remote_rental import Blocked, Plan, Rental, digest, estimate, number


ROOT = Path.home() / ".wdv3" / "comfy-review"
MAX_RETURN = 64_000_000
CONTROL = 4_000_000
LINUX_LOCK = Path(__file__).with_name("comfy_linux") / "wheels.json"
LINUX_DIGEST = "1523c1be2b4a9e8b2f54863b0e37cee213118904157c5f9cd507f5c29ccea1cd"


def inventory(wheels):
    """Offline Linux wheel lock; each dependency has its own source and license."""
    names = set()
    if not wheels:
        raise Blocked("Linux wheel lock required")
    for row in wheels:
        url = urlsplit(row["url"])
        name = row["name"]
        if (set(row) != {"name", "url", "size", "license", "sha256"}
                or not re.fullmatch(r"[\w.+-]+\.whl", name) or name in names
                or url.scheme != "https" or url.netloc not in {"files.pythonhosted.org", "download.pytorch.org"}
                or unquote(url.path.split("/")[-1]) != name
                or url.query or url.fragment or not re.fullmatch("[a-f0-9]{64}", row["sha256"])
                or not row["license"].strip()
                or row["license"].strip().lower() in {"unknown", "none", "n/a", "noassertion", "other"}):
            raise Blocked("Unverified wheel or license")
        number(row["size"], 1)
        names.add(name)
    return resources() + wheels


def limits(config):
    wheels = config["wheels"]
    if wheels != "linux-cp312-cu128":
        raise Blocked("Only the reviewed Linux lock is allowed")
    wheels = json.loads(LINUX_LOCK.read_text("utf8"))
    if fingerprint(wheels) != LINUX_DIGEST:
        raise Blocked("Linux wheel lock changed")
    files = inventory(wheels)
    cached = config["cached"]
    if not isinstance(cached, list) or not set(cached) <= {r["sha256"] for r in files}:
        raise Blocked("Unknown cache pin")
    cold = sum(r["size"] for r in files)
    inbound = sum(r["size"] for r in files if r["sha256"] not in cached)
    p = Plan(**config["rental"])
    if (p.stop_s < 120 or p.export_s < 30 or p.prepare_s < 60 or p.work_s < 30
            or p.expected_traffic_kop_gb is None or p.max_running_kop_h is None
            or p.upload_bytes < inbound + CONTROL or p.download_bytes < MAX_RETURN
            or p.disk_bytes < cold + 3*sum(r["size"] for r in wheels) + 4*10**9):
        raise Blocked("Insufficient limits or missing tariff")
    return dict(files=files, cached=cached, cold_bytes=cold, inbound_bytes=inbound,
                generations=2, rental=p.terms())


def quote(config, offer):
    policy = limits(config)
    q = estimate(Plan(**policy["rental"]), offer)
    if not q["within_budget"] or q["total_kop"] >= q["plan"]["budget_kop"]:
        raise Blocked("Insufficient budget margin")
    return dict(policy=policy, estimate=q)


class ComfyLease(Rental):
    _recovery_stop_reasons = Rental._recovery_stop_reasons | {"prepare_deadline"}

    @staticmethod
    def _stop_reason(state, now, **kwargs):
        # A committed create can still lack the first provider observation.
        if (not state.get("reason") and state["status"] not in ("empty", "stopped", "destroyed")
                and state.get("pending") not in ("stop", "destroy")
                and state.get("comfy_ready") != state["session"]
                and now >= state["since"] + state["quote"]["plan"]["prepare_s"]):
            return "prepare_deadline"
        return Rental._stop_reason(state, now, **kwargs)

    def prepared(self, session):
        with self.locked() as current:
            if (current.get("session") != session or current.get("claimed") != session
                    or current["status"] != "running" or self._stop_reason(current, self.clock())):
                raise Blocked("Preparation expired or session changed")
            current["comfy_ready"] = session

    def __init__(self, gpu, root=ROOT, clock=None):
        super().__init__(gpu, root / "comfy.sqlite", **({"clock": clock} if clock else {}))
        self.root = root

    def terms_for(self, action, policy, disposition=None):
        p = Plan(**policy["rental"]) if policy else None
        terms = self.terms(action, p, disposition)
        if p and terms["quote"]["total_kop"] >= p.budget_kop:
            raise Blocked("Budget needs margin")
        return dict(mode="comfy-review-v1", policy=policy, terms=terms)

    def commit(self, request, answer):
        terms = request["terms"]
        action = terms["action"]
        if answer != f"comfy-{action} {fingerprint(request)}":
            raise Blocked("Separate Comfy action confirmation required")
        if action != "destroy":
            # Bind the reviewed inputs to the unique approval stored by Rental.apply,
            # including on a lost response. Never use a mutable 'latest plan' file.
            with (self.root / digest(terms)).open("x", encoding="utf8") as out:
                out.write(fingerprint(request["policy"]))
        return self.apply(terms, action+" "+digest(terms))

    def binding(self, policy):
        with self.locked() as state:
            approval = state["approval"].split()[1]
            if (self.root / approval).read_text("utf8") != fingerprint(policy):
                raise Blocked("Policy changed")
            return state.copy()

    def _watch_cycle(self, nonce):
        state = super()._watch_cycle(nonce)
        if (state["status"] == "running" and state.get("claimed") == state["session"]):
            try:
                with locked(self.root / "executor.lock"):
                    return self.finish("executor_lost", state["session"])
            except TimeoutError:
                pass
        return state
