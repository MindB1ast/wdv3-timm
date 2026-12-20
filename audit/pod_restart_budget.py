"""Offline only: budget a stopped rental from sanitized operator snapshots."""
from dataclasses import dataclass

from wdv3_server.manifest import check_manifest
from .pod_session import Series, check
from .pod_session_limits import portion_budget
from .remote_rental import Blocked, Plan, Rental, STOP_MARGIN, estimate, identifier, number, up


@dataclass(frozen=True)
class Consent:
    instance_id: str
    baseline_kop: int
    new_limit_kop: int
    running_kop_h: int
    stopped_kop_h: int
    traffic_kop_gb: int
    disk_gb: int


def _guard_projection(plan, quote):
    """Rental._stop_reason at the last live second, with all traffic already billed."""
    def running(seconds):
        return up(up(seconds, 60) * quote["running_kop_h"], 60)

    elapsed = plan.duration - plan.stop_s - STOP_MARGIN
    billed = running(elapsed) + quote["transfer_kop"]
    projected = max(running(plan.duration), billed + running(plan.stop_s))
    return projected + quote["transfer_kop"] + quote["storage_kop"]


def assess(consent: Consent, *, previous, instance, offer, plan: Plan, series: Series,
           manifests, billed_at, now, available_kop, start_to_setup_s):
    """Return numerical diagnostics, never a launch capability or raw provider data."""
    report = {"ok": False}
    stage = "binding"
    try:
        check(type(consent) is Consent and type(plan) is Plan and type(series) is Series,
              "missing consent, plan or series")
        check(identifier(consent.instance_id) == previous["id"] == instance["id"]
              and identifier(previous["name"]) == instance["name"]
              and identifier(previous["account"]) == instance["account"], "rental identity mismatch")
        check(previous["status"] == instance["status"] == instance["desired_state"] == "stopped"
              and previous["pending"] is None, "confirmed Stop required")
        old = Plan(**previous["quote"]["plan"])
        check(number(consent.disk_gb, 1) == number(instance["disk_gb"], 1) == old.disk_gb
              and Rental.compatible(previous, instance), "incompatible stopped rental")

        stage = "tariff"
        for field in ("running_kop_h", "stopped_kop_h", "traffic_kop_gb"):
            rate = number(getattr(consent, field), int(field == "running_kop_h"))
            check(number(instance["price"][field]) == rate, f"changed {field}")
        check(number(offer["price"]["traffic_kop_gb"]) == consent.traffic_kop_gb
              and number(offer["price"]["on_demand_kop_h"], 1) <= consent.running_kop_h,
              "offer exceeds consent or traffic changed")

        stage = "billing"
        check(previous["billing_verified"] is True and previous.get("billing_unverified", False) is False,
              "unverified billing")
        cost = number(instance["cost_so_far_kop"])
        baseline = number(consent.baseline_kop)
        check(cost >= max(baseline, number(previous["cost_kop"])), "cumulative cost regressed")
        age = number(now) - number(billed_at)
        check(age >= 0, "future billing snapshot")
        # Only accrue the stopped interval NOT included in the provider counter.
        storage = up(up(age, 60) * consent.stopped_kop_h, 60)
        spent = cost - baseline + storage
        left = number(consent.new_limit_kop, 1) - spent
        # Last full minutes strictly below the cap, allowing for minute billing.
        horizon = (max(0, left - 1) * 60 // consent.stopped_kop_h * 60
                   if consent.stopped_kop_h else None)
        report.update(unbilled_storage_kop=storage, spent_kop=spent, remaining_kop=left,
                      disk_only_safe_s=horizon if left > 0 else 0)
        check(left > 0, "aggregate budget exhausted")

        stage = "restart"
        plan.check_restart(old)
        stage = "estimate"
        quote = estimate(plan, offer, instance)
        total = quote["total_kop"]
        report.update(estimate_kop=total, transfer_kop=quote["transfer_kop"],
                      retention_kop=quote["storage_kop"], session_cap_kop=plan.budget_kop)
        check(quote["within_budget"], "estimate exceeds session budget")
        check(total < plan.budget_kop, "no guard headroom")
        check(plan.budget_kop <= left, "session cap exceeds remaining aggregate budget")
        check(number(available_kop) >= max(total, 2 * consent.running_kop_h),
              "insufficient available RUB balance")

        stage = "guard"
        projected = _guard_projection(plan, quote)
        report.update(guard_projected_kop=projected, early_stop_risk=projected >= plan.budget_kop)
        check(not report["early_stop_risk"], "early Stop risk with billed traffic")

        stage = "series"
        reserve = number(start_to_setup_s, 1)
        end = now + plan.duration - plan.stop_s - STOP_MARGIN
        series.validate(plan, end)
        ready = now + reserve + series.setup_s
        report.update(start_to_setup_s=reserve, setup_end=ready, window_end=end)
        check(ready < min(now + plan.prepare_s, end - plan.export_s),
              "insufficient setup or Stop margin")
        check(all(ready < p.session.deadline < end for p in series.portions),
              "portion deadline must be strictly between setup and Stop reserve")
        stage = "traffic"
        upload, download = series.install_bytes, series.setup_download
        for part in series.portions:
            entries = manifests[part.ref]
            check_manifest(part.plan, entries)
            send, receive = portion_budget(part, entries)
            upload += send
            download += receive
        report.update(upload_bytes=upload, download_bytes=download)
        check(upload <= plan.upload_bytes and download <= plan.download_bytes,
              "manifest traffic exceeds plan")
    except Blocked as exc:
        report["reason"] = f"{stage}: {exc}"
    except (KeyError, AttributeError, TypeError, ValueError, IndexError):
        report["reason"] = f"{stage}: missing or invalid data"
    else:
        report["ok"] = True
    return report
