"""Pure timing arithmetic for the current offline R3 smoke_plan report.

Seconds from rental start, assuming Window starts at +120 and a clean queue
path. No clock, launch, plan mutation or admission decision. Budget claims
before activation, receipts in export. Queue
includes dispatch, inference, transport, sleeps and fetching the result.

CLI: python -m audit.pod_tenant_timing SMOKE_LOG
"""
from dataclasses import asdict, dataclass, fields
import json
import re
import sys


@dataclass(frozen=True)
class Slot:
    activate_s: int
    inputs_s: int
    queue_s: int
    polls: int  # queued/running replies, including submit if applicable
    export_s: int
    claim_s: int = 0  # lock, checks and claim write before activate starts idle


def _seconds(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name)
    return value


def _forecast(report, *, log=False):
    # Pin the scenario: wall offset, setup and prepare caps are not emitted.
    expected = dict(forecast_only=True, synthetic_environment=True, authorized=False,
                    runtime_verified=False, deadlines_guaranteed=False,
                    transition_verified=False, close_verified=False, slots=2,
                    projected_setup_end_s=2820, first_until_s=2970, first_window_s=150,
                    work_end_s=3120, last_until_s=3300, stop_reserve_start_s=3470,
                    export_cap_s=180, idle_s=15, max_polls_per_slot=12)
    if log:
        expected.update(ok=True, journals_verified=2, full_export_fits_first_window=False,
                        tcp_ack_and_billing_verified=False)
        sizes = {
            "admission_ram_with_reserve", "assumed_free_disk",
            "assumed_free_ram", "disk_floor", "download", "download_limit", "download_margin",
            "estimate_ram", "jpeg", "resident_max", "sealed_request_bound",
            "setup_download_reserved", "setup_upload_bound", "snapshot", "upload",
            "workspace_ram", "workspace_vram",
        }
        byte_keys = {name + "_bytes" for name in sizes}
        byte_keys.add("archive_bytes_per_slot")
        if report.keys() != expected.keys() | byte_keys or any(
                type(report[k]) is not int or report[k] < 0 for k in byte_keys):
            raise ValueError("unexpected log schema")
    if report.get("ok", True) is not True:
        raise ValueError("unsuccessful smoke_plan")
    for key, value in expected.items():
        if type(report.get(key)) is not type(value) or report[key] != value:
            raise ValueError(f"unexpected smoke_plan: {key}")


def analyze(report, *, setup_s, first: Slot, second: Slot, close_s):
    """Evaluate explicit whole-second assumptions; setup includes warmup.

    The alternative is a hypothetical fixed timestamp for this scenario only.
    Charge the entire first export allowance against downstream deadlines,
    never treating a 180 s actual export as successful at its own cutoff.
    """
    _forecast(report)
    ready = 120 + _seconds(setup_s, "setup_s")
    _seconds(close_s, "close_s")
    for slot in (first, second):
        for field in fields(Slot):
            _seconds(getattr(slot, field.name), field.name)

    end = report["stop_reserve_start_s"]
    cap = report["export_cap_s"]
    projected = report["projected_setup_end_s"]
    work = min(ready + report["work_end_s"] - projected, end - cap)
    last = report["last_until_s"]
    first_result = ready + first.claim_s + first.activate_s + first.inputs_s + first.queue_s
    transition_s = second.claim_s + second.activate_s
    transition_bound = first_result + cap + transition_s
    # Smallest integer strictly after the reserved transition, before work_end.
    candidate = transition_bound + 1

    def trace(until, reserve):
        errors = []

        def before(phase, finish, **limits):
            cutoff = min(limits.values())
            if finish >= cutoff:
                cause = "/".join(k for k, v in limits.items() if v == cutoff)
                errors.append(f"{phase}: {finish} >= {cause} {cutoff}")
            return cutoff

        before("setup", ready, setup_limit=projected, prepare=3000,
               export_reserve=end - cap, first_until=until)
        if reserve:
            before("proposed_until", until, work_end=work)
        now = ready
        timeline = []
        for i, (slot, deadline) in enumerate(((first, until), (second, last)), 1):
            now += slot.claim_s
            idle = now + report["idle_s"]
            now += slot.activate_s
            limits = dict(work_end=work, slot_until=deadline)
            before(f"activate{i}", now, **limits, idle=idle,
                   **({"previous_until": until} if i == 2 else {}))
            activation = now
            now += slot.inputs_s
            before(f"inputs{i}", now, **limits, idle=idle)
            if slot.polls > report["max_polls_per_slot"]:
                errors.append(f"queue{i}: {slot.polls} > max_polls {report['max_polls_per_slot']}")
            if slot.queue_s < slot.polls:
                errors.append(f"queue{i}: {slot.queue_s} < poll sleeps {slot.polls}")
            now += slot.queue_s
            before(f"queue{i}", now, **limits)
            result = now
            now += slot.export_s
            cutoff = before(f"export{i}", now, stop_reserve=end, slot_until=deadline,
                            export_cap=result + cap)
            timeline.append(dict(activation_end_s=activation, result_s=result,
                                 export_end_s=now, export_cutoff_s=cutoff))
            if reserve and i == 1:
                now = result + cap
        # Window retains the last export limit; TenantSSHServer.close also caps
        # the terminal exchange at 30 s (assume the entire close is exchange).
        before("close", now + close_s, last_export=cutoff, ssh_close=now + 30)
        return dict(first_until_s=until, slots=timeline, close_end_s=now + close_s,
                    violations=errors)

    original = trace(report["first_until_s"], False)
    # Both subsequent activation and the second queue must still fit.
    original["first_export_strict_upper_s"] = min(
        cap, report["first_until_s"] - first_result - transition_s,
        work - first_result - transition_s - second.inputs_s - second.queue_s)
    original["reserved_activation_end_s"] = transition_bound
    original["previous_until_margin_with_reserve_s"] = report["first_until_s"] - transition_bound
    reserved = trace(candidate, True)
    return dict(forecast_only=True, authorized=False, runtime_verified=False,
                deadlines_guaranteed=False, setup_end_s=ready, work_end_s=work,
                unchecked_limits=dict(ssh_launch_s=300, ssh_warm_s=300, ssh_health_s=10,
                                      manager_lease="renewal and int(min(limit, deadline, now + 55)) rounding"),
                original=original, full_first_export_reserve=reserved,
                proposed_first_until_s=None if reserved["violations"] else candidate)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _read_log(path):
    with open(path, "rb") as stream:
        raw = stream.read(16385)
    lines = raw.replace(b"\r\n", b"\n").removesuffix(b"\n").split(b"\n")
    if (len(raw) > 16384 or b"\r" in lines[0] or len(lines) > 2
            or len(lines) == 2 and not re.fullmatch(rb"minimum sampled MiB [0-9]+", lines[1])):
        raise ValueError("unexpected log format")
    report = json.loads(lines[0].decode("utf-8"), object_pairs_hook=_unique)
    if type(report) is not dict:
        raise ValueError("expected smoke_plan object")
    _forecast(report, log=True)
    return report


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        path, = args
        report = _read_log(path)
    except (OSError, ValueError, RecursionError):
        print(json.dumps(dict(forecast_only=True, authorized=False, reason="invalid_smoke_log")))
        return 1
    first, second = Slot(3, 5, 40, 12, 95), Slot(4, 6, 35, 10, 160)
    setup_s, close_s = 2699, 10
    result = analyze(report, setup_s=setup_s, first=first, second=second, close_s=close_s)
    result["demo_assumptions"] = dict(
        window_start_s=120, setup_including_warm_s=setup_s, close_s=close_s,
        slots=[asdict(first), asdict(second)], idle_s=report["idle_s"],
        max_polls_per_slot=report["max_polls_per_slot"], export_cap_s=report["export_cap_s"],
        queue="includes inference, transport and poll sleeps; no retries",
        reserve="charge full first export cap before claim 2; actual export strictly shorter")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
