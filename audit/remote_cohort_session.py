"""One already authorised rental generation, one search batch. Never start or restart."""
import asyncio
import hashlib
import time

from . import remote_cuda_control as controller
from . import remote_ssh as ssh
from .remote_import_cli import Progress, recover
from .remote_package import canonical, regular, verify_before_delivery
from .remote_rental import Rental, STOP_MARGIN, observation, StaleObservation
from Scripts.artifact_store import ArtifactStore


async def pull_after_loss(progress, options, endpoint, approval, diagnostics):
    """Spend only the unused part of the existing permit, still inside the guard."""
    for attempt in range(ssh.MAX_RECOVERIES):
        remaining = options["expires"] - time.time()
        if remaining <= 0:
            break
        diagnostics["reconnects"] = attempt + 1
        try:
            async with asyncio.timeout(min(remaining, 30)):
                outcome = await recover(progress, **options, confirmation=approval, key=endpoint["key"],
                                        encrypted_key=endpoint.get("encrypted_key", False))
            if outcome.get("complete") and outcome["read_only"]:
                return True
        except (OSError, EOFError, StaleObservation) as exc:
            diagnostics["pull_error"] = type(exc).__name__
        except Exception as exc:
            diagnostics["pull_error"] = type(exc).__name__
            break
    return False


async def execute(rental, initial, *, directory, job, pin, endpoint, approve, work, store_path, diagnostics):
    """approve receives each transfer/install and a separate CUDA + repeat request."""
    budget = initial["quote"]["plan"]
    end = initial["deadline"] - budget["stop_s"] - STOP_MARGIN - budget["export_s"]
    if "batch" not in job or end <= time.time() or not callable(approve):
        raise ValueError("missing batch or stop reserve")
    verify_before_delivery(directory, pin, job)
    from .cohort_registry import load, read
    _, header, _ = load(job, read(directory / "plan.json"))
    if str(store_path.resolve()) != header["store"]:
        raise ValueError("wrong campaign store")
    diagnostics["rental_binding"] = dict(instance_id=initial["id"], session=initial["session"],
                                         generation=initial["generation"], deadline=initial["deadline"])
    diagnostics["cuda_requested"] = False
    async with asyncio.timeout(end - time.time()):
        receipt = await ssh.deliver(directory, pin, rental=rental, job=job, approve=approve,
                                    on_reserved=lambda value: diagnostics.update(registry_sha256=value),
                                    require_reused=True, approve_install=approve, **endpoint)
        path = work/"delivery.json"
        with path.open("xb") as stream:
            stream.write(canonical(receipt))
        expires = int(min(end, time.time() + budget["work_s"]))
        options = dict(rental=rental, directory=directory, job=job, receipt_file=path,
                       approval=receipt["approval_sha256"], previous_journal=None,
                       previous_plan=None, expires=expires)
        async with ssh.pinned_connection(receipt, str(regular(endpoint["key"])),
                                         endpoint.get("encrypted_key", False)) as conn:
            preview = await controller.control(conn, **options)
            with (work/"preview.json").open("xb") as stream:
                stream.write(canonical(preview))
            if not await ssh.approved(approve, dict(phase="cohort-cuda-repeat", **preview)):
                raise PermissionError("batch not approved")
            approval = preview["confirm_sha256"]
            store = ArtifactStore(job["settings"]["dataset_root"], store_path)
            progress = Progress(store, directory, approval)
            try:
                diagnostics["cuda_requested"] = True
                await controller.control(conn, confirmation=approval, on_progress=progress, **options)
            except Exception as exc:
                diagnostics["original_error"] = type(exc).__name__
                if (progress.session is None or isinstance(exc, (ValueError, FileExistsError))
                        or not await pull_after_loss(progress, options, endpoint, approval, diagnostics)):
                    raise
            if not progress.ref or not progress.session.repeat:
                raise ValueError("missing final repeat")
            return dict(approval=approval, remote_snapshot=progress.ref, registry_sha256=receipt["registry_sha256"],
                        stages=len(progress.session.pins), repeat=progress.session.repeat,
                        journal_sha256=progress.session.journal_sha256)


def stopped(rental, initial, *, diagnostics=None):
    """Reconcile only. The guard owns Stop even if a command failed before delivery."""
    expected = Rental._binding(initial)
    end = time.monotonic() + min(initial["quote"]["plan"]["stop_s"], initial["deadline"] - time.time())
    while (left := min(end - time.monotonic(), initial["deadline"] - time.time())) > 0:
        with rental.locked() as current:
            if Rental._binding(current) != expected:
                raise ValueError("rental changed")
        try:
            with observation(min(8, left), stopping=True):
                last = rental.reconcile(expected=expected)
        except (OSError, StaleObservation) as exc:
            if diagnostics is not None:
                diagnostics["observation_error"] = type(exc).__name__
            last = {}
        if diagnostics is not None and Rental._binding(last) == expected:
            for key in ("observed", "desired"):
                value = last.get(key)
                diagnostics[key] = value if value in ("stopped", "running", "destroyed") else "unknown"
        rate, day, cost = (last.get(k) for k in ("disk_kop_h", "disk_kop_day", "cost_kop"))
        if (time.monotonic() < end and time.time() < initial["deadline"]
                and Rental._binding(last) == expected
                and last.get("status") == last.get("observed") == last.get("desired") == "stopped"
                and last.get("pending") is None and last.get("compatible") is True
                and last.get("currency") == "RUB" and not last.get("billing_unverified")
                and type(rate) is int and rate >= 0 and type(day) is int and day == rate * 24
                and type(cost) is int and type(last.get("initial_cost")) is int
                and last["initial_cost"] == initial["initial_cost"]
                and 0 <= initial["initial_cost"] <= initial.get("cost_kop", initial["initial_cost"]) <= cost):
            return dict(stopped=True, billing_verified=True, disk_kop_h=rate, disk_kop_day=day,
                        cost_kop=cost, initial_cost=initial["initial_cost"])
        time.sleep(max(0, min(1, end-time.monotonic())))
    raise TimeoutError("stop or billing unverified")


def run_batch(rental, initial, **options):
    """initial must be the operator's approved state, not a fresh lookup by node ID."""
    binding = Rental._binding(initial)
    report = dict(success=False, ready=False, stopped=False, billing_verified=False, reconnects=0)
    if "pin" in options:
        report["plan_sha256"] = options["pin"]
    error = None
    output = None
    claimed = False
    try:
        if not all(binding):
            raise ValueError("missing rental binding")
        with rental.guard(expected=binding):
            claimed = True
            if "work" in options:
                options["work"].mkdir(mode=0o700, exist_ok=False)
                output = options["work"] / "summary.json"
            with rental.locked() as current:
                if (Rental._binding(current) != binding or current["deadline"] != initial["deadline"]
                        or current["quote"] != initial["quote"]):
                    raise ValueError("rental changed before batch")
            try:
                report.update(asyncio.run(execute(rental, initial, diagnostics=report, **options)))
            except BaseException as exc:
                report.setdefault("original_error", type(exc).__name__)
                error = exc
                raise
    except BaseException as exc:
        if error is not None and error is not exc:
            report["guard_error"] = type(exc).__name__
        report.setdefault("original_error", type(exc).__name__)
        error = error or exc
    finally:
        try:
            if all(binding):
                # Guard can issue Stop before entry on loss of supervision.
                # Skip reconciliation only for a proven competing claim.
                other_owner = False
                if not claimed:
                    with rental.locked() as current:
                        other_owner = (Rental._binding(current) == binding
                                       and current.get("claimed") == initial["session"])
                if not other_owner:
                    report.update(stopped(rental, initial, diagnostics=report))
        except BaseException as exc:
            report["stop_error"] = type(exc).__name__
            error = error or exc
        report["success"] = error is None and report["billing_verified"] and report["stopped"]
        raw = canonical(report)
        if output is None and "work" in options and not options["work"].exists():
            options["work"].mkdir(mode=0o700, exist_ok=False)
            output = options["work"] / "summary.json"
        if output is not None:
            with output.open("xb") as stream:
                stream.write(raw)
    if error is not None:
        raise error
    return dict(report, summary_sha256=hashlib.sha256(raw).hexdigest())
