"""Private operator bridge from pod_session_preview.confirm to the cohort report.

Supply the original operator Series, rental initial state, pre-launch approval
and pod_session.digest(run_series_result) recorded independently at completion.
Never derive these pins from the registry. Manager Approval, MAC key and
SourcePins likewise come from private storage, not the spool.
For combined reports verify the trace/measurement logs independently and supply
their journal commitment along with the corresponding combined SourcePins.

For approve_before_replay, call bind_after_stop with independently verified
ReplayPins. Persist binding.sha256 as SourcePins.journal_sha256, then reload
both records and pass replay_binding to prepare_after_stop. For approve, use
prepare_after_stop directly. Both local and remote exports are offline here.

After prepare_after_stop returns, pin_final separately through Manager. Reload
SourcePins and Prepared from private storage for issue_report; no spool, live
authorization or original is needed at issuance.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import re

from manager import pod_report_preview
from manager.locking import locked
from manager.optimizer_contract import canonical, digest
from wdv3_server.contract import is_hex, require
from wdv3_server.report_preview import BeforeReplay, Region

from . import cohort_visual_package, pod_session as pod
from .cohort_visual_package import issue_report


__all__ = ["report_region", "bind_after_stop", "prepare_after_stop", "issue_report"]


def report_region(frame_id, source, bbox):
    """Use on verified oriented geometry when selecting regions for approve().

    The visual projection identifies regions only by frame, detector and box.
    Commit to that exact identity before export, never infer it from overlap.
    """
    require(type(frame_id) is str and frame_id and source in ("person", "face")
            and type(bbox) in (tuple, list) and len(bbox) == 4
            and all(type(n) is int for n in bbox))
    box = tuple(bbox)
    return Region(digest(dict(schema="pod-visual-region-v1", frame=frame_id,
                              source=source, bbox=box)), box)


def _check_geometry(approved, evidence):
    frames = dict(zip(approved.frame_ids, approved.selection.frames))
    for frame_id, tags in evidence.items():
        regions = frames[frame_id].regions
        for decisions in tags.values():
            for item in decisions:
                source, box = item["source"], item["bbox"]
                if source == "full":
                    require(box is None)
                else:
                    require(report_region(frame_id, source, box) in regions)


def _check_stop(summary, initial, quote):
    require(summary["success"] is True and summary["stopped"] is True
            and summary["billing_verified"] is True
            and summary["observed"] == summary["desired"] == "stopped"
            and not {"guard_error", "original_error", "stop_error", "billing_error", "cuda_unknown",
                     "activation_failed", "paused_inputs"}.intersection(summary)
            and summary.get("status", "stopped") == "stopped"
            and summary.get("pending") is None and summary.get("compatible", True) is True
            and summary.get("currency", "RUB") == "RUB"
            and summary.get("billing_unverified", False) is False)
    start, cost = summary["initial_cost"], summary["cost_kop"]
    rate, day = summary["disk_kop_h"], summary["disk_kop_day"]
    require(all(type(n) is int for n in (start, cost, rate, day, initial["initial_cost"]))
            and start == initial["initial_cost"]
            and 0 <= start <= initial.get("cost_kop", start) <= cost <= start + quote.budget_kop
            and 0 <= rate <= initial["quote"]["stopped_kop_h"] and day == rate * 24)
    finished, export = summary["work_finished"], summary["export_deadline"]
    checked, deadline = summary["stop_checked"], summary["stop_deadline"]
    end = initial["deadline"] - quote.stop_s - pod.STOP_MARGIN
    require(all(type(t) in (int, float) and math.isfinite(t)
                for t in (finished, export, checked, deadline))
            and initial["since"] <= finished < export <= end
            and finished <= checked < deadline == min(finished + quote.stop_s,
                                                       initial["deadline"] - pod.STOP_MARGIN))


def _verified_receipt(path, series, initial, approval_sha256, summary_sha256):
    """Caller holds the series lock. Verify the whole prefix, then this generation."""
    summary = json.loads((path / ("summary-" + approval_sha256)).read_bytes())
    require(pod.digest(summary) == summary_sha256 and summary["approval"] == approval_sha256)
    quote = pod.QuotePlan(**initial["quote"]["plan"])
    series.validate(quote, initial["deadline"] - quote.stop_s - pod.STOP_MARGIN)
    _check_stop(summary, initial, quote)
    confirmed = summary["confirmed"]
    require(type(confirmed) is list and len(confirmed) == len(series.portions)
            and all(is_hex(pin, 64) for pin in confirmed)
            and summary["preview"]["receipt"] == confirmed[-1])
    # Includes dispatch markers, previous links, paid-input uniqueness and CUDA close.
    pod.next_position(path, (*series.prefix, *confirmed))
    binding = dict(instance_id=initial["id"], session=initial["session"],
                   generation=initial["generation"], deadline=initial["deadline"])
    for index, (part, pin) in enumerate(zip(series.portions, confirmed), len(series.prefix)):
        claim = json.loads((path / f"claim-{index}").read_bytes())
        receipt = json.loads((path / f"receipt-{index}").read_bytes())
        require(pod.digest(receipt) == pin and receipt["claim"] == pod.digest(claim)
                and is_hex(receipt["imported"], 64) and is_hex(claim["pristine"], 64)
                and claim["approval"] == approval_sha256 and claim["ref"] == part.ref
                and claim["plan"] == part.plan.sha256 and part.plan.partition == "search"
                and canonical(claim["binding"]) == canonical(binding)
                and claim.get("cuda_launch", "") == series.launch_sha256)
    return summary["preview"]


@contextmanager
def _confirmed_spool(series_catalog, series, initial, approval_sha256, summary_sha256, approved, key):
    """Same private receipt after detached export or prepaid remote transfer."""
    try:
        require(type(series) is pod.Series and is_hex(approval_sha256, 64)
                and is_hex(summary_sha256, 64) and series.approval(initial) == approval_sha256
                and type(initial["generation"]) is int and initial["generation"] > 0
                and all(pod.Rental._binding(initial)))
        last, spec = series.portions[-1], series.preview
        require(series.split == approved.split_id and digest(last.run) == approved.selection.run_id_sha256
                and last.plan.sha256 == approved.selection.plan_sha256
                and last.plan.split_sha256 == approved.selection.sealed_manifest_sha256
                and spec.selection_sha256 == sha256(approved.header()).hexdigest()
                and spec.key_sha256 == sha256(key).hexdigest())
        path = pod.registry(series_catalog, series, create=False)
        with locked(path / "lock"):
            receipt = _verified_receipt(path, series, initial, approval_sha256, summary_sha256)
            name, pin = receipt["spool"], receipt["package_sha256"]
            require(receipt["status"] == "complete" and re.fullmatch(r"\.preview-[0-9a-f]{32}", name)
                    and receipt["selection_sha256"] == spec.selection_sha256
                    and receipt["journal_sha256"] == pod_report_preview.journal_pin(
                        approved=approved, package_sha256=pin))
            require((path / name).lstat().st_size <= spec.maximum)
            yield path / name, receipt
    except Exception:
        raise ValueError("Передача превью search после остановки не подтверждена") from None


def bind_after_stop(*, series_catalog, series, initial, approval_sha256, summary_sha256,
                    approved, key, replay: pod_report_preview.ReplayPins, manifest, run,
                    record_bound, other_journal_sha256=None):
    """Append once to the private replay journal. Return True from the sink only after commit."""
    with _confirmed_spool(series_catalog, series, initial, approval_sha256, summary_sha256,
                          approved, key) as (path, receipt):
        require(type(approved.selection) is BeforeReplay)
        pin = receipt["package_sha256"]
        verified = pod_report_preview.reload(path, approved=approved, key=key, package_sha256=pin)
        require(verified["previews_sha256"] == receipt["previews_sha256"])
    return pod_report_preview.bind_replay(
        approved=approved, package_sha256=pin, preview_journal_sha256=receipt["journal_sha256"],
        previews_sha256=receipt["previews_sha256"], replay=replay, manifest=manifest, run=run,
        record_bound=record_bound, other_journal_sha256=other_journal_sha256)


def prepare_after_stop(directory, *, series_catalog, series, initial, approval_sha256, summary_sha256,
                       approved, key, catalog, access, sources, replay_base, replay_configs,
                       manifest, labels, vocabulary, run, evidence, measurements,
                       record_prepared, other_journal_sha256=None, replay_binding=None):
    """Prepare before pin_final. Supply {} / [] for absent evidence / measurements."""
    with _confirmed_spool(series_catalog, series, initial, approval_sha256, summary_sha256,
                          approved, key) as (path, receipt):
        require(receipt["previews_sha256"] == sources.previews_sha256)
        projection = pod_report_preview.for_source_pins(
            path, approved=approved, key=key, package_sha256=receipt["package_sha256"],
            sources=sources, other_journal_sha256=other_journal_sha256, replay_binding=replay_binding)
        # Check the same detached decisions that prepare_package will pin.
        evidence = json.loads(canonical(evidence))
        _check_geometry(approved, evidence)

    return cohort_visual_package.prepare_package(
        directory, catalog=catalog, access=access, sources=sources, replay_base=replay_base,
        replay_configs=replay_configs, manifest=manifest, labels=labels, vocabulary=vocabulary,
        run=run, evidence=evidence, measurements=measurements, record_prepared=record_prepared,
        **projection)
