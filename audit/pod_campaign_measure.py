"""Synthetic prepare only: guarded client RAM and optional separate server samples."""
import argparse
import json
import math
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from audit import pod_campaign_fixture as fixture
from audit import pod_client_memory as memory
from wdv3_server.contract import digest, is_hex


COUNTS = (1, 100)
SERVER_INTERVAL = 0.02
SERVER_MAX_GAP = 0.2  # Reject stalls longer than ten nominal sampling periods.
SERVER_WAIT = 2.0
CLIENT = (sys.executable, "-c",
          "import sys; from audit.pod_campaign_measure import _client; _client(*sys.argv[1:])",
          "{inputs}", "{receipt}", "{run_id}")


def _claim(envelope, run_id):
    return dict(run_id=run_id,
                processed_refs=[frame["ref"] for frame in envelope["result"]["frames"]],
                result_sha256=digest(envelope))


def _client(inputs, receipt, run_id):
    envelope = fixture.prepare_inputs(memory.load_inputs_json(inputs), run_id)
    with Path(receipt).open("x", encoding="utf-8") as stream:
        json.dump(_claim(envelope, run_id), stream)


# Never forward a client-supplied filename, guard event, diagnosis or exception.
_REASONS = frozenset("""
    guard_evidence_missing guard_evidence_corrupt guard_token_mismatch
    guard_final_duplicate_root guard_recorder_not_in_tree guard_evidence_missing_final
    guard_installed_missing_root guard_evidence_sequence_gap guard_final_mismatch
    guard_tree_coverage_unverified guard_unaccounted_descendants guard_violations
    receipt_missing receipt_too_large receipt_unreadable receipt_schema
    receipt_run_id_missing receipt_run_id_mismatch receipt_duplicate_refs
    receipt_unknown_refs receipt_missing_refs no_memory_samples peak_metric_unavailable
    server_inside_client_tree server_exclusion_unverified client_returncode
    monitor_status refused pillow_guard_unverified
""".split())
_STOPS = {"reserve_below_minimum", "private_limit_exceeded", "rss_limit_exceeded",
          "telemetry_unavailable", "timeout", "cancelled", "launch_failed",
          "server_inside_client_tree", None}


def _metrics(raw):
    low = raw["low_ram"]
    guard = raw["guard"]
    row = {key: raw[key] for key in (
        "run_id", "measurement_accepted", "inputs", "samples", "peak_private_bytes",
        "peak_rss_bytes", "min_available_bytes", "elapsed_seconds", "returncode",
        "server_checks", "server_outside_seen", "server_excluded_verified")}
    stop = low.get("stop_reason")
    row.update(
        limits=raw["limits"], tree_metric=low["limits"]["tree_metric"],
        preflight_available_bytes=(low.get("preflight") or {}).get("available_bytes"),
        monitor_status=low["status"], stop_reason=stop if stop in _STOPS else "unknown",
        guard_observed_tree_accounted=guard["observed_tree_accounted"],
        pillow_guard_verified=guard.get("pillow_guard_verified") is True,
        guard_violation_count=len(guard["violations"]),
        guard_violations=[v["category"] if v["category"] in (
            "local_decode", "forbidden_import", "model_weight_open", "guard_handshake_unconfirmed")
            else "unknown" for v in guard["violations"]],
        scenario_accepted=False, prepare_verified=False, rejection_reasons=[])
    reasons = row["rejection_reasons"]
    for reason in raw["rejection_reasons"]:
        code = reason.partition(":")[0]
        reasons.append(code if code in _REASONS else "unknown_measurement_rejection")
    if not raw["measurement_accepted"] and not reasons:
        reasons.append("measurement_rejected")
    if not guard["observed_tree_accounted"] or not guard["token_verified"] or guard["violations"]:
        reasons.append("guard_not_confirmed")
    if not row["pillow_guard_verified"] and "pillow_guard_unverified" not in reasons:
        reasons.append("pillow_guard_unverified")
    if not raw["server_excluded_verified"] or not 2 <= raw["server_outside_seen"] <= raw["server_checks"]:
        reasons.append("server_exclusion_not_repeated")
    return row


def _recover_first(root, entries, rows):
    """Only numeric diagnostics survive a failed campaign; disk cannot attest success."""
    path = root / "count_1.report.json"
    try:
        if path.is_symlink() or not path.is_file():
            return
        with path.open("rb") as stream:
            data = stream.read(memory.MAX_RECEIPT_BYTES + 1)
        if len(data) > memory.MAX_RECEIPT_BYTES:
            return
        raw = json.loads(data)
        inputs = memory.summarize_inputs(entries)
        if raw["inputs"] != inputs or not is_hex(raw["run_id"]):
            return
        metrics = {key: raw[key] for key in (
            "samples", "peak_private_bytes", "peak_rss_bytes", "min_available_bytes",
            "elapsed_seconds", "returncode", "server_checks", "server_outside_seen")}
        if any(value is not None and (type(value) not in (int, float) or not math.isfinite(value))
               for value in metrics.values()):
            return
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return
    rows["1"] = dict(metrics, inputs=inputs, run_id=raw["run_id"], partial=True,
                     measurement_accepted=False, prepare_verified=False, scenario_accepted=False,
                     rejection_reasons=["partial_report_unverified"])


def _verify(server, entries, row, receipt):
    reasons = row["rejection_reasons"]
    try:
        envelope = server.verify(len(entries), row["run_id"])
        expected = _claim(envelope, row["run_id"])
    except Exception:
        reasons.append("server_prepare_verification_failed")
        return
    if expected["processed_refs"] != [entry.ref for entry in entries]:
        reasons.append("server_refs_mismatch")
        return
    try:
        with receipt.open("rb") as stream:
            data = stream.read(memory.MAX_RECEIPT_BYTES + 1)
        if len(data) > memory.MAX_RECEIPT_BYTES:
            reasons.append("receipt_too_large")
            return
        claim = json.loads(data)
    except (OSError, ValueError):
        reasons.append("receipt_unreadable")
        return
    if type(claim) is not dict or claim.keys() != expected.keys():
        reasons.append("receipt_schema")
        return
    for field in expected:
        if claim[field] != expected[field]:
            reasons.append(f"receipt_{field}_mismatch")
    if claim == expected:
        row.update(prepare_verified=True, result_sha256=expected["result_sha256"],
                   processed_refs_sha256=digest(expected["processed_refs"]))


def _server_identity(server):
    # Pin once to the child's ready message, not the current occupant of the PID.
    ready = json.loads(server.env[fixture._ENV])
    pid, created = server.pid, ready["created"]
    if (type(pid) is not int or pid <= 0 or ready["pid"] != pid
            or type(created) not in (int, float) or not math.isfinite(created) or created <= 0):
        raise ValueError("invalid server identity")
    return pid, created


@contextmanager
def _server_window(identity, result):
    """Whole run_campaign call: input checks through report write, before post-stop verification."""
    pid, created = identity
    errors = []
    stats = dict(scope="server_process_only", pid=pid, create_time=created,
                 window="whole_run_campaign_including_input_checks_and_report_write",
                 interval_seconds=SERVER_INTERVAL, gap_limit_seconds=SERVER_MAX_GAP,
                 max_gap_seconds=0.0,
                 samples=0, periodic_samples=0, peak_rss_bytes=None,
                 peak_private_bytes=None, complete=False)
    try:
        import psutil
    except ImportError:
        result.update(stats, errors=["psutil_unavailable"])
        raise
    stop = threading.Event()
    ready = threading.Event()
    finished = threading.Event()
    abandoned = threading.Event()
    start = previous = time.monotonic()

    def sample():
        nonlocal previous
        try:
            process = psutil.Process(pid)
            if process.create_time() != created:
                errors.append("identity_mismatch")
                return False
            info = process.memory_info()
            if not process.is_running():
                errors.append("identity_lost")
                return False
            rss = info.rss
            private = getattr(info, "private", None)
            if type(rss) is not int or rss <= 0:
                errors.append("rss_unavailable")
                return False
            if (sys.platform == "win32" or private is not None
                    or stats["peak_private_bytes"] is not None):
                if type(private) is not int or private <= 0:
                    errors.append("private_unavailable")
                    return False
                stats["peak_private_bytes"] = max(stats["peak_private_bytes"] or 0, private)
            now = time.monotonic()
            stats["max_gap_seconds"] = max(stats["max_gap_seconds"], now - previous)
            previous = now
            stats["peak_rss_bytes"] = max(stats["peak_rss_bytes"] or 0, rss)
            stats["samples"] += 1
            return True
        except psutil.NoSuchProcess:
            errors.append("process_gone")
        except psutil.AccessDenied:
            errors.append("access_denied")
        except Exception:
            errors.append("sample_failed")
        return False

    def poll():
        try:
            if not sample() or stop.is_set():
                return
            ready.set()
            while not stop.wait(SERVER_INTERVAL):
                if not sample():
                    return
                stats["periodic_samples"] += 1
            if not abandoned.is_set() and sample():
                finished.set()
        except Exception:
            errors.append("sampler_failed")
        finally:
            ready.set()

    worker = threading.Thread(target=poll, name="prepare-server-memory", daemon=True)
    worker.start()
    started = False
    try:
        if not ready.wait(SERVER_WAIT):
            errors.append("preflight_timeout")
            raise TimeoutError("server preflight timeout")
        if not stats["samples"] or errors:
            raise RuntimeError("server preflight failed")
        started = True
        yield
    finally:
        stop.set()
        worker.join(timeout=SERVER_WAIT)
        # A stuck OS query may return after fixture cleanup. Publish only a snapshot.
        if worker.is_alive():
            abandoned.set()
        result.update(stats, errors=list(errors), elapsed_seconds=time.monotonic() - start)
        if abandoned.is_set():
            result["errors"].append("sampler_join_timeout")
        if started and not finished.is_set():
            result["errors"].append("missing_final_sample")
        if started and not result["periodic_samples"]:
            result["errors"].append("no_periodic_samples")
        if result["max_gap_seconds"] > SERVER_MAX_GAP:
            result["errors"].append("sampling_gap")
    result["complete"] = not result["errors"]


def measure(*, small=False, server_memory=False):
    """Keep manifests, raw monitor reports and guard tokens inside the temporary fixture."""
    rows = {}
    report = dict(scope="synthetic_prepare_client_process_tree_only", small=small,
                  require_50mp=not small, scenarios=rows, rejection_reasons=[],
                  prepare_measurement_accepted=False, end_to_end_verified=False)
    stage = "fixture_start"
    try:
        with fixture.campaign_fixture(small=small) as server:
            stage = "manifest"
            subsets = memory.campaign_scenarios(server.entries, counts=COUNTS, require_50mp=not small)
            jpeg = subsets["1"][0]
            if jpeg.format != "JPEG" or jpeg.pixels != (1_000_000 if small else 50_000_000):
                report["rejection_reasons"].append("unexpected_jpeg_size")
                return report
            stage = "measurement"
            root = server.root / "measurement"
            root.mkdir()

            def campaign(entries, counts):
                return memory.run_campaign(
                    CLIENT, entries, counts=counts, require_50mp=not small,
                    out_dir=root, server_pid=server.pid, env=server.env)["scenarios"]

            if server_memory:
                report["scope"] = "synthetic_prepare_client_tree_and_separate_server_process"
                stage = "server_identity"
                identity = _server_identity(server)
                for name, entries in subsets.items():
                    stats = {}
                    stage = "server_memory"
                    rows[name] = dict(server_memory=stats, partial=True, scenario_accepted=False,
                                      measurement_accepted=False, prepare_verified=False,
                                      rejection_reasons=["incomplete_scenario"])
                    with _server_window(identity, stats):
                        stage = "measurement"
                        raw = campaign(entries, (len(entries),))[name]
                    row = _metrics(raw)
                    row["server_memory"] = stats
                    rows[name] = row
                    if not stats["complete"]:
                        row["rejection_reasons"].append("server_memory_incomplete")
                        if "sampler_join_timeout" in stats["errors"]:
                            report["rejection_reasons"].append("server_memory_timeout")
                            return report
            else:
                try:
                    scenarios = campaign(server.entries, COUNTS)
                except Exception:
                    _recover_first(root, subsets["1"], rows)
                    raise
                for name in subsets:
                    rows[name] = _metrics(scenarios[name])
            stage = "server_stop"
            server.stop()
            stage = "verification"
            for name, entries in subsets.items():
                row = rows[name]
                if row["inputs"] != memory.summarize_inputs(entries):
                    row["rejection_reasons"].append("measurement_inputs_mismatch")
                if not is_hex(row["run_id"]):
                    row["rejection_reasons"].append("invalid_run_id")
                    continue
                _verify(server, entries, row, root / f"count_{name}.receipt.json")
            if rows["1"]["run_id"] == rows["100"]["run_id"]:
                report["rejection_reasons"].append("duplicate_run_id")
                for row in rows.values():
                    row["rejection_reasons"].append("duplicate_run_id")
            stage = "fixture_cleanup"
    except Exception as exc:
        suffix = "timeout" if isinstance(exc, TimeoutError) else "failed"
        report["rejection_reasons"].append(f"{stage}_{suffix}")
        return report
    for row in rows.values():
        row["scenario_accepted"] = (row["measurement_accepted"] is True
                                    and row["prepare_verified"] and not row["rejection_reasons"])
    report["prepare_measurement_accepted"] = not report["rejection_reasons"] and all(
        rows[str(count)]["scenario_accepted"] for count in COUNTS)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--small", action="store_true", help="1 MP JPEG control instead of 50 MP")
    parser.add_argument("--server-memory", action="store_true",
                        help="sample server RAM across each full scenario, including input checks "
                             "and report writing, not just compute")
    args = parser.parse_args(argv)
    report = measure(small=args.small, server_memory=args.server_memory)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["prepare_measurement_accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
