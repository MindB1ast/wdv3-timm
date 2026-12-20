"""From Manager: python -B -m audit.cohort_replay_matrix --synthetic-only

One synthetic E archive, ten fresh reuse_only replays in a separate executor.
Each wall interval includes full acceptance, not production or process startup.
Order: A then C, ascending sizes. Interpreter and OS file cache may be warm.
Synthetic pins bind this run only; no operator attestation or real admission.
The producer fixture stubs its series and loaders; zero calls refers to replay.
"""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import get_clock_info

from Scripts.low_ram_monitor import LowRamError, LowRamLimits, LowRamMonitor
from audit import test_pod_archive_to_history as fixture
from audit.test_pod_clean_replay import _without_models


LIMITS = LowRamLimits(reserve_mib=768)
SIZES = (1, 5, 10, 50, 100)
PROFILES = ("A", "C")
COUNT = 100
ORDER = tuple((code, size) for code in PROFILES for size in SIZES)
RAM_FIELDS = ("samples", "peak_private_bytes", "peak_rss_bytes", "min_available_bytes")


class PhaseFailure(RuntimeError):
    """Only fixed phase names may cross the diagnostics boundary."""


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare(root):
    """Manager builds expectations independently of the producer and replay."""
    from audit.test_pod_scoring_catalog import VOCAB_CSV, VOCAB_PIN
    from manager.optimizer_contract import digest, profile_digest
    from Scripts.inference_plan import file_digest
    from wdv3_server.contract import PROTOCOL, Plan, digest as plan_digest
    from wdv3_server.inference import Inference
    from wdv3_server.manifest import LIMITS as manifest_limits, Original, schedule

    bindings = [(f"{i:032x}", f"{COUNT-i}.png", digest(i)) for i in range(COUNT)]
    entries = tuple(Original(ref, image, 80, "png", 2, 1) for ref, _, image in bindings)
    profiles = (fixture._target_profile("E"),)
    plan = Plan(PROTOCOL, "a" * 32, 1, "search", "search", digest("split"),
                tuple(e.commitment for e in entries), schedule(entries),
                plan_digest(profiles), manifest_limits, digest("versions"), VOCAB_PIN)
    spec = Inference(plan, entries, profiles)
    (root / "spec.json").write_text(json.dumps(asdict(spec)), encoding="utf-8")
    (root / "vocabulary.csv").write_bytes(VOCAB_CSV)
    targets = {}
    for code in PROFILES:
        profile = fixture._target_profile(code)
        detectors = {d["name"]: d["model_sha256"] for d in profile["detectors"]
                     if d["enabled"]}
        expected = dict(profile_name=code, profile_sha256=profile_digest(profile),
                        weights=dict(wd=fixture._pin("wd-weights"), detectors=detectors))
        targets[code] = dict(profile=profile, expected=expected)
    return dict(plan_sha256=plan.sha256, bindings=bindings, targets=targets,
                filter_version=file_digest(fixture.REPO_ROOT / "comfy_evidence.py"))


def _admit(size, available):
    if type(size) is not int or size < 0:
        raise ValueError("invalid memory charge")
    if type(available) is not int or available < LIMITS.reserve_bytes + size:
        raise MemoryError("insufficient replay reserve")


def _validated_clock(clock):
    resolution = clock["resolution_s"]
    if (set(clock) != {"name", "monotonic", "resolution_s"}
            or clock["name"] != "perf_counter_ns" or clock["monotonic"] is not True
            or type(resolution) not in (int, float)
            or not math.isfinite(resolution) or resolution <= 0):
        raise ValueError("invalid executor clock")
    return clock


def _measure(root, inputs_sha256):
    from audit import cohort_benchmark, cohort_replay_benchmark as exact, cohort_replay_prefix
    from manager.optimizer_contract import digest

    info = get_clock_info("perf_counter")
    clock = _validated_clock(dict(name="perf_counter_ns", monotonic=info.monotonic,
                                  resolution_s=info.resolution))
    available = LowRamMonitor(LIMITS).telemetry.available_bytes
    spec = fixture._load_spec(root)
    inputs = _read(root / "inputs.json")
    if digest(inputs) != inputs_sha256:
        raise ValueError("changed synthetic pins")
    bindings = tuple(map(tuple, inputs["bindings"]))
    receipt = _read(root / "receipt.json")
    if len(bindings) != COUNT:
        raise ValueError("wrong archive population")

    def admit(size):
        _admit(size, available())

    rows = []
    for code in PROFILES:
        target = inputs["targets"][code]
        expected = target["expected"]
        facts = dict(filter_version=inputs["filter_version"], targets=[expected])
        for size in SIZES:
            admit(0)
            cell = dict(mode="reuse_only", profile=code, size=size,
                        profile_sha256=expected["profile_sha256"],
                        frames=[key for _, key, _ in bindings[:size]])
            pins = exact.ReplayPins(digest(cell), inputs["plan_sha256"],
                                    inputs["receipt_sha256"], bindings, facts)
            measure = exact.measure if size == COUNT else cohort_replay_prefix.measure
            evidence = measure(cell=cell, pins=pins, archive=root / "archive.v2",
                               spec=spec, receipt=receipt, vocabulary=root / "vocabulary.csv",
                               target=target["profile"], admit=admit)
            result = cohort_benchmark._result(cell, evidence["observation"])
            verification_s = (evidence["benchmark_witness"]["verification_ns"] / 1e9
                              if size < COUNT else None)
            rows.append(dict(profile=code, size=size, first_s=result["first_s"],
                             verification_s=verification_s,
                             wall_s=result["wall_s"], frames_per_s=size / result["wall_s"],
                             model_calls=result["calls"]))
    admit(0)
    return dict(executor_clock=clock, cells=rows)


def _child(phase, directory, *pins):
    # Guard imports before either child loads the backend. The fixture's own
    # inner patch replaces the loader traps with non-callable stubs.
    with _without_models(producer=True):
        if phase == "producer":
            status = fixture._phase_producer(directory)
        elif phase == "executor":
            root = Path(directory)
            report = _measure(root, *pins)
        else:
            raise ValueError("unknown phase")
    if phase == "producer":
        return status
    (root / "matrix.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return 0


def _ram(overall):
    # A missing peak (e.g. optional Linux USS) stays null, never zero.
    values = {key: overall.get(key) for key in RAM_FIELDS}
    if any(v is not None and (type(v) is not int or v < 0) for v in values.values()):
        raise ValueError("invalid RAM telemetry")
    return values


def _phase(python, phase, root, *pins):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    entry = ("import sys; from audit.cohort_replay_matrix import _child; "
             "raise SystemExit(_child(*sys.argv[1:]))")
    report = LowRamMonitor(LIMITS).run(
        [python, "-B", "-c", entry, phase, str(root), *pins],
        phase=phase, timeout=600, cwd=str(fixture.REPO_ROOT),
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if report["status"] != "completed" or report["returncode"] != 0:
        raise PhaseFailure(phase)
    return _ram(report["overall"])


def _validated_cells(rows):
    fields = {"profile", "size", "first_s", "verification_s", "wall_s",
              "frames_per_s", "model_calls"}
    if type(rows) is not list or len(rows) != len(ORDER):
        raise ValueError("incomplete replay matrix")
    for row, (code, size) in zip(rows, ORDER, strict=True):
        if (type(row) is not dict or set(row) != fields or row["profile"] != code
                or type(row["size"]) is not int or row["size"] != size
                or type(row["model_calls"]) is not int or row["model_calls"] != 0):
            raise ValueError("invalid replay cell")
        first, wall, rate = row["first_s"], row["wall_s"], row["frames_per_s"]
        if (not all(type(v) in (float, int) and math.isfinite(v) and v > 0
                    for v in (first, wall, rate))
                or first > wall or rate != size / wall):
            raise ValueError("invalid replay timing")
        verify = row["verification_s"]
        if size == COUNT:
            if verify is not None:
                raise ValueError("unmeasured exact verification")
        elif type(verify) not in (int, float) or not 0 <= verify <= first:
            raise ValueError("invalid prefix verification timing")
    return rows


def _matrix(root):
    from manager.optimizer_contract import digest

    python = fixture._phase_python("replay")
    inputs = _prepare(root)
    producer = _phase(python, "producer", root)
    receipt = _read(root / "receipt.json")
    archive_bytes = (root / "archive.v2").stat().st_size
    if archive_bytes != receipt["size"] or _read(root / "producer.json")["torch_loaded_real"]:
        raise ValueError("invalid production")
    inputs["receipt_sha256"] = digest(receipt)
    (root / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
    executor = _phase(python, "executor", root, digest(inputs))
    report = _read(root / "matrix.json")
    clock = _validated_clock(report["executor_clock"])
    cells = _validated_cells(report["cells"])
    return dict(synthetic=True, real_admission_confirmed=False, source_profile="E",
                archive_frames=COUNT, archive_bytes=archive_bytes, mode="reuse_only",
                synthetic_pins=True, order="A_then_C_ascending_sizes",
                interpreter_and_file_cache_may_be_warm=True,
                ram_by_phase=dict(producer=producer, executor=executor),
                reserve_mib=LIMITS.reserve_mib, executor_clock=clock, cells=cells)


def main(argv):
    if argv != ["--synthetic-only"]:
        print("usage: python -B -m audit.cohort_replay_matrix --synthetic-only",
              file=sys.stderr)
        return 2
    try:
        LowRamMonitor(LIMITS).preflight()
        with _without_models(), tempfile.TemporaryDirectory() as directory:
            report = _matrix(Path(directory))
        print(json.dumps(report, allow_nan=False))
    except (LowRamError, PhaseFailure) as error:
        reason = "monitor" if isinstance(error, LowRamError) else str(error)
        print(json.dumps(dict(synthetic=True, real_admission_confirmed=False,
                              error=reason + "_failed")))
        return 1
    except Exception:
        # Child diagnostics and exceptions may contain private paths or refs.
        print('{"synthetic":true,"real_admission_confirmed":false,"error":"matrix_failed"}')
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
