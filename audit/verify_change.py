"""Run offline regression groups from the repository root."""
import argparse
from itertools import chain
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


BASE = (
    "test_saved_region_filters", "test_region_filter_outcomes", "test_conditional_tags",
    "test_folder_postprocessing", "test_comfy_export", "test_cascade_tags",
    "test_tag_policies", "test_tag_regex", "test_artifact_store", "test_result_package",
    "test_nested_detectors", "test_result_catalog", "test_result_files", "test_child_subtraction",
    "test_region_padding", "test_custom_rules", "test_ensemble", "test_coordinates", "test_tag_review",
)
VALIDATE = ["openspec", "validate", "--all", "--strict", "--no-interactive"]
COMFY = ("test_workflow_snapshot", "test_comfy_nodes", "test_result_files_ui", "test_child_subtraction_ui",
         "test_padding_ui", "test_custom_rules_ui", "test_ensemble_ui", "test_coordinates_ui", "test_tag_review_ui")
COMFY_RETRY = "python -B -m audit.verify_change --profile comfy"
SCENARIOS = ("yolo-cpu", "sam-cpu", "yolo-sam-cpu")


def worker(module, output, comfy_root=None):
    if comfy_root:
        sys.path.append(comfy_root)
        sys.argv = sys.argv[:1]
        try:
            import comfy.cli_args
            comfy.cli_args.args.cpu = True
            from comfy_api.latest import io  # noqa: F401
        except ImportError as error:
            print(error, file=sys.stderr)
            return 3
    suite = unittest.defaultTestLoader.loadTestsFromName("audit." + module)
    result = unittest.TextTestRunner().run(suite)
    counts = dict(tests=result.testsRun, skipped=len(result.skipped),
                  errors=len(result.errors), failures=len(result.failures))
    Path(output).write_text(json.dumps(counts), encoding="utf-8")
    return int(not result.wasSuccessful() or not result.testsRun or bool(result.skipped))


def run(name, command, *, counts=None, timeout=180):
    env = dict(os.environ, HF_HUB_OFFLINE="1", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="",
               PYTHONIOENCODING="utf-8")
    try:
        process = subprocess.run(command, env=env, timeout=timeout, capture_output=True,
                                 encoding="utf-8", errors="replace")
    except OSError:
        return dict(name=name, status="unavailable", reason="Cannot start tool")
    except subprocess.TimeoutExpired:
        return dict(name=name, status="fail", reason=f"Timeout after {timeout}s")
    if process.returncode:
        print(process.stdout, process.stderr, file=sys.stderr)
    stats = {}
    if counts is not None:
        if process.returncode == 3:
            return dict(name=name, status="unavailable", reason="Missing ComfyUI API")
        if not counts.exists():
            return dict(name=name, status="fail", reason="No unittest result")
        stats = json.loads(counts.read_text(encoding="utf-8"))
    reason = f"Exit {process.returncode}" if process.returncode else "OK"
    if stats:
        if not stats["tests"]:
            reason = "Empty test group"
        elif stats["errors"] or stats["failures"]:
            reason = f'{stats["errors"]} errors, {stats["failures"]} failures'
        elif stats["skipped"]:
            reason = "Required test skipped"
    return dict(name=name, status="pass" if reason == "OK" else "fail", reason=reason, **stats)


def checks():
    Path("temp").mkdir(exist_ok=True)  # test_artifact_store isolates its stores here.
    cli = shutil.which("openspec") or "openspec"
    validation = run("openspec", [cli, *VALIDATE[1:]])
    try:
        version = subprocess.check_output([cli, "--version"], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        version = None
    yield dict(validation, version=version, retry=" ".join(VALIDATE))
    with tempfile.TemporaryDirectory() as temp:
        for module in BASE:
            output = Path(temp) / module
            # Replaying all regional policies on saved evidence can take over 3 min on CPU.
            timeout = 360 if module == "test_region_filter_outcomes" else 180
            row = run(module, [sys.executable, "-B", "-m", "audit.verify_change",
                               "--worker", module, str(output)], counts=output, timeout=timeout)
            yield dict(row, retry=f"python -B -m unittest audit.{module}")


def comfy_checks(args):
    with tempfile.TemporaryDirectory() as temp:
        for module in COMFY:
            if args.profile != "comfy":
                row = dict(name=module, status="not_requested", reason="Base profile")
            elif not args.comfy_root or not (args.comfy_root / "comfy").is_dir():
                row = dict(name=module, status="unavailable", reason="Set COMFY_ROOT")
            else:
                output = Path(temp) / module
                row = run(module, [args.comfy_python, "-B", "-m", "audit.verify_change",
                                   "--worker", module, str(output), str(args.comfy_root.resolve())],
                          counts=output)
            yield dict(row, retry=COMFY_RETRY)


def real_check(args):
    retry = "python -B -m audit.verify_change --scenario "
    if not args.scenario:
        yield dict(name="real", status="not_requested", reason="No scenario selected",
                   retry=retry + "<scenario>")
        return
    if not hasattr(os, "killpg"):
        row = dict(name="real", status="unavailable", reason="Real runner requires POSIX")
    elif not args.comfy_root or not (args.comfy_root / "main.py").is_file():
        row = dict(name="real", status="unavailable", reason="Set COMFY_ROOT")
    else:
        work = Path(tempfile.mkdtemp(prefix="comfy-", dir="temp")) / "run"
        row = run("real", [args.comfy_python, "-B", "-m", "audit.run_comfy_cpu", args.scenario,
                           "--comfy-root", str(args.comfy_root), "--work", str(work),
                           "--model-cache", "temp/verification-model-cache"], timeout=2100)
        print("Real diagnostics:", work)
    if args.profile == "comfy":
        retry += args.scenario + " --profile comfy"
    else:
        retry += args.scenario
    yield dict(row, scenario=args.scenario, retry=retry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("temp/verification.json"))
    parser.add_argument("--profile", choices=("base", "comfy"), default="base")
    parser.add_argument("--comfy-root", type=Path, default=os.getenv("COMFY_ROOT"))
    parser.add_argument("--comfy-python", default=os.getenv("COMFY_PYTHON", sys.executable))
    parser.add_argument("--scenario", choices=SCENARIOS)
    args = parser.parse_args(argv)
    results = []
    for row in chain(checks(), comfy_checks(args), real_check(args)):
        row["required"] = row["status"] != "not_requested"
        results.append(row)
        count = f' ({row["tests"]} tests)' if "tests" in row else ""
        print(f'{row["status"]:14} {row["name"]}{count}: {row["reason"]}', flush=True)
        if row["required"] and row["status"] != "pass":
            print("  Retry:", row["retry"])
    failed = any(row["required"] and row["status"] != "pass" for row in results)
    report = dict(profile=args.profile, python=platform.python_version(), checks=results,
                  status="fail" if failed else "pass")
    try:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        print(f"Cannot write report: {error}", file=sys.stderr)
        return 1
    print(f'{report["status"].upper()}: {args.report}')
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(worker(*sys.argv[2:]))
    raise SystemExit(main())
