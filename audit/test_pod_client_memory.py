"""Light tests for audit/pod_client_memory.py (pod task 4.1).

No 50 MP file, no hundred-file campaign process run and no server is started
here.  The 50 MP / 100-input boundaries are checked as metadata, and the
live-process checks use tiny synthetic files behind the real 768 MiB reserve
preflight (skipped honestly when the machine cannot offer that reserve).
"""

import base64
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from audit.pod_client_memory import (
    BLOCKED_EXIT_CODE,
    END_TO_END_VERIFICATION_REQUIRED_FACTS,
    GUARD_TOKEN_ENV,
    _classify_descendant,
    _is_site_package_path,
    _is_weight_path,
    _merge_descendant_kind,
    _new_server_observation,
    _patch_pillow,
    _record_server_observation,
    _server_status,
    _substitute_argv,
    _validate_guard_evidence,
    campaign_scenarios,
    load_inputs_json,
    measure_client,
    pid_in_tree,
    run_campaign,
    summarize_inputs,
    validate_campaign_entries,
    validate_inputs,
    validate_receipt_file,
)

REPO = Path(__file__).resolve().parents[1]
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AAwMCAO+ip1sAAAAASUVORK5CYII="
)

# Deliberately an echo, not a server client: it never calls any server, it
# only hashes the manifest files locally and writes their refs back.  The
# audit point is that such a receipt can make the *measurement* accepted
# (fresh, run-bound, ref-exact) but must never count as end-to-end verified.
SYNTHETIC_CLIENT = '''
import hashlib
import json
import sys
from pathlib import Path

import manager.pod_client
import manager.pod_upload

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
refs = []
for entry in manifest:
    digest = hashlib.sha256()
    with open(entry["path"], "rb") as stream:
        while True:
            block = stream.read(65536)
            if not block:
                break
            digest.update(block)
    assert digest.hexdigest() == entry["sha256"]
    refs.append(entry["ref"])
Path(sys.argv[2]).write_text(
    json.dumps({"run_id": sys.argv[3], "processed_refs": refs}),
    encoding="utf-8")
'''

# Same echo, but without the fresh run binding: a stale-style receipt.
ECHO_NO_RUN_CLIENT = '''
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
Path(sys.argv[2]).write_text(
    json.dumps({"processed_refs": [e["ref"] for e in manifest]}),
    encoding="utf-8")
'''

# Grandchild launched with a cleared environment: no sitecustomize guard,
# no evidence token.  It stays alive briefly so the parent's tree watcher
# can observe (and fail to account for) its pid.
CLEARED_ENV_GRANDCHILD_CLIENT = '''
import subprocess
import sys
import time

code = "import time; time.sleep(0.6)"
completed = subprocess.run([sys.executable, "-c", code], env={})
assert completed.returncode == 0, completed.returncode
time.sleep(0.1)
'''

# Forges a root child_exit line into the shared evidence file, then fails.
# The parent must reject on duplicate/inconsistent root finals.
FORGED_FINAL_CLIENT = '''
import json
import os
import sys

line = json.dumps({
    "event": "child_exit", "pid": os.getpid(), "seq": 999,
    "guard_token": os.environ["WDV3_POD_CLIENT_GUARD_TOKEN"],
    "outcome": "completed", "returncode": 0,
})
with open(os.environ["WDV3_POD_CLIENT_GUARD_EVIDENCE"], "a",
          encoding="utf-8") as stream:
    stream.write(line + "\\n")
raise SystemExit(3)
'''

GRANDCHILD_CLIENT = '''
import json
import subprocess
import sys
from pathlib import Path

completed = subprocess.run([sys.executable, "-c", "import torch"])
# A sitecustomize-only grandchild dies with a traceback (exit 1), not the
# launcher's 86; the shared guard evidence is what proves our ban fired.
assert completed.returncode != 0, completed.returncode
manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
Path(sys.argv[2]).write_text(
    json.dumps({"run_id": sys.argv[3],
                "processed_refs": [e["ref"] for e in manifest]}),
    encoding="utf-8")
'''


def entry(index, **overrides):
    data = dict(ref=f"{index + 1:032x}", size=8, width=2, height=1, format="png")
    data.update(overrides)
    return data


def _reserve_unavailable(report):
    low = report.get("low_ram") or {}
    if low.get("stop_reason") == "reserve_below_minimum":
        return True
    return any("reserve_below_minimum" in reason
               for reason in report.get("rejection_reasons", []))


def tiny_entries(root, count=2):
    entries = []
    for index in range(count):
        payload = f"synthetic-{index}\n".encode()
        path = root / f"input{index}.dat"
        path.write_bytes(payload)
        entries.append(entry(index, size=len(payload), path=str(path),
                             sha256=hashlib.sha256(payload).hexdigest()))
    return entries


class PureValidationTests(unittest.TestCase):
    def test_pixel_and_size_boundaries_without_files(self):
        ok = validate_inputs([entry(0, width=10000, height=5000, format="jpg")])
        self.assertEqual(ok[0].pixels, 50_000_000)
        self.assertEqual(ok[0].format, "JPEG")
        with self.assertRaises(ValueError):
            validate_inputs([entry(0, width=10001, height=5000, format="jpg")])
        with self.assertRaises(ValueError):
            validate_inputs([entry(0, width=10000, height=5000, format="png")])
        self.assertEqual(
            validate_inputs([entry(0, width=4000, height=4000, format="webp")])[0].pixels,
            16_000_000)
        with self.assertRaises(ValueError):
            validate_inputs([entry(0, size=32 * 1024 * 1024 + 1)])
        self.assertEqual(
            validate_inputs([entry(0, size=32 * 1024 * 1024)])[0].size,
            32 * 1024 * 1024)
        with self.assertRaises(ValueError):
            validate_inputs([entry(0), entry(0)])
        with self.assertRaises(ValueError):
            validate_inputs([entry(0, ref="xyz")])
        with self.assertRaises(ValueError):
            validate_inputs([])

    def test_summarize_50mp_threshold(self):
        below = validate_inputs([entry(0, width=9998, height=5000, format="jpeg")])
        self.assertFalse(summarize_inputs(below)["has_50mp_jpeg"])
        at = validate_inputs([entry(0, width=9999, height=5000, format="jpeg")])
        summary = summarize_inputs(at)
        self.assertTrue(summary["has_50mp_jpeg"])
        self.assertEqual(summary["max_jpeg_pixels"], 49_995_000)

    def test_campaign_scenarios_pick_largest_for_single(self):
        entries = [entry(i) for i in range(100)]
        entries[42] = entry(42, width=10000, height=5000, format="jpg")
        scenarios = campaign_scenarios(entries)
        self.assertEqual(scenarios["1"][0].ref, entries[42]["ref"])
        self.assertEqual(len(scenarios["100"]), 100)
        reasons = validate_campaign_entries(entries[:2])
        self.assertTrue(any("exactly 100" in r for r in reasons), reasons)
        reasons = validate_campaign_entries(entries[:2], counts=(1, 2))
        self.assertTrue(any("at least" in r for r in reasons), reasons)

    def test_receipt_validation(self):
        entries = validate_inputs([entry(0), entry(1)])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            good = root / "good.json"
            good.write_text(json.dumps(
                {"processed_refs": [e.ref for e in entries]}), encoding="utf-8")
            self.assertEqual(validate_receipt_file(good, entries), [])
            missing = root / "missing.json"
            missing.write_text(json.dumps(
                {"processed_refs": [entries[0].ref]}), encoding="utf-8")
            self.assertIn("receipt_missing_refs", validate_receipt_file(missing, entries))
            extra = root / "extra.json"
            extra.write_text(json.dumps(
                {"processed_refs": [e.ref for e in entries] + ["f" * 32]}),
                encoding="utf-8")
            self.assertIn("receipt_unknown_refs", validate_receipt_file(extra, entries))
            dup = root / "dup.json"
            dup.write_text(json.dumps(
                {"processed_refs": [entries[0].ref, entries[0].ref,
                                    entries[1].ref]}), encoding="utf-8")
            self.assertIn("receipt_duplicate_refs", validate_receipt_file(dup, entries))
            self.assertEqual(validate_receipt_file(root / "absent.json", entries),
                             ["receipt_missing:absent.json"])

    def test_receipt_requires_fresh_run_binding(self):
        entries = validate_inputs([entry(0), entry(1)])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            refs = [e.ref for e in entries]
            unbound = root / "unbound.json"
            unbound.write_text(json.dumps({"processed_refs": refs}),
                               encoding="utf-8")
            self.assertEqual(
                validate_receipt_file(unbound, entries, expected_run_id="run-a"),
                ["receipt_run_id_missing"])
            stale = root / "stale.json"
            stale.write_text(json.dumps(
                {"run_id": "previous-run", "processed_refs": refs}),
                encoding="utf-8")
            self.assertEqual(
                validate_receipt_file(stale, entries, expected_run_id="run-a"),
                ["receipt_run_id_mismatch"])
            fresh = root / "fresh.json"
            fresh.write_text(json.dumps(
                {"run_id": "run-a", "processed_refs": refs}), encoding="utf-8")
            self.assertEqual(
                validate_receipt_file(fresh, entries, expected_run_id="run-a"), [])

    def test_pillow_requires_both_load_hooks(self):
        class ReadOnly(type):
            def __setattr__(cls, name, value):
                raise AttributeError(name)

        class File(metaclass=ReadOnly):
            def load(self):
                pass

        class Image:
            def load(self):
                pass

        Image.load._pod_client_blocked = True  # stale marker is not evidence
        pil = SimpleNamespace(Image=SimpleNamespace(Image=Image),
                              ImageFile=SimpleNamespace(ImageFile=File))
        with patch.dict(sys.modules, {"PIL": pil}):
            self.assertFalse(_patch_pillow(None))
            pil.Image.Image = object
            self.assertFalse(_patch_pillow(None))

    def test_pillow_install_evidence_is_strict_per_pid(self):
        root = dict(event="guard_installed", pid=42, seq=1, guard_token="t",
                    pillow_guard_installed=True)
        child = dict(root, pid=43)
        final = dict(event="child_exit", pid=42, seq=2, guard_token="t",
                     outcome="completed", returncode=0)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "guard.jsonl"

            def confirmed(*events):
                path.write_text("\n".join(map(json.dumps, [root, *events, final])),
                                encoding="utf-8")
                return _validate_guard_evidence(
                    path, root_pid=42, expected_token="t", returncode=0,
                    observed_descendant_pids=[43])["pillow_guard_pids"]

            self.assertEqual(confirmed(child), [42, 43])
            self.assertEqual(confirmed(child, child), [42])
            self.assertEqual(confirmed(dict(child, guard_token="foreign")), [42])
            self.assertEqual(confirmed(dict(child, seq=True)), [42])
            for value in (False, None, 1, "true"):
                with self.subTest(value=value):
                    self.assertEqual(confirmed(dict(child, pillow_guard_installed=value)), [42])

    def test_guard_evidence_parent_validation(self):
        token = "t" * 32
        root_pid = 4242

        def line(**fields):
            return json.dumps(fields)

        def write(root, name, lines):
            path = root / name
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return path

        installed = line(event="guard_installed", pid=root_pid, seq=1,
                         guard_token=token)
        good_final = line(event="child_exit", pid=root_pid, seq=2,
                          guard_token=token, outcome="completed", returncode=0)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ok = write(root, "ok.jsonl", [installed, good_final])
            info = _validate_guard_evidence(
                ok, root_pid=root_pid, expected_token=token, returncode=0)
            self.assertEqual(info["reasons"], [])
            self.assertEqual(info["installed_pids"], [root_pid])
            self.assertEqual(info["pillow_guard_pids"], [])
            self.assertTrue(info["token_verified"])
            # Venv trampoline: handle.pid (9999) differs from the recorder
            # pid (4242).  A token-valid final from an unrelated pid must
            # be refused on kinship alone -- no observed descendant, no
            # handshake confirmation, no acceptance.
            info = _validate_guard_evidence(
                ok, root_pid=9999, expected_token=token, returncode=0)
            self.assertIn("guard_recorder_not_in_tree", info["reasons"])
            self.assertFalse(info["recorder_kinship_confirmed"])
            self.assertFalse(info["token_verified"])
            # The same recorder passes once kinship is parent-confirmed:
            # actually observed as a descendant and guard-installed...
            info = _validate_guard_evidence(
                ok, root_pid=9999, expected_token=token, returncode=0,
                observed_descendant_pids=[root_pid])
            self.assertEqual(info["reasons"], [])
            self.assertEqual(info["recorder_pid"], root_pid)
            self.assertTrue(info["recorder_kinship_confirmed"])
            # ...or confirmed by the pre-target handshake snapshot.
            info = _validate_guard_evidence(
                ok, root_pid=9999, expected_token=token, returncode=0,
                confirmed_recorder_pid=root_pid)
            self.assertEqual(info["reasons"], [])
            self.assertEqual(info["recorder_pid"], root_pid)
            # Final outcome/returncode disagreeing with the parent-observed
            # exit code is a mismatch, however innocent the lines look.
            info = _validate_guard_evidence(
                ok, root_pid=root_pid, expected_token=token, returncode=86)
            self.assertIn("guard_final_mismatch", info["reasons"])
            # A forged extra root final (the client can append; the parent
            # counts roots by pid) must reject the run.
            forged = write(root, "forged.jsonl", [installed, good_final, line(
                event="child_exit", pid=root_pid, seq=999, guard_token=token,
                outcome="completed", returncode=0)])
            info = _validate_guard_evidence(
                forged, root_pid=root_pid, expected_token=token, returncode=0)
            self.assertIn("guard_final_duplicate_root", info["reasons"])
            # Wrong-token events do not satisfy installed/final accounting.
            foreign = write(root, "foreign.jsonl", [
                line(event="guard_installed", pid=root_pid, seq=1,
                     guard_token="x" * 32),
                line(event="child_exit", pid=root_pid, seq=2,
                     guard_token="x" * 32, outcome="completed", returncode=0)])
            info = _validate_guard_evidence(
                foreign, root_pid=root_pid, expected_token=token, returncode=0)
            self.assertIn("guard_token_mismatch", info["reasons"])
            self.assertIn("guard_installed_missing_root", info["reasons"])
            self.assertIn("guard_evidence_missing_final", info["reasons"])
            # A gap in the root sequence means lines were dropped/rewritten.
            gapped = write(root, "gapped.jsonl", [installed, line(
                event="child_exit", pid=root_pid, seq=3, guard_token=token,
                outcome="completed", returncode=0)])
            info = _validate_guard_evidence(
                gapped, root_pid=root_pid, expected_token=token, returncode=0)
            self.assertIn("guard_evidence_sequence_gap", info["reasons"])
            # Violations from any pid count, token or not.
            dirty = write(root, "dirty.jsonl", [installed, line(
                event="violation", pid=7777, seq=1, guard_token="x" * 32,
                category="forbidden_import", detail="torch"), good_final])
            info = _validate_guard_evidence(
                dirty, root_pid=root_pid, expected_token=token, returncode=0)
            self.assertEqual(info["violations"][0]["category"], "forbidden_import")
            self.assertEqual(info["violations"][0]["pid"], 7777)

    def test_guard_final_outcome_exit_table_strict(self):
        token = "t" * 32
        root_pid = 4242

        def evidence(root, name, outcome, rc):
            path = root / name
            path.write_text("\n".join([
                json.dumps({"event": "guard_installed", "pid": root_pid,
                            "seq": 1, "guard_token": token}),
                json.dumps({"event": "child_exit", "pid": root_pid, "seq": 2,
                            "guard_token": token, "outcome": outcome,
                            "returncode": rc}),
            ]) + "\n", encoding="utf-8")
            return path

        # (outcome, final_rc, observed_rc, outcome_consistent)
        cases = [
            ("completed", 0, 0, True),
            ("blocked", BLOCKED_EXIT_CODE, BLOCKED_EXIT_CODE, True),
            ("failed", 3, 3, True),
            ("blocked", 0, 0, False),
            ("blocked", 1, 1, False),
            ("blocked", 0, BLOCKED_EXIT_CODE, False),
            ("completed", BLOCKED_EXIT_CODE, BLOCKED_EXIT_CODE, False),
            ("completed", 0, 3, False),
            ("failed", 0, 0, False),
            ("blocked", BLOCKED_EXIT_CODE, 0, False),
        ]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for index, (outcome, rc, observed, consistent) in enumerate(cases):
                with self.subTest(outcome=outcome, rc=rc, observed=observed):
                    path = evidence(root, f"case{index}.jsonl", outcome, rc)
                    info = _validate_guard_evidence(
                        path, root_pid=root_pid, expected_token=token,
                        returncode=observed)
                    if consistent:
                        self.assertNotIn("guard_final_mismatch",
                                         info["reasons"], info)
                    else:
                        self.assertIn("guard_final_mismatch",
                                      info["reasons"], info)

    def test_descendant_classification_and_merge(self):
        class NoSuchProcess(Exception):
            pass

        class Proc:
            def __init__(self, name=None, name_error=None, cmdline=None,
                         cmdline_error=None):
                self._name = name
                self._name_error = name_error
                self._cmdline = cmdline
                self._cmdline_error = cmdline_error

            def name(self):
                if self._name_error is not None:
                    raise self._name_error
                return self._name

            def cmdline(self):
                if self._cmdline_error is not None:
                    raise self._cmdline_error
                return self._cmdline

        # AccessDenied-style failure (any non-vanish error) is unknown --
        # the pid was observed and must stay accounted as unconfirmed.
        self.assertEqual(
            _classify_descendant(Proc(name_error=PermissionError("denied"))),
            "unknown")
        self.assertEqual(
            _classify_descendant(Proc(name_error=NoSuchProcess())), "gone")
        self.assertEqual(_classify_descendant(Proc(name="python.exe")), "python")
        self.assertEqual(
            _classify_descendant(Proc(name="ssh.exe", cmdline=["ssh"])), "other")
        self.assertEqual(
            _classify_descendant(Proc(name="ssh.exe",
                                      cmdline_error=PermissionError("denied"))),
            "unknown")
        # Merging never loses an observed pid.
        self.assertEqual(_merge_descendant_kind(None, "gone"), "unknown")
        self.assertEqual(_merge_descendant_kind(None, "unknown"), "unknown")
        self.assertEqual(_merge_descendant_kind("python", "gone"), "python")
        self.assertEqual(_merge_descendant_kind("python", "other"), "python")
        self.assertEqual(_merge_descendant_kind("python", "unknown"), "python")
        self.assertEqual(_merge_descendant_kind("unknown", "gone"), "unknown")
        self.assertEqual(_merge_descendant_kind("unknown", "other"), "other")
        self.assertEqual(_merge_descendant_kind("unknown", "python"), "python")
        self.assertEqual(_merge_descendant_kind("other", "unknown"), "other")
        self.assertEqual(_merge_descendant_kind("other", "gone"), "other")

    def test_server_status_from_polled_observations(self):
        # No pid supplied: unknown, never "excluded".
        self.assertEqual(_server_status(None, _new_server_observation()),
                         "unknown_no_server_pid")
        state = _new_server_observation()
        _record_server_observation(
            state, root_pid=10, descendant_pids={11}, server_pid=99,
            server_exists=True)
        self.assertEqual(_server_status(99, state), "outside_observed")
        # A late snapshot with the server inside flips the verdict.
        _record_server_observation(
            state, root_pid=10, descendant_pids={11, 99}, server_pid=99,
            server_exists=True)
        self.assertEqual(_server_status(99, state), "inside_client_tree")
        # A pid that never existed is unverified, not excluded.
        state = _new_server_observation()
        _record_server_observation(
            state, root_pid=10, descendant_pids=set(), server_pid=98,
            server_exists=False)
        self.assertEqual(_server_status(98, state), "unverified")

    def test_preexisting_receipt_refused_without_launch(self):
        entries = validate_inputs([entry(0)])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = root / "old-receipt.json"
            receipt.write_text('{"processed_refs": ["stale"]}', encoding="utf-8")
            marker = root / "started.txt"
            code = f"from pathlib import Path; Path({str(marker)!r}).write_text('x')"
            with self.assertRaises(ValueError):
                measure_client(
                    [sys.executable, "-c", code], kind="end_to_end",
                    inputs=entries, receipt_path=receipt)
            self.assertFalse(marker.exists())
            self.assertEqual(receipt.read_text(encoding="utf-8"),
                             '{"processed_refs": ["stale"]}')

    def test_campaign_preexisting_receipt_refused_before_launch(self):
        entries = [entry(0), entry(1)]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out_dir = root / "campaign"
            out_dir.mkdir()
            (out_dir / "count_1.receipt.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_campaign(
                    [sys.executable, "-c", "pass"], entries, counts=(1, 2),
                    require_50mp=False, out_dir=out_dir)
            self.assertFalse((out_dir / "count_1.report.json").exists())

    def test_helpers(self):
        self.assertTrue(pid_in_tree(10, 10, []))
        self.assertTrue(pid_in_tree(10, 12, [11, 12]))
        self.assertFalse(pid_in_tree(10, 99, [11, 12]))
        self.assertTrue(_is_weight_path("model.safetensors"))
        self.assertFalse(_is_weight_path("photo.jpg"))
        purelib = Path(sysconfig.get_paths()["purelib"]) / "pkg.pth"
        self.assertTrue(_is_site_package_path(str(purelib)))
        self.assertEqual(
            _substitute_argv(["run", "{inputs}", "{count}"], {"inputs": "m.json", "count": 3}),
            ["run", "m.json", "3"])
        with self.assertRaises(ValueError):
            _substitute_argv(["run", "{nope}"], {})

    def test_load_inputs_json_relative_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a.bin").write_bytes(b"x")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"inputs": [
                entry(0, size=1, path="a.bin")]}), encoding="utf-8")
            loaded = load_inputs_json(manifest)
            self.assertEqual(loaded[0].path, (root / "a.bin").resolve())


class LiveProcessBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.client_script = self.root / "synthetic_client.py"
        self.client_script.write_text(SYNTHETIC_CLIENT, encoding="utf-8")

    def measure(self, argv, **kwargs):
        allow_reserve_refusal = kwargs.pop("allow_reserve_refusal", False)
        kwargs.setdefault("poll_seconds", 0.02)
        kwargs.setdefault("timeout", 60)
        kwargs.setdefault("server_pid", os.getpid())
        report = measure_client(argv, **kwargs)
        # On a heavily loaded machine the 768 MiB reserve can disappear
        # between preflight and the child run.  That is an environment skip,
        # never a pass: the report itself records the reserve stop.
        if not allow_reserve_refusal and _reserve_unavailable(report):
            raise unittest.SkipTest(
                "768 MiB reserve became unavailable during the live check")
        return report


class LiveMeasureTests(LiveProcessBase):
    def test_end_to_end_attempt_measurement_not_verified(self):
        entries = tiny_entries(self.root)
        receipt = self.root / "receipt.json"
        report = self.measure(
            [sys.executable, str(self.client_script), "{inputs}", "{receipt}",
             "{run_id}"],
            kind="end_to_end", inputs=entries, receipt_path=receipt)
        # The synthetic client only echoes refs back; it calls no server.
        # That can accept the *measurement* (fresh run-bound receipt,
        # server observed outside) but can never verify end-to-end.
        self.assertTrue(report["accepted"], report["rejection_reasons"])
        self.assertTrue(report["measurement_accepted"])
        self.assertFalse(report["end_to_end_verified"])
        self.assertEqual(report["end_to_end"]["status"], "not_verified")
        self.assertEqual(report["end_to_end"]["reason"],
                         "no_trusted_external_verifier")
        self.assertTrue(report["end_to_end"]["client_receipt_valid_for_this_run"])
        self.assertEqual(report["end_to_end"]["required_facts"],
                         list(END_TO_END_VERIFICATION_REQUIRED_FACTS))
        self.assertEqual(report["returncode"], 0)
        self.assertEqual(report["guard"]["violations"], [])
        self.assertTrue(report["guard"]["observed_tree_accounted"])
        self.assertTrue(report["server_excluded_verified"])
        self.assertEqual(report["server_inclusion_status"], "outside_observed")
        self.assertFalse(report["server_included"])
        self.assertGreater(report["server_checks"], 0)
        self.assertEqual(report["inputs"]["count"], 2)
        self.assertGreater(report["samples"], 0)
        self.assertGreater(report["peak_rss_bytes"], 0)
        self.assertGreater(report["peak_private_bytes"], 0)
        overall = report["low_ram"]["overall"]
        self.assertEqual(report["peak_rss_bytes"], overall["peak_rss_bytes"])
        self.assertEqual(report["peak_private_bytes"], overall["peak_private_bytes"])
        self.assertEqual(report["limits"]["reserve_mib"], 768)

    def test_import_and_control_are_not_end_to_end(self):
        entries = tiny_entries(self.root)
        for kind, code in (("import", "import manager.pod_client, manager.pod_upload"),
                           ("control", "import manager.pod_transport")):
            with self.subTest(kind=kind):
                report = self.measure(
                    [sys.executable, "-c", code], kind=kind, inputs=entries)
                self.assertTrue(report["accepted"], report["rejection_reasons"])
                self.assertFalse(report["end_to_end_verified"])
                self.assertEqual(report["kind"], kind)
        rejected = self.measure(
            [sys.executable, "-c", "import manager.pod_client"],
            kind="end_to_end", inputs=entries,
            receipt_path=self.root / "never-written.json")
        self.assertFalse(rejected["accepted"])
        self.assertTrue(any(r.startswith("receipt_missing")
                            for r in rejected["rejection_reasons"]),
                        rejected["rejection_reasons"])

    def test_fresh_runs_get_distinct_ids_and_pids(self):
        first = self.measure([sys.executable, "-c", "import manager.pod_client"],
                             kind="import")
        second = self.measure([sys.executable, "-c", "import manager.pod_client"],
                              kind="import")
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertNotEqual(first["low_ram"]["pid"], second["low_ram"]["pid"])

    def test_short_pass_run_handshake_confirms_recorder(self):
        # A target that finishes immediately must still have its recorder
        # kinship confirmed *before* it runs (the recorder waits for the
        # parent ack), on both direct and venv-trampoline interpreters.
        report = self.measure([sys.executable, "-c", "pass"], kind="import")
        self.assertTrue(report["accepted"], report["rejection_reasons"])
        guard = report["guard"]
        self.assertIsNotNone(guard["handshake_recorder_pid"])
        self.assertEqual(guard["recorder_pid"],
                         guard["handshake_recorder_pid"])
        self.assertTrue(guard["recorder_kinship_confirmed"])
        self.assertTrue(guard["token_verified"])
        self.assertNotIn("guard_recorder_not_in_tree",
                         report["rejection_reasons"])

    def test_control_without_pillow_cannot_upgrade_install_after_handshake(self):
        (self.root / "PIL.py").write_text("raise ImportError('no Pillow')\n", encoding="utf-8")
        rewrite = """
import json, os
from pathlib import Path
path = Path(os.environ["WDV3_POD_CLIENT_GUARD_EVIDENCE"])
event = json.loads(path.read_text(encoding="utf-8"))
assert event["pillow_guard_installed"] is False
event["pillow_guard_installed"] = True
path.write_text(json.dumps(event) + "\\n", encoding="utf-8")
"""
        for code in ("pass", rewrite):
            with self.subTest(rewrite=code == rewrite):
                report = self.measure([sys.executable, "-c", code], kind="control",
                                      env={"PYTHONPATH": str(self.root)})
                self.assertTrue(report["accepted"], report["rejection_reasons"])
                self.assertIs(report["guard"]["pillow_guard_verified"], False)
                self.assertEqual(report["guard"]["pillow_guard_pids"], [])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow required")
    def test_pillow_verification_includes_descendant(self):
        report = self.measure([sys.executable, "-c", "pass"], kind="control")
        self.assertIs(report["guard"]["pillow_guard_verified"], True)
        (self.root / "PIL.py").write_text("raise ImportError\n", encoding="utf-8")
        code = """
import os, subprocess, sys
env = dict(os.environ)
env["PYTHONPATH"] = sys.argv[1] + os.pathsep + env["PYTHONPATH"]
subprocess.run([sys.executable, "-c", "pass"], env=env, check=True)
"""
        report = self.measure([sys.executable, "-c", code, str(self.root)], kind="control")
        guard = report["guard"]
        self.assertEqual(len(guard["installed_pids"]), 2)
        self.assertEqual(guard["pillow_guard_pids"], [guard["recorder_pid"]])
        self.assertIs(guard["pillow_guard_verified"], False)

    def test_torch_import_is_blocked(self):
        report = self.measure([sys.executable, "-c", "import torch"], kind="import")
        self.assertFalse(report["accepted"])
        self.assertEqual(report["returncode"], BLOCKED_EXIT_CODE)
        self.assertEqual(report["guard"]["violations"][0]["category"],
                         "forbidden_import")
        self.assertEqual(report["guard"]["violations"][0]["detail"], "torch")

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is installed")
    def test_local_decode_is_blocked(self):
        code = (
            "import base64, io\n"
            "from PIL import Image\n"
            f"image = Image.open(io.BytesIO(base64.b64decode({TINY_PNG_B64!r})))\n"
            "image.load()\n"
        )
        report = self.measure([sys.executable, "-c", code], kind="import")
        self.assertFalse(report["accepted"])
        self.assertEqual(report["returncode"], BLOCKED_EXIT_CODE)
        self.assertEqual(report["guard"]["violations"][0]["category"], "local_decode")

    def test_model_weight_open_is_blocked(self):
        target = self.root / "model.safetensors"
        code = "import sys; from pathlib import Path; Path(sys.argv[1]).write_bytes(b'x')"
        report = self.measure(
            [sys.executable, "-c", code, str(target)], kind="import")
        self.assertFalse(report["accepted"])
        self.assertEqual(report["guard"]["violations"][0]["category"],
                         "model_weight_open")
        self.assertEqual(report["guard"]["violations"][0]["detail"],
                         "model.safetensors")

    def test_grandchild_torch_import_still_rejects_run(self):
        script = self.root / "grandchild_client.py"
        script.write_text(GRANDCHILD_CLIENT, encoding="utf-8")
        report = self.measure(
            [sys.executable, str(script), "{inputs}", "{receipt}", "{run_id}"],
            kind="end_to_end", inputs=tiny_entries(self.root),
            receipt_path=self.root / "receipt.json")
        self.assertEqual(report["returncode"], 0)
        self.assertFalse(report["accepted"])
        self.assertTrue(any(v["category"] == "forbidden_import"
                            for v in report["guard"]["violations"]),
                        report["guard"]["violations"])
        self.assertFalse(report["end_to_end_verified"])
        self.assertFalse(any(r.startswith("receipt")
                             for r in report["rejection_reasons"]),
                         report["rejection_reasons"])

    def test_cleared_env_grandchild_is_unaccounted(self):
        script = self.root / "cleared_env_client.py"
        script.write_text(CLEARED_ENV_GRANDCHILD_CLIENT, encoding="utf-8")
        report = self.measure(
            [sys.executable, str(script)], kind="import")
        self.assertEqual(report["returncode"], 0)
        self.assertFalse(report["accepted"], report["rejection_reasons"])
        self.assertIn("guard_unaccounted_descendants",
                      report["rejection_reasons"])
        self.assertTrue(report["guard"]["unaccounted_descendant_pids"])
        self.assertFalse(report["guard"]["observed_tree_accounted"])
        self.assertIs(report["guard"]["pillow_guard_verified"], False)
        self.assertFalse(report["end_to_end_verified"])

    def test_forged_root_final_is_rejected_by_parent(self):
        self.assertEqual(GUARD_TOKEN_ENV, "WDV3_POD_CLIENT_GUARD_TOKEN")
        script = self.root / "forged_client.py"
        script.write_text(FORGED_FINAL_CLIENT, encoding="utf-8")
        report = self.measure(
            [sys.executable, str(script)], kind="import")
        self.assertEqual(report["returncode"], 3)
        self.assertIs(report["guard"]["pillow_guard_verified"], False)
        self.assertFalse(report["accepted"])
        self.assertTrue(any(
            r in ("guard_final_duplicate_root", "guard_final_mismatch",
                  "guard_evidence_sequence_gap")
            for r in report["rejection_reasons"]),
            (report["rejection_reasons"], report["guard"]))

    def test_echo_without_run_binding_is_rejected(self):
        script = self.root / "echo_client.py"
        script.write_text(ECHO_NO_RUN_CLIENT, encoding="utf-8")
        report = self.measure(
            [sys.executable, str(script), "{inputs}", "{receipt}"],
            kind="end_to_end", inputs=tiny_entries(self.root),
            receipt_path=self.root / "echo-receipt.json")
        self.assertEqual(report["returncode"], 0)
        self.assertFalse(report["accepted"])
        self.assertIn("receipt_run_id_missing", report["rejection_reasons"])
        self.assertFalse(report["end_to_end_verified"])
        self.assertFalse(
            report["end_to_end"]["client_receipt_valid_for_this_run"])

    def test_no_server_pid_is_unknown_not_excluded(self):
        report = self.measure(
            [sys.executable, "-c", "import manager.pod_client"],
            kind="import", server_pid=None)
        self.assertTrue(report["accepted"], report["rejection_reasons"])
        self.assertIsNone(report["server_pid"])
        self.assertIsNone(report["server_included"])
        self.assertEqual(report["server_inclusion_status"],
                         "unknown_no_server_pid")
        self.assertFalse(report["server_excluded_verified"])

    def test_end_to_end_without_server_pid_is_unverified(self):
        report = self.measure(
            [sys.executable, str(self.client_script), "{inputs}", "{receipt}",
             "{run_id}"],
            kind="end_to_end", inputs=tiny_entries(self.root),
            receipt_path=self.root / "noserver-receipt.json",
            server_pid=None)
        self.assertFalse(report["accepted"])
        self.assertIn("server_exclusion_unverified",
                      report["rejection_reasons"])
        self.assertFalse(report["end_to_end_verified"])
        self.assertIsNone(report["server_included"])

    def test_reserve_refusal_starts_nothing(self):
        marker = self.root / "started.txt"
        code = f"from pathlib import Path; Path({str(marker)!r}).write_text('x')"
        report = self.measure(
            [sys.executable, "-c", code], kind="import",
            reserve_mib=10_000_000, allow_reserve_refusal=True)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["low_ram"]["status"], "refused")
        self.assertFalse(report["low_ram"]["started"])
        self.assertFalse(marker.exists())

    def test_campaign_small_counts(self):
        entries = tiny_entries(self.root)
        out = self.root / "campaign"
        summary = run_campaign(
            [sys.executable, str(self.client_script), "{inputs}", "{receipt}",
             "{run_id}"],
            entries, counts=(1, 2), require_50mp=False, out_dir=out,
            poll_seconds=0.02, timeout=60, server_pid=os.getpid())
        if any(_reserve_unavailable(r) for r in summary["scenarios"].values()):
            raise unittest.SkipTest(
                "768 MiB reserve became unavailable during the campaign check")
        # accepted_all is the *measurement* verdict; the echo client calls
        # no server, so end-to-end verification remains False throughout.
        self.assertTrue(summary["accepted_all"], summary["scenarios"])
        self.assertTrue(summary["measurement_accepted_all"])
        self.assertFalse(summary["end_to_end_verified_all"])
        self.assertEqual(summary["scenarios"]["1"]["inputs"]["count"], 1)
        self.assertEqual(summary["scenarios"]["2"]["inputs"]["count"], 2)
        for name in ("1", "2"):
            report = summary["scenarios"][name]
            self.assertFalse(report["end_to_end_verified"])
            self.assertTrue((out / f"count_{name}.report.json").is_file())


class CliTests(LiveProcessBase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "audit.pod_client_memory", *args],
            cwd=REPO, timeout=180, capture_output=True, text=True)

    def test_cli_import_measure(self):
        (self.root / "input0.dat").write_bytes(b"x")
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps([entry(0, size=1, path="input0.dat")]),
                            encoding="utf-8")
        out = self.root / "report.json"
        completed = self.run_cli(
            "measure", "--kind", "import", "--inputs", str(manifest),
            "--out", str(out), "--poll-seconds", "0.02",
            "--server-pid", str(os.getpid()), "--",
            sys.executable, "-c", "import manager.pod_client")
        report = json.loads(out.read_text(encoding="utf-8"))
        if _reserve_unavailable(report):
            raise unittest.SkipTest(
                "768 MiB reserve became unavailable during the CLI check")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["kind"], "import")
        self.assertFalse(report["end_to_end_verified"])

    def test_cli_campaign_validation_launches_nothing(self):
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps([entry(0), entry(1)]), encoding="utf-8")
        out_dir = self.root / "campaign"
        completed = self.run_cli(
            "campaign", "--inputs", str(manifest), "--out-dir", str(out_dir),
            "--", sys.executable, "-c", "pass")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("exactly 100", completed.stderr)
        self.assertFalse((out_dir / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
