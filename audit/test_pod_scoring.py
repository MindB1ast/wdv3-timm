"""Invented synthetic replay rows, pins and timings only. Lightweight.

No network, no real images/data, no models: replay rows are hand-built
dicts in the upstream replay yield shape, with a dict ``general`` score
mapping exactly like pod results carry.
"""
import ast
import copy
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from Scripts.optimizer_parity import frame_signature
from audit.test_pod_metrics import (_DIMS, assignments_pin_for_rows, rows_for_frames,
                                    search_pin_for_rows)
from manager import pod_scoring as scoring
from manager.pod_metrics import digest as pod_digest
from manager.pod_scoring import (PodScoringError, ReuseReceipt, TargetBinding,
                                 score_replay_stream)
from wdv3_server.contract import PROTOCOL, Plan, digest as contract_digest
from wdv3_server.manifest import LIMITS, Original, schedule
from wdv3_server.replay_projection import (ProjectedStream, ReplayProjectionError,
                                           ReplayProjector, project_stream)


def pin(text):
    return sha256(text.encode()).hexdigest()


class PinnedReader:
    """Deferred reader carrying externally pinned terminal and receipt.

    Counts both reads; used to inject hand-built or JSON-roundtripped
    terminal/receipt pairs without touching the row stream.
    """

    def __init__(self, terminal, receipt):
        self._terminal = terminal
        self._receipt = receipt
        self.terminals = 0
        self.receipts = 0

    def expect_terminal(self):
        self.terminals += 1
        return self._terminal

    def expect_replay_receipt(self):
        self.receipts += 1
        return self._receipt


class ReceiptWrapper:
    """Delegating strict stream wrapper with a counted, rewritable receipt.

    Iteration and the terminal are passed through untouched; only
    ``expect_replay_receipt`` is wrapped (counted once, optionally
    rewritten) so a substituted receipt can be tested against an
    otherwise correct terminal.
    """

    def __init__(self, stream, mutate=None):
        self._stream = stream
        self._mutate = mutate
        self.reads = 0

    def __iter__(self):
        return iter(self._stream)

    def expect_terminal(self):
        return self._stream.expect_terminal()

    def expect_replay_receipt(self):
        self.reads += 1
        receipt = self._stream.expect_replay_receipt()
        return receipt if self._mutate is None else self._mutate(receipt)


VOCAB = b"name,category\nx,0\ny,0\nz,0\nsecret_character,4\nsafe_rating,9\n"
FRAMES = {
    "frame-0": dict(image_sha256=pin("img-0"), label_sha256=pin("x y"), group="g0", size="small"),
    "frame-1": dict(image_sha256=pin("img-1"), label_sha256=pin("y"), group="g0", size="medium"),
    "frame-2": dict(image_sha256=pin("img-2"), label_sha256=pin("x"), group="g1", size="large"),
}
LABELS = {"frame-0": {"general": ["x", "y"]}, "frame-1": {"general": ["y"]},
          "frame-2": {"general": ["x"]}}
PREDICTIONS = {"A": [["x", "z"], ["y"], []], "C": [["x", "y"], [], ["z"]]}
CALLS5 = {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"}
# Default fixture: TWO source profiles. Targets below are also A/C, but the
# adapter must not (and does not) derive one axis from the other.
SOURCE_PROFILES = ({"name": "pilot", "variant": "src-0"},
                   {"name": "pilot", "variant": "src-1"})
PRIMARY = [
    dict(wd_load=1, wd_inference=3, yolo_load=1, yolo_inference=2, sam_inference=0),
    dict(wd_load=1, wd_inference=5, yolo_load=1, yolo_inference=2, sam_inference=0),
]


def make_plan(entries, source_profiles, split_sha256, *, session_id="a" * 32,
              vocabulary_sha256=None, inputs=None, ends=None,
              profiles_sha256=None):
    return Plan(
        PROTOCOL, session_id, 1, "search", "search", split_sha256,
        tuple(entry.commitment for entry in entries) if inputs is None else inputs,
        schedule(entries) if ends is None else ends,
        contract_digest(list(source_profiles)) if profiles_sha256 is None else profiles_sha256,
        LIMITS, pin("versions"),
        sha256(VOCAB).hexdigest() if vocabulary_sha256 is None else vocabulary_sha256)


def make_result(tags):
    """Minimal frame result in the real replay shape frame_signature reads."""
    return dict(
        pixel_identity=pin("pixels"), model={"identity": {"weights": pin("weights")}},
        full_image={"general": {"x": 0.5}, "character": {}, "ratings": {}},
        merged_tags=dict(general={tag: 0.5 for tag in tags},
                         character={"secret_character": 0.4},
                         ratings={"safe_rating": 0.9}, caption="x y"),
        detectors={}, geometry={"sam": [], "yolo": []},
        settings={"sources": [], "options": {}}, decisions=[])


def make_split_dict():
    return dict(schema_version=1, source_digest=pin("source"),
                vocabulary_sha256=sha256(VOCAB).hexdigest(),
                closed_snapshot=pin("closed"),
                groups=[["g0", "search"], ["g1", "search"]])


def default_plan_sha256():
    return make_plan(make_entries(), SOURCE_PROFILES,
                     pod_digest(make_split_dict())).sha256


def make_full_rows():
    """Full verified-replay-shaped rows (pod side only, never sent up)."""
    rows = []
    entries = make_entries()
    for index, entry in enumerate(entries):
        for target, code in enumerate(("A", "C")):
            result = make_result(PREDICTIONS[code][index])
            rows.append(dict(
                index=index, ref=entry.ref, target=target, profile="pilot",
                profile_digest=pin(code), caption="x y",
                parity=frame_signature(result), result=result))
    return rows


def project_compact(full_rows, plan_sha256):
    projector = ReplayProjector(plan_sha256=plan_sha256)
    compact = [projector.feed(row) for row in full_rows]
    return compact, projector.finish()


def make_rows():
    """Compact laptop-side rows via the pod projector (default plan)."""
    compact, _terminal = project_compact(make_full_rows(), default_plan_sha256())
    return compact


def make_compact_with_terminal():
    return project_compact(make_full_rows(), default_plan_sha256())


def make_entries():
    rows = rows_for_frames(FRAMES)
    misleading_bytes = [999_999, 123, 456]  # bytes must not drive size category
    entries = []
    for row, size_bytes in zip(rows, misleading_bytes):
        width, height = _DIMS[FRAMES[row["frame_id"]]["size"]]
        entries.append(Original(row["ref"], row["image_sha256"], size_bytes,
                                "png", width, height))
    return tuple(entries)


def counting_rows(rows, flag):
    for row in rows:
        flag.append(1)
        yield row


class PodScoring(unittest.TestCase):
    WD_PIN = pin("wd")
    FILTER_PIN = pin("filter-v1")

    def setUp(self):
        self.split = make_split_dict()
        self.rows_split = rows_for_frames(FRAMES)
        self.headers = {
            "A": dict(cost_us=100, complete=True, mode="reuse_only",
                      model_calls=dict.fromkeys(CALLS5, 0),
                      measurements=dict(disk_bytes_delta=1000, duration_us=10)),
            "C": dict(cost_us=150, complete=True, mode="reuse_only",
                      model_calls=dict.fromkeys(CALLS5, 0),
                      measurements=dict(disk_bytes_delta=900)),
        }

    def make_default_plan(self, entries=None, source_profiles=None):
        return make_plan(make_entries() if entries is None else entries,
                         SOURCE_PROFILES if source_profiles is None else source_profiles,
                         pod_digest(self.split))

    def run_adapter(self, rows, spool_dir, **overrides):
        entries = overrides.get("source_entries", make_entries())
        source_profiles = overrides.get("source_profiles", SOURCE_PROFILES)
        plan = (overrides["source_plan"] if "source_plan" in overrides
                else make_plan(entries, source_profiles, pod_digest(self.split)))
        args = dict(
            manifest=self.split, manifest_sha256=pod_digest(self.split),
            vocabulary_sha256=sha256(VOCAB).hexdigest(),
            search_snapshot_sha256=search_pin_for_rows(self.rows_split),
            split_frames=self.rows_split, source_plan=plan,
            group_assignments_sha256=assignments_pin_for_rows(
                overrides.get("split_frames", self.rows_split)
                if isinstance(overrides.get("split_frames", self.rows_split),
                              (list, tuple)) else self.rows_split),
            source_entries=entries, source_profiles=source_profiles,
            targets=(TargetBinding("A", pin("A"), "pilot"),
                     TargetBinding("C", pin("C"), "pilot")),
            references=LABELS, general_vocabulary=VOCAB,
            terminal=dict(end=plan.sha256, counters=copy.deepcopy(PRIMARY)),
            replay_terminal=make_compact_with_terminal()[1],
            reuse_receipt=ReuseReceipt(True, "reuse_only",
                                       dict.fromkeys(CALLS5, 0)),
            profile_headers=copy.deepcopy(self.headers), spool_dir=spool_dir)
        args.update(overrides)
        return score_replay_stream(rows, **args)

    def assert_refused_clean(self, rows, spool_dir, **overrides):
        with self.assertRaises(PodScoringError) as failure:
            self.run_adapter(rows, spool_dir, **overrides)
        self.assertEqual(str(failure.exception),
                         "Invalid or incomplete pod scoring stream")
        self.assertEqual(list(Path(spool_dir).glob("*.values")), [])

    # -- positive path --

    def test_verified_stream_report_terminal_reuse_and_history_binding(self):
        rows, replay_terminal = make_compact_with_terminal()
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(iter(rows), tmp,
                                      replay_terminal=replay_terminal)
            spooled = {code: list(values)
                       for code, values in result["history_values"].items()}
            spool_sizes = sorted(p.stat().st_size for p in Path(tmp).glob("*.values"))
        self.assertEqual(spool_sizes, [3 * 65, 3 * 65])
        self.assertEqual(set(result), {"schema", "status", "eligible", "audience",
                                       "report", "source", "targets", "replay", "reuse",
                                       "history", "scoring_sha256", "history_values"})
        self.assertEqual(result["replay"],
                         dict(plan_sha256=result["source"]["plan_sha256"],
                              sequence_sha256=replay_terminal["sequence_sha256"],
                              rows=6, by_target={"0": 3, "1": 3}))
        self.assertNotIn("decisions", json.dumps(rows))  # compact rows only
        self.assertEqual((result["status"], result["eligible"], result["audience"]),
                         ("research_only", False, "operator"))
        report = result["report"]
        self.assertEqual(report["selected"], "A")
        a, c = report["profiles"]["A"], report["profiles"]["C"]
        self.assertEqual((a["all"]["matches"], a["all"]["emitted"], a["all"]["reference"]),
                         (2, 3, 4))
        self.assertEqual((c["all"]["matches"], c["all"]["emitted"], c["all"]["reference"]),
                         (2, 3, 4))
        # Disk deltas ride in measurements; the spool byte count is bound too.
        self.assertEqual(a["measurements"]["disk_bytes_delta"], 1000)
        self.assertEqual(a["measurements"]["history_spool_bytes"], 3 * 65)
        self.assertEqual(c["delta_vs_a"]["measurements"]["disk_bytes_delta"], -100)
        self.assertEqual(c["delta_vs_a"]["measurements"]["history_spool_bytes"], 0)
        # Primary terminal counters stay separate from the reuse declaration,
        # and count SOURCE profiles (2 here), not targets.
        self.assertEqual(result["source"]["source_profile_count"], 2)
        self.assertEqual(len(result["source"]["source_profile_digests"]), 2)
        self.assertEqual(result["source"]["terminal"]["counters"], PRIMARY)
        self.assertEqual(result["source"]["terminal"]["counters_sha256"],
                         pod_digest(dict(end=result["source"]["plan_sha256"],
                                         counters=PRIMARY)))
        self.assertEqual(result["targets"]["bindings"], [
            dict(index=0, code="A", profile_sha256=pin("A"), profile_name="pilot"),
            dict(index=1, code="C", profile_sha256=pin("C"), profile_name="pilot")])
        # Parity receipts are bound per target over the actual row dicts.
        for target, code in enumerate(("A", "C")):
            records = sorted(r["parity_commitment"]
                             for r in rows if r["target"] == target)
            seed = pod_digest(["pod-parity-commitment-v1", code, pin(code),
                               result["source"]["plan_sha256"],
                               pod_digest(self.split)])
            expected = sha256(seed.encode()
                              + "".join(records).encode()).hexdigest()
            commitment = result["history"]["profiles"][code]["parity_commitment"]
            self.assertEqual(commitment, dict(count=3, sha256=expected))
        self.assertEqual(result["reuse"]["mode"], "reuse_only")
        self.assertTrue(all(n == 0 for n in result["reuse"]["model_calls"].values()))
        self.assertTrue(all(n == 0 for n in result["reuse"]["profiles"]["C"]
                            ["model_calls"].values()))
        # History values bind run, frames and the actual aggregates.
        expected_values = {code: [pod_digest(sorted(tags)) for tags in preds]
                           for code, preds in PREDICTIONS.items()}
        for code in ("A", "C"):
            values = result["history_values"][code]
            self.assertEqual(spooled[code], expected_values[code])
            self.assertEqual(len(values), 3)
            self.assertEqual(values.spool_bytes, 3 * 65)
            hist = result["history"]["profiles"][code]
            self.assertEqual(hist["values_sha256"], values.sha256)
            self.assertEqual(hist["values_sha256"], sha256(
                "".join(v + "\n" for v in expected_values[code]).encode()).hexdigest())
            self.assertEqual(hist["output_commitment"],
                             report["profiles"][code]["output_commitment"])
            self.assertEqual(hist["tag_delta_commitment"],
                             report["profiles"][code]["tag_delta_commitment"])
        self.assertEqual(result["history"]["population"], pod_digest(self.split))
        self.assertEqual(result["history"]["result_sha256"], report["result_sha256"])
        core = {k: v for k, v in result.items()
                if k not in ("history_values", "scoring_sha256")}
        self.assertEqual(result["scoring_sha256"], pod_digest(core))
        json.dumps(core)  # operator core is JSON-serialisable; values stay out
        self.assertNotIn("agent", json.dumps(core))

    def test_reversed_sequence_refused_and_entry_bytes_not_category(self):
        # The projection sequence is strictly ordered: reversing compact
        # rows breaks the seq chain even though every row is genuine.
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(iter(list(reversed(make_rows()))), tmp)
        # Original.size is bytes (999999 / 123 / 456): categories still come
        # from pixel dimensions in the split bodies.
        from manager.pod_metrics import project_split_frames
        projected = project_split_frames(
            self.rows_split, manifest=self.split, manifest_sha256=pod_digest(self.split),
            vocabulary_sha256=sha256(VOCAB).hexdigest(),
            search_snapshot_sha256=search_pin_for_rows(self.rows_split),
            group_assignments_sha256=assignments_pin_for_rows(self.rows_split))
        self.assertEqual([f.size for f in projected], ["small", "medium", "large"])
        self.assertEqual([e.size for e in make_entries()], [999_999, 123, 456])

    # -- merged_tags.general dict validation --

    def test_general_must_be_score_dict_with_valid_keys_and_values(self):
        bad_generals = [
            ["x"], {"x": True}, {"x": "0.9"}, {"x": 1.5}, {"x": -0.1},
            {"x": float("nan")}, {"x": float("inf")}, {"x": None},
            {"unknown_tag": 0.5}, {"secret_character": 0.5}, {"safe_rating": 0.5},
            {"a b": 0.5}, {"": 0.5}, {7: 0.5},
        ]
        for general in bad_generals:
            with self.subTest(general=repr(general)):
                rows = make_rows()
                rows[0]["general"] = general
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(iter(rows), tmp)
        for label, mutate in (
                ("no_general", lambda r: r.pop("general")),
                ("general_none", lambda r: r.update(general=None)),
                ("full_result_smuggled", lambda r: r.update(result=make_result(["x"])))):
            with self.subTest(case=label):
                rows = make_rows()
                mutate(rows[0])
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(iter(rows), tmp)

    # -- terminal receipt / reuse separation, checked before the stream --

    def test_terminal_receipt_checked_before_consuming_rows(self):
        good_end = self.make_default_plan().sha256
        variants = {
            "wrong_end": dict(end=pin("other"), counters=copy.deepcopy(PRIMARY)),
            "extra_key": dict(end=good_end, counters=copy.deepcopy(PRIMARY), x=1),
            "missing_counters": dict(end=good_end),
            "short_counters": dict(end=good_end, counters=copy.deepcopy(PRIMARY[:1])),
            "missing_call": dict(end=good_end, counters=[dict(wd_load=1)] + copy.deepcopy(PRIMARY[1:])),
            "extra_call": dict(end=good_end, counters=[dict(PRIMARY[0], extra=0)] + copy.deepcopy(PRIMARY[1:])),
            "bool_counter": dict(end=good_end, counters=[dict(PRIMARY[0], wd_load=True)] + copy.deepcopy(PRIMARY[1:])),
            "float_counter": dict(end=good_end, counters=[dict(PRIMARY[0], wd_load=1.0)] + copy.deepcopy(PRIMARY[1:])),
            "negative_counter": dict(end=good_end, counters=[dict(PRIMARY[0], wd_load=-1)] + copy.deepcopy(PRIMARY[1:])),
        }
        for label, terminal in variants.items():
            with self.subTest(case=label):
                flag = []
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(counting_rows(make_rows(), flag), tmp,
                                              terminal=terminal)
                self.assertEqual(flag, [])  # stream untouched

    def test_reuse_headers_never_substituted_by_primary_counters(self):
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                counting_rows(make_rows(), flag), tmp,
                reuse_receipt=ReuseReceipt(True, "reuse_only",
                                           dict(PRIMARY[0])))  # primary as reuse
        self.assertEqual(flag, [])
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                counting_rows(make_rows(), flag), tmp,
                reuse_receipt=ReuseReceipt(True, "compute",
                                           dict.fromkeys(CALLS5, 0)))
        self.assertEqual(flag, [])
        headers = copy.deepcopy(self.headers)
        headers["C"]["model_calls"] = dict(PRIMARY[1])
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(counting_rows(make_rows(), flag), tmp,
                                      profile_headers=headers)
        self.assertEqual(flag, [])
        headers = copy.deepcopy(self.headers)
        del headers["C"]
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(counting_rows(make_rows(), flag), tmp,
                                      profile_headers=headers)
        self.assertEqual(flag, [])

    # -- row identity / profile binding / completeness --

    def test_row_identity_profile_and_coverage_rejections(self):
        def variants():
            rows = make_rows(); rows[0]["profile_digest"] = pin("wrong")
            yield "profile_digest", rows
            rows = make_rows(); rows[0]["ref"] = make_entries()[1].ref
            yield "index_ref_mismatch", rows
            rows = make_rows(); rows[0]["target"] = 2
            yield "target_range", rows
            rows = make_rows(); rows[0]["target"] = True
            yield "target_bool", rows
            rows = make_rows(); rows[0]["ref"] = "f" * 32
            yield "unknown_ref", rows
            rows = make_rows(); rows.append(copy.deepcopy(rows[0]))
            yield "duplicate_row", rows
            rows = make_rows()[:-1]
            yield "missing_row", rows
            rows = make_rows(); rows[0]["unexpected"] = 1
            yield "extra_key", rows
            rows = make_rows(); rows[0]["parity_commitment"] = "nope"
            yield "bad_parity_commitment", rows
            rows = make_rows(); rows[0]["index"] = "0"
            yield "index_type", rows

        for label, rows in variants():
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(iter(rows), tmp)

    def test_stream_failure_cleans_spool_and_hides_content(self):
        def exploding():
            rows = make_rows()
            yield rows[0]
            raise TypeError("private-boom")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PodScoringError) as failure:
                self.run_adapter(exploding(), tmp)
            self.assertNotIn("private-boom", str(failure.exception))
            self.assertEqual(list(Path(tmp).glob("*.values")), [])

    def test_bijection_and_projection_checked_before_stream(self):
        entries = make_entries()
        extra = Original("f" * 32, pin("extra"), 100, "png", 10, 10)
        wrong_image = Original(entries[0].ref, pin("wrong-image"), entries[0].size,
                               "png", 10, 10)
        dup_ref = (entries[0], entries[0], entries[2])
        for label, override in (
                ("extra_entry", dict(source_entries=entries + (extra,))),
                ("wrong_entry_image", dict(source_entries=(wrong_image,) + entries[1:])),
                ("duplicate_entry_ref", dict(source_entries=dup_ref,
                                            source_plan=self.make_default_plan(entries))),
                ("truncated_projection", dict(split_frames=self.rows_split[:2])),
                ("bad_snapshot_pin", dict(search_snapshot_sha256=pin("bogus")))):
            with self.subTest(case=label):
                flag = []
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(counting_rows(make_rows(), flag), tmp,
                                              **override)
                self.assertEqual(flag, [])
        split_extra = dict(self.split, groups=[["g0", "search"], ["g1", "search"],
                                               ["g-extra", "search"]])
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(counting_rows(make_rows(), flag), tmp,
                                      manifest=split_extra,
                                      manifest_sha256=pod_digest(split_extra))
        self.assertEqual(flag, [])  # omitted search group refuses too
        # A pre-existing spool file is never clobbered (and not cleaned up:
        # it was never this run's file).
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / f"A-{pin('A')}.values").write_bytes(b"keep")
            with self.assertRaises(PodScoringError):
                self.run_adapter(counting_rows(make_rows(), flag), tmp)
            self.assertEqual((Path(tmp) / f"A-{pin('A')}.values").read_bytes(), b"keep")
        self.assertEqual(flag, [])

    # -- pod-side projection: parity recomputed there, compact rows only --

    def test_projection_pod_side_parity_and_terminal(self):
        plan_sha = default_plan_sha256()
        full = make_full_rows()[0]
        projector = ReplayProjector(plan_sha256=plan_sha)
        compact = projector.feed(copy.deepcopy(full))
        self.assertEqual(set(compact), {"index", "ref", "target", "profile",
                                        "profile_digest", "general",
                                        "parity_commitment", "seq"})
        self.assertNotIn("decisions", json.dumps(compact))
        self.assertNotIn("result", compact)
        # general is a copy: mutating the source result cannot rewrite it.
        full["result"]["merged_tags"]["general"]["evil"] = 0.5
        self.assertNotIn("evil", compact["general"])
        terminal = projector.finish()
        self.assertEqual(terminal, dict(end=plan_sha,
                                        sequence_sha256=compact["seq"],
                                        rows=1, by_target={"0": 1}))
        with self.assertRaises(ReplayProjectionError):
            projector.finish()
        with self.assertRaises(ReplayProjectionError):
            projector.feed(copy.deepcopy(full))

        for label, row in (
                ("bare_string", dict(make_full_rows()[0], parity=pin("x"))),
                ("parity_of_other", dict(make_full_rows()[0],
                                         parity=make_full_rows()[1]["parity"])),
                ("result_changed", None)):
            with self.subTest(case=label):
                projector = ReplayProjector(plan_sha256=plan_sha)
                if row is None:
                    row = make_full_rows()[0]
                    row["result"]["merged_tags"]["general"] = {"x": 0.5}
                with self.assertRaises(ReplayProjectionError):
                    projector.feed(row)
        sink = []
        stream = project_stream(make_full_rows(), plan_sha256=plan_sha,
                                terminal_sink=sink)
        next(stream)
        self.assertEqual(sink, [])  # no terminal before exhaustion
        list(stream)
        self.assertEqual(len(sink), 1)
        self.assertEqual(sink[0]["rows"], 6)

    def test_replay_terminal_and_sequence_tampering_refused(self):
        _rows, terminal = make_compact_with_terminal()
        before = {
            "wrong_end": dict(terminal, end=pin("other")),
            "extra_key": dict(terminal, x=1),
            "rows_count": dict(terminal, rows=999),
            "by_target_missing": dict(terminal, by_target={"0": 3}),
            "by_target_count": dict(terminal, by_target={"0": 3, "1": 2}),
            "bad_seq_shape": dict(terminal, sequence_sha256="nope"),
        }
        for label, bad_terminal in before.items():
            with self.subTest(case=label):
                flag = []
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(
                        counting_rows(make_rows(), flag), tmp,
                        replay_terminal=bad_terminal)
                self.assertEqual(flag, [])
        # Final sequence mismatch is caught after the last row, pre-issue.
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                counting_rows(make_rows(), flag), tmp,
                replay_terminal=dict(terminal,
                                     sequence_sha256=pin("wrong-seq")))
        self.assertEqual(len(flag), 6)
        for label, mutate in (
                ("seq_tampered", lambda r: r.update(seq=pin("x"))),
                ("general_changed", lambda r: r.update(general={"z": 0.5})),
                ("parity_commitment_changed",
                 lambda r: r.update(parity_commitment=pin("x")))):
            with self.subTest(case=label):
                rows = make_rows()
                mutate(rows[1])
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(iter(rows), tmp)

    def test_spool_substitution_during_stream_refused(self):
        # Tamper with an already-flushed spool slot mid-stream: the digest
        # expected from rows written at scoring time (memory mirror) must
        # disagree with the file at close -- no TOCTOU acceptance.
        with tempfile.TemporaryDirectory() as tmp:
            def tampering():
                for i, row in enumerate(make_rows()):
                    yield row
                    if i == 2:
                        path = Path(tmp) / f"A-{pin('A')}.values"
                        data = bytearray(path.read_bytes())
                        data[0:64] = b"0" * 64
                        path.write_bytes(bytes(data))

            self.assert_refused_clean(tampering(), tmp)

    # -- source/target independence: one primary profile -> six targets --

    def test_single_source_profile_expands_to_six_targets(self):
        entries = make_entries()
        source_e = {"name": "pilot", "variant": "E"}
        plan = make_plan(entries, (source_e,), pod_digest(self.split))
        codes = ("A", "C", "E", "G-fast", "G", "H")
        target_dicts = {code: (dict(source_e) if code == "E"
                               else {"name": "pilot", "variant": code})
                        for code in codes}
        predictions = {
            "A": [["x", "z"], ["y"], []],
            "C": [["x", "y"], [], ["z"]],
            "E": [["x", "y"], ["y"], ["x"]],
            "G-fast": [["x"], ["y"], ["x"]],
            "G": [["x", "y", "z"], ["y"], ["x"]],
            "H": [["x", "y"], ["y"], ["x", "z"]],
        }
        costs = {"A": 100, "C": 150, "E": 120, "G-fast": 90, "G": 110, "H": 200}
        full_rows = []
        for index, entry in enumerate(entries):
            for target, code in enumerate(codes):
                result = make_result(predictions[code][index])
                full_rows.append(dict(
                    index=index, ref=entry.ref, target=target, profile="pilot",
                    profile_digest=contract_digest(target_dicts[code]),
                    caption="x y", parity=frame_signature(result), result=result))
        rows, replay_terminal = project_compact(full_rows, plan.sha256)
        self.assertNotIn("decisions", json.dumps(rows))
        headers = {code: dict(cost_us=costs[code], complete=True, mode="reuse_only",
                              model_calls=dict.fromkeys(CALLS5, 0),
                              measurements=dict(disk_bytes_delta=1000))
                   for code in codes}
        primary = [dict(wd_load=1, wd_inference=3, yolo_load=1,
                        yolo_inference=2, sam_inference=0)]
        with tempfile.TemporaryDirectory() as tmp:
            result = score_replay_stream(
                iter(rows), manifest=self.split,
                manifest_sha256=pod_digest(self.split),
                vocabulary_sha256=sha256(VOCAB).hexdigest(),
                search_snapshot_sha256=search_pin_for_rows(self.rows_split),
                group_assignments_sha256=assignments_pin_for_rows(self.rows_split),
                split_frames=self.rows_split, source_plan=plan,
                source_entries=entries, source_profiles=(source_e,),
                targets=tuple(TargetBinding(code, contract_digest(target_dicts[code]),
                                            "pilot") for code in codes),
                references=LABELS, general_vocabulary=VOCAB,
                terminal=dict(end=plan.sha256, counters=copy.deepcopy(primary)),
                replay_terminal=replay_terminal,
                reuse_receipt=ReuseReceipt(True, "reuse_only",
                                           dict.fromkeys(CALLS5, 0)),
                profile_headers=headers, spool_dir=tmp)
            spooled = {code: list(values)
                       for code, values in result["history_values"].items()}
            spool_count = len(list(Path(tmp).glob("*.values")))
        self.assertEqual(spool_count, 6)
        # One primary counter dict for the single SOURCE profile, six targets.
        self.assertEqual(result["source"]["source_profile_count"], 1)
        self.assertEqual(result["source"]["terminal"]["counters"], primary)
        bindings = result["targets"]["bindings"]
        self.assertEqual([b["code"] for b in bindings], list(codes))
        self.assertEqual([b["index"] for b in bindings], list(range(6)))
        # E's target digest equals the source digest by the caller's explicit
        # binding only; the sections stay separate and unmapped by position.
        self.assertEqual(bindings[2]["profile_sha256"],
                         result["source"]["source_profile_digests"][0])
        self.assertEqual(set(result["reuse"]["profiles"]), set(codes))
        self.assertTrue(all(n == 0 for p in result["reuse"]["profiles"].values()
                            for n in p["model_calls"].values()))
        self.assertEqual(result["report"]["selected"], "E")
        self.assertEqual(result["replay"]["rows"], 18)
        self.assertEqual(result["replay"]["by_target"],
                         {str(i): 3 for i in range(6)})
        self.assertEqual(result["replay"]["sequence_sha256"],
                         replay_terminal["sequence_sha256"])
        self.assertEqual(set(result["report"]["profiles"]), set(codes))
        for code in codes:
            self.assertEqual(spooled[code],
                             [pod_digest(sorted(tags)) for tags in predictions[code]])
            self.assertEqual(
                result["history"]["profiles"][code]["parity_commitment"]["count"], 3)

    def test_target_permutation_and_plan_substitution_refused(self):
        entries = make_entries()
        plan = self.make_default_plan(entries)
        zeros = dict.fromkeys(CALLS5, 0)
        before_stream = {
            "plan_substituted_terminal_mismatch": dict(
                source_plan=make_plan(entries, SOURCE_PROFILES,
                                      pod_digest(self.split), session_id="b" * 32),
                terminal=dict(end=plan.sha256, counters=copy.deepcopy(PRIMARY))),
            "plan_split_mismatch": dict(
                source_plan=make_plan(entries, SOURCE_PROFILES, pin("other-split"))),
            "plan_vocab_mismatch": dict(
                source_plan=make_plan(entries, SOURCE_PROFILES,
                                      pod_digest(self.split),
                                      vocabulary_sha256=pin("other-vocab"))),
            "plan_inputs_reversed": dict(
                source_plan=make_plan(
                    entries, SOURCE_PROFILES, pod_digest(self.split),
                    inputs=tuple(reversed([e.commitment for e in entries])))),
            "source_profiles_substituted": dict(
                source_plan=plan,
                source_profiles=({"name": "pilot", "variant": "evil"},
                                 SOURCE_PROFILES[1])),
            "counters_sized_like_targets": dict(
                terminal=dict(end=plan.sha256,
                              counters=copy.deepcopy(PRIMARY) * 3)),
            "counters_empty": dict(
                terminal=dict(end=plan.sha256, counters=[])),
            "duplicate_target_code": dict(
                targets=(TargetBinding("A", pin("A"), "pilot"),
                         TargetBinding("A", pin("C"), "pilot"))),
            "duplicate_target_digest": dict(
                targets=(TargetBinding("A", pin("A"), "pilot"),
                         TargetBinding("C", pin("A"), "pilot"))),
            "unknown_target_code": dict(
                targets=({"code": "Z", "profile_sha256": pin("A"),
                          "profile_name": "pilot"},
                         TargetBinding("A", pin("A"), "pilot"))),
            "empty_target_name": dict(
                targets=({"code": "A", "profile_sha256": pin("A"),
                          "profile_name": ""},)),
            "reuse_receipt_extra_key": dict(
                reuse_receipt={"complete": True, "mode": "reuse_only",
                               "model_calls": dict(zeros), "x": 1}),
        }
        for label, override in before_stream.items():
            with self.subTest(case=label):
                flag = []
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(
                        counting_rows(make_rows(), flag), tmp, **override)
                self.assertEqual(flag, [])  # refused before the stream
        # Row-level permutations against the declared bindings.
        rows = make_rows()
        for i in range(0, len(rows), 2):
            rows[i]["target"], rows[i + 1]["target"] = (
                rows[i + 1]["target"], rows[i]["target"])
        with self.subTest(case="row_targets_swapped"):
            with tempfile.TemporaryDirectory() as tmp:
                self.assert_refused_clean(iter(rows), tmp)
        with self.subTest(case="declared_targets_reversed"):
            with tempfile.TemporaryDirectory() as tmp:
                self.assert_refused_clean(
                    iter(make_rows()), tmp,
                    targets=(TargetBinding("C", pin("C"), "pilot"),
                             TargetBinding("A", pin("A"), "pilot")))
        with self.subTest(case="row_profile_name_mismatch"):
            rows = make_rows()
            rows[0]["profile"] = "other-name"
            with tempfile.TemporaryDirectory() as tmp:
                self.assert_refused_clean(iter(rows), tmp)

    def test_group_permutation_refused_before_stream(self):
        permuted = copy.deepcopy(self.rows_split)
        permuted[0]["group_key"], permuted[2]["group_key"] = (
            permuted[2]["group_key"], permuted[0]["group_key"])
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                counting_rows(make_rows(), flag), tmp,
                split_frames=permuted,
                group_assignments_sha256=assignments_pin_for_rows(self.rows_split))
        self.assertEqual(flag, [])

    def test_history_values_reverified_on_read(self):
        def tamper_flip(path):
            data = bytearray(path.read_bytes())
            data[0] = ord("0") if data[0] != ord("0") else ord("1")
            path.write_bytes(bytes(data))

        def tamper_truncate(path):
            path.write_bytes(path.read_bytes()[:100])

        def tamper_append(path):
            with path.open("ab") as stream:
                stream.write(b"x")

        def tamper_delete(path):
            path.unlink()

        for label, tamper in (("flip", tamper_flip), ("truncate", tamper_truncate),
                              ("append", tamper_append), ("delete", tamper_delete)):
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    result = self.run_adapter(iter(make_rows()), tmp)
                    values = result["history_values"]["A"]
                    self.assertEqual(list(values), list(values))  # valid, twice
                    tamper(Path(values.path))
                    yielded = []
                    with self.assertRaises(PodScoringError):
                        for value in values:
                            yielded.append(value)
                    self.assertEqual(yielded, [])  # no unverified prefix

    # -- deferred replay terminal: one pass, no list, read once at the end --

    def test_project_stream_sink_direct_to_scoring_without_list(self):
        plan = self.make_default_plan()
        sink = []
        stream = project_stream(make_full_rows(), plan_sha256=plan.sha256,
                                terminal_sink=sink)
        self.assertNotIsInstance(stream, (list, tuple))
        self.assertEqual(sink, [])  # nothing before exhaustion
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(stream, tmp, source_plan=plan,
                                      replay_terminal=sink)
            captured = list(sink)
        self.assertEqual(len(captured), 1)  # populated exactly once, after rows
        self.assertEqual(captured[0]["rows"], 6)
        self.assertEqual(result["replay"]["sequence_sha256"],
                         captured[0]["sequence_sha256"])
        self.assertEqual(result["replay"]["by_target"], {"0": 3, "1": 3})

    def test_projected_stream_typed_iterator_terminal_after_exhaustion(self):
        plan = self.make_default_plan()
        stream = ProjectedStream(make_full_rows(), plan_sha256=plan.sha256)
        with self.assertRaises(ReplayProjectionError):
            _ = stream.terminal  # unavailable before exhaustion
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(stream, tmp, source_plan=plan,
                                      replay_terminal=stream)
        terminal = stream.expect_terminal()
        self.assertEqual(terminal["rows"], 6)
        self.assertEqual(result["replay"]["sequence_sha256"],
                         terminal["sequence_sha256"])

    def test_deferred_callable_terminal_read_once_after_rows(self):
        rows, terminal = make_compact_with_terminal()
        calls, seen_at_first = [], []

        def guarded():
            for pos, row in enumerate(rows):
                if pos == 0:
                    seen_at_first.append(len(calls))
                yield row

        def reader():
            calls.append(1)
            return dict(terminal, by_target=dict(terminal["by_target"]))

        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(guarded(), tmp, replay_terminal=reader)
        self.assertEqual(seen_at_first, [0])  # not read before/during rows
        self.assertEqual(calls, [1])          # exactly once, at the end
        self.assertEqual(result["replay"]["rows"], 6)

    def test_missing_or_corrupt_deferred_terminal_refused(self):
        _rows, terminal = make_compact_with_terminal()
        plan = self.make_default_plan()

        def exploding_reader():
            raise RuntimeError("private-boom")

        cases = {
            "empty_sink": [],
            "callable_none": (lambda: None),
            "callable_raises": exploding_reader,
            "wrong_end": (lambda: dict(terminal, end=pin("other"))),
            "wrong_counts": (lambda: dict(terminal, rows=999)),
            "wrong_by_target": (lambda: dict(terminal, by_target={"0": 3})),
            "wrong_sequence": (lambda: dict(terminal,
                                            sequence_sha256=pin("wrong-seq"))),
            "premature_stream": ProjectedStream(make_full_rows(),
                                                plan_sha256=plan.sha256),
        }
        for label, bad_terminal in cases.items():
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(iter(make_rows()), tmp,
                                              replay_terminal=bad_terminal)
        # A broken row stream never reaches the deferred reader at all.
        calls = []

        def counting_reader():
            calls.append(1)
            return terminal

        def exploding_rows():
            rows = make_rows()
            yield rows[0]
            raise TypeError("private-boom")

        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(exploding_rows(), tmp,
                                      replay_terminal=counting_reader)
        self.assertEqual(calls, [])

    def test_projected_stream_failure_latches_forever(self):
        plan_sha = default_plan_sha256()

        class FlakyRows:
            """Raises once, then would happily yield valid rows forever."""

            def __init__(self, rows):
                self._rows = iter(rows)
                self.calls = 0

            def __iter__(self):
                return self

            def __next__(self):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("upstream-boom")
                return next(self._rows)

        flaky = FlakyRows(make_full_rows())
        stream = ProjectedStream(flaky, plan_sha256=plan_sha)
        with self.assertRaises(ReplayProjectionError) as failure:
            next(stream)
        self.assertNotIn("upstream-boom", str(failure.exception))
        self.assertEqual(flaky.calls, 1)
        for _ in range(2):  # latched: upstream is never polled again
            with self.assertRaises(ReplayProjectionError):
                next(stream)
        self.assertEqual(flaky.calls, 1)
        with self.assertRaises(ReplayProjectionError):
            _ = stream.terminal
        with self.assertRaises(ReplayProjectionError):
            stream.expect_terminal()

        # A feed (parity) error latches the same way.
        advanced = []
        bad = make_full_rows()[0]
        bad["parity"] = dict(make_full_rows()[1]["parity"])

        def gen():
            advanced.append(1)
            yield bad
            advanced.append(2)
            yield make_full_rows()[1]

        stream = ProjectedStream(gen(), plan_sha256=plan_sha)
        with self.assertRaises(ReplayProjectionError):
            next(stream)
        with self.assertRaises(ReplayProjectionError):
            next(stream)
        self.assertEqual(advanced, [1])
        with self.assertRaises(ReplayProjectionError):
            _ = stream.terminal

        # A finish error latches too: no retry, no terminal, no StopIteration.
        stream = ProjectedStream(iter([]), plan_sha256=plan_sha)
        finish_calls = []

        def boom_finish():
            finish_calls.append(1)
            raise RuntimeError("finish-boom")

        stream._projector.finish = boom_finish
        with self.assertRaises(ReplayProjectionError):
            next(stream)
        with self.assertRaises(ReplayProjectionError):
            next(stream)
        self.assertEqual(finish_calls, [1])
        with self.assertRaises(ReplayProjectionError):
            _ = stream.terminal

    def test_deferred_terminal_property_read_exactly_once(self):
        rows, terminal = make_compact_with_terminal()

        class CountingTerminal:
            def __init__(self, value):
                self._value = value
                self.reads = 0

            @property
            def terminal(self):
                self.reads += 1
                return self._value

        reader = CountingTerminal(terminal)
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(iter(rows), tmp, replay_terminal=reader)
        self.assertEqual(reader.reads, 1)
        self.assertEqual(result["replay"]["rows"], 6)

        class RaisingTerminal:
            def __init__(self):
                self.reads = 0

            @property
            def terminal(self):
                self.reads += 1
                raise RuntimeError("private-boom")

        raiser = RaisingTerminal()
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(iter(make_rows()), tmp,
                                      replay_terminal=raiser)
        self.assertEqual(raiser.reads, 1)  # never re-read after the failure

    # -- strict mode: expected_replay_facts and the verified replay receipt --

    def strict_result(self, tags):
        result = make_result(tags)
        result["model"] = {"identity": {"files": {"weights": self.WD_PIN}}}
        return result

    def strict_full_rows(self):
        rows = []
        entries = make_entries()
        for index, entry in enumerate(entries):
            for target, code in enumerate(("A", "C")):
                result = self.strict_result(PREDICTIONS[code][index])
                rows.append(dict(
                    index=index, ref=entry.ref, target=target, profile="pilot",
                    profile_digest=pin(code), caption="x y",
                    parity=frame_signature(result), result=result,
                    weights_sha256={"wd": self.WD_PIN, "detectors": {}},
                    filter_version=self.FILTER_PIN, model_calls=0))
        return rows

    def strict_facts(self):
        return {"filter_version": self.FILTER_PIN,
                "targets": ({"profile_sha256": pin("A"), "profile_name": "pilot",
                             "weights": {"wd": self.WD_PIN, "detectors": {}}},
                            {"profile_sha256": pin("C"), "profile_name": "pilot",
                             "weights": {"wd": self.WD_PIN, "detectors": {}}})}

    def strict_stream(self, rows=None, *, refs=None):
        rows = self.strict_full_rows() if rows is None else rows
        return ProjectedStream(
            iter(rows), plan_sha256=default_plan_sha256(),
            expected_replay_facts=self.strict_facts(),
            expected_refs=[e.ref for e in make_entries()] if refs is None
            else refs)

    def test_strict_mode_binds_verified_replay_receipt(self):
        wrapper = ReceiptWrapper(self.strict_stream())
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(
                counting_rows(wrapper, []), tmp, replay_terminal=wrapper,
                expected_replay_facts=self.strict_facts())
        receipt = result["replay_receipt"]
        self.assertEqual(set(receipt), {
            "plan_sha256", "sequence_sha256", "rows", "filter_version",
            "targets", "by_target", "model_calls", "refs_sha256",
            "receipt_sha256"})
        self.assertEqual(receipt["plan_sha256"], result["source"]["plan_sha256"])
        self.assertEqual(receipt["filter_version"], self.FILTER_PIN)
        self.assertIs(type(receipt["model_calls"]), int)
        self.assertEqual(receipt["model_calls"], 0)
        self.assertEqual(receipt["rows"], 6)
        self.assertEqual(receipt["by_target"], {"0": 3, "1": 3})
        self.assertEqual(receipt["refs_sha256"],
                         pod_digest([e.ref for e in make_entries()]))
        self.assertEqual(receipt["targets"], (
            {"profile_sha256": pin("A"), "profile_name": "pilot",
             "weights_sha256": {"wd": self.WD_PIN, "detectors": {}}},
            {"profile_sha256": pin("C"), "profile_name": "pilot",
             "weights_sha256": {"wd": self.WD_PIN, "detectors": {}}}))
        self.assertEqual(receipt["receipt_sha256"],
                         pod_digest({k: v for k, v in receipt.items()
                                     if k != "receipt_sha256"}))
        core = {k: v for k, v in result.items()
                if k not in ("history_values", "scoring_sha256")}
        self.assertEqual(result["scoring_sha256"], pod_digest(core))
        self.assertEqual(wrapper.reads, 1)  # exactly one receipt read
        with tempfile.TemporaryDirectory() as tmp:
            legacy = self.run_adapter(iter(make_rows()), tmp)
        self.assertNotIn("replay_receipt", legacy)  # legacy keeps its shape

    def test_strict_refuses_substituted_receipt_with_correct_terminal(self):
        def tamper(mutate):
            wrapper = ReceiptWrapper(self.strict_stream(), mutate)
            flag = []
            with tempfile.TemporaryDirectory() as tmp:
                self.assert_refused_clean(
                    counting_rows(wrapper, flag), tmp, replay_terminal=wrapper,
                    expected_replay_facts=self.strict_facts())
            self.assertEqual(flag, [1] * 6)  # full stream first, then refusal
            self.assertEqual(wrapper.reads, 1)

        first = lambda r: dict(r, targets=(
            dict(r["targets"][0]), r["targets"][1]))
        for label, mutate in {
            "model_calls_bool": lambda r: dict(r, model_calls=True),
            "model_calls_float": lambda r: dict(r, model_calls=0.0),
            "model_calls_one": lambda r: dict(r, model_calls=1),
            "refs_wrong": lambda r: dict(r, refs_sha256=pin("other")),
            "signature_wrong": lambda r: dict(r, receipt_sha256=pin("other")),
            "filter_wrong": lambda r: dict(r, filter_version=pin("other")),
            "plan_wrong": lambda r: dict(r, plan_sha256=pin("other")),
            "rows_wrong": lambda r: dict(r, rows=999),
            "sequence_wrong": lambda r: dict(r, sequence_sha256=pin("other")),
            "by_target_wrong": lambda r: dict(r, by_target={"0": 3, "1": 2}),
            "target_digest": lambda r: dict(r, targets=(
                dict(r["targets"][0], profile_sha256=pin("evil")),
                r["targets"][1])),
            "target_name": lambda r: dict(r, targets=(
                dict(r["targets"][0], profile_name="other"),
                r["targets"][1])),
            "weights_wd": lambda r: dict(r, targets=(
                dict(r["targets"][0],
                     weights_sha256={"wd": pin("evil"), "detectors": {}}),
                r["targets"][1])),
            "weights_detectors": lambda r: dict(r, targets=(
                dict(r["targets"][0], weights_sha256={
                    "wd": self.WD_PIN, "detectors": {"person": pin("p")}}),
                r["targets"][1])),
            "missing_target": lambda r: dict(r, targets=(first(r)["targets"][0],)),
            "extra_key": lambda r: {**r, "x": 1},
            "missing_field": lambda r: {k: v for k, v in r.items()
                                        if k != "refs_sha256"},
        }.items():
            with self.subTest(case=label):
                tamper(mutate)

    def test_strict_facts_must_bind_declared_targets_before_stream(self):
        base = self.strict_facts()
        variants = {
            "digest_swapped": dict(base, targets=(
                {"profile_sha256": pin("C"), "profile_name": "pilot",
                 "weights": {"wd": self.WD_PIN, "detectors": {}}},
                {"profile_sha256": pin("A"), "profile_name": "pilot",
                 "weights": {"wd": self.WD_PIN, "detectors": {}}})),
            "name_changed": dict(base, targets=(
                {"profile_sha256": pin("A"), "profile_name": "other",
                 "weights": {"wd": self.WD_PIN, "detectors": {}}},
                base["targets"][1])),
            "missing_target": dict(base, targets=(base["targets"][0],)),
            "extra_target": dict(base, targets=base["targets"] + (
                {"profile_sha256": pin("E"), "profile_name": "pilot",
                 "weights": {"wd": self.WD_PIN, "detectors": {}}},)),
            "filter_not_pin": dict(base, filter_version="filter-v1"),
            "filter_missing": {k: v for k, v in base.items()
                               if k != "filter_version"},
            "weights_extra_key": dict(base, targets=(
                {"profile_sha256": pin("A"), "profile_name": "pilot",
                 "weights": {"wd": self.WD_PIN, "detectors": {}, "x": 1}},
                base["targets"][1])),
            "detector_pin_not_hex": dict(base, targets=(
                {"profile_sha256": pin("A"), "profile_name": "pilot",
                 "weights": {"wd": self.WD_PIN,
                             "detectors": {"person": "nope"}}},
                base["targets"][1])),
            "weights_missing_key": dict(base, targets=(
                {"profile_sha256": pin("A"), "profile_name": "pilot",
                 "weights": {"wd": self.WD_PIN}},
                base["targets"][1])),
        }
        for label, bad_facts in variants.items():
            with self.subTest(case=label):
                flag = []
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(
                        counting_rows(self.strict_stream(), flag), tmp,
                        replay_terminal=self.strict_stream(),
                        expected_replay_facts=bad_facts)
                self.assertEqual(flag, [])  # frozen facts refuse pre-stream

    def test_strict_refuses_legacy_terminal_forms_and_legacy_stream(self):
        _rows, terminal = make_compact_with_terminal()
        for label, bad_terminal in {
                "pre_pinned_mapping": terminal,
                "sink_list": [],
                "plain_callable": (lambda: terminal),
        }.items():
            with self.subTest(case=label):
                flag = []
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(
                        counting_rows(self.strict_stream(), flag), tmp,
                        replay_terminal=bad_terminal,
                        expected_replay_facts=self.strict_facts())
                self.assertEqual(flag, [])
        # A legacy stream projects fine but never yields a receipt:
        # strict consumes the whole stream and refuses at read time.
        plan = self.make_default_plan()
        legacy = ProjectedStream(make_full_rows(), plan_sha256=plan.sha256)
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                counting_rows(legacy, flag), tmp, replay_terminal=legacy,
                expected_replay_facts=self.strict_facts())
        self.assertEqual(flag, [1] * len(make_rows()))

    def test_strict_truncated_or_legacy_row_stream_refused(self):
        truncated = self.strict_stream(rows=self.strict_full_rows()[:-1])
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                counting_rows(truncated, flag), tmp, replay_terminal=truncated,
                expected_replay_facts=self.strict_facts())
        self.assertEqual(flag, [1] * 5)  # every row consumed, then refused
        legacy_rows = ProjectedStream(
            iter(make_full_rows()), plan_sha256=default_plan_sha256(),
            expected_replay_facts=self.strict_facts(),
            expected_refs=[e.ref for e in make_entries()])
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                legacy_rows, tmp, replay_terminal=legacy_rows,
                expected_replay_facts=self.strict_facts())

    def test_strict_frame_major_refuses_consistently_resigned_permutation(self):
        # A target-major stream whose seq chain, terminal and receipt are
        # all validly recomputed over the permuted order must still
        # refuse: strict pins divmod(position, total_targets) per row
        # before accepting, independent of consistent digests.
        facts = self.strict_facts()
        plan_sha = default_plan_sha256()
        full = self.strict_full_rows()
        target_major = [row for target in (0, 1)
                        for row in full if row["target"] == target]
        projector = ReplayProjector(plan_sha256=plan_sha)
        compact = [projector.feed({k: row[k] for k in (
            "index", "ref", "target", "profile", "profile_digest",
            "caption", "parity", "result")}) for row in target_major]
        terminal = projector.finish()  # validly recomputed for this order
        receipt = {
            "plan_sha256": plan_sha,
            "sequence_sha256": terminal["sequence_sha256"],
            "rows": terminal["rows"],
            "filter_version": self.FILTER_PIN,
            "targets": ({"profile_sha256": pin("A"), "profile_name": "pilot",
                         "weights_sha256": {"wd": self.WD_PIN,
                                            "detectors": {}}},
                        {"profile_sha256": pin("C"), "profile_name": "pilot",
                         "weights_sha256": {"wd": self.WD_PIN,
                                            "detectors": {}}}),
            "by_target": dict(terminal["by_target"]),
            "model_calls": 0,
            "refs_sha256": pod_digest([e.ref for e in make_entries()]),
        }
        receipt["receipt_sha256"] = pod_digest(receipt)
        reader = PinnedReader(terminal, receipt)
        flag = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_refused_clean(
                counting_rows(iter(compact), flag), tmp,
                source_plan=self.make_default_plan(), replay_terminal=reader,
                expected_replay_facts=facts)
        self.assertEqual(flag, [1, 1])  # refused at the second permuted row
        self.assertEqual((reader.terminals, reader.receipts), (0, 0))

    def test_strict_resigned_receipt_content_substitution_refused(self):
        # Re-signing a substituted receipt (receipt_sha256 recomputed over
        # the tampered fields) cannot smuggle content: every field is
        # compared against independent expectations.
        def resigned(mutate):
            def wrap(receipt):
                bad = mutate(dict(receipt))
                base = {k: v for k, v in bad.items() if k != "receipt_sha256"}
                bad["receipt_sha256"] = pod_digest(base)
                return bad
            return ReceiptWrapper(self.strict_stream(), wrap)

        first = lambda r: dict(r, targets=(dict(r["targets"][0]),
                                           r["targets"][1]))
        for label, mutate in {
            "model_calls_one": lambda r: dict(r, model_calls=1),
            "refs_recomputed": lambda r: dict(r, refs_sha256=pin("other")),
            "filter_recomputed": lambda r: dict(r, filter_version=pin("fv2")),
            "weights_wd": lambda r: dict(r, targets=(
                dict(r["targets"][0],
                     weights_sha256={"wd": pin("evil"), "detectors": {}}),
                r["targets"][1])),
            "target_digest": lambda r: dict(r, targets=(
                dict(r["targets"][0], profile_sha256=pin("evil")),
                r["targets"][1])),
            "target_name": lambda r: dict(r, targets=(
                dict(r["targets"][0], profile_name="other"),
                r["targets"][1])),
            "rows": lambda r: dict(r, rows=999),
            "by_target": lambda r: dict(r, by_target={"0": 2, "1": 4}),
            "plan": lambda r: dict(r, plan_sha256=pin("other")),
            "sequence": lambda r: dict(r, sequence_sha256=pin("other")),
        }.items():
            with self.subTest(case=label):
                wrapper = resigned(mutate)
                flag = []
                with tempfile.TemporaryDirectory() as tmp:
                    self.assert_refused_clean(
                        counting_rows(wrapper, flag), tmp,
                        replay_terminal=wrapper,
                        expected_replay_facts=self.strict_facts())
                self.assertEqual(flag, [1] * 6)  # full stream, then refusal
                self.assertEqual(wrapper.reads, 1)
        # The honest receipt still verifies (control).
        wrapper = ReceiptWrapper(self.strict_stream(), first)
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(
                counting_rows(wrapper, []), tmp, replay_terminal=wrapper,
                expected_replay_facts=self.strict_facts())
        self.assertEqual(wrapper.reads, 1)
        self.assertIn("replay_receipt", result)

    def test_strict_json_roundtrip_terminal_receipt_and_core(self):
        probe = self.strict_stream()
        compact = list(probe)  # exhaust a probe copy for the real pair
        terminal = json.loads(json.dumps(probe.expect_terminal()))
        receipt = json.loads(json.dumps(probe.expect_replay_receipt()))
        self.assertIsInstance(receipt["targets"], list)  # json shape
        reader = PinnedReader(terminal, receipt)
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(
                iter(compact), tmp, replay_terminal=reader,
                expected_replay_facts=self.strict_facts())
        self.assertEqual((reader.terminals, reader.receipts), (1, 1))
        # The frozen copy holds tuples; the roundtripped receipt holds
        # lists -- canonically identical, so digests must agree exactly.
        self.assertEqual(pod_digest(result["replay_receipt"]),
                         pod_digest(receipt))
        self.assertEqual(result["replay_receipt"]["receipt_sha256"],
                         receipt["receipt_sha256"])
        core = {k: v for k, v in result.items()
                if k not in ("history_values", "scoring_sha256")}
        reloaded = json.loads(json.dumps(core))
        self.assertEqual(result["scoring_sha256"], pod_digest(reloaded))
        self.assertEqual(json.loads(json.dumps(
            result["replay_receipt"]))["receipt_sha256"],
            result["replay_receipt"]["receipt_sha256"])

    def test_strict_facts_frozen_against_midstream_mutation(self):
        facts = self.strict_facts()
        facts["targets"] = list(facts["targets"])
        facts["targets"][0]["weights"]["detectors"] = {}
        mutated = []

        def mutating(rows_source):
            for position, row in enumerate(rows_source):
                yield row
                if position == 0 and not mutated:
                    mutated.append(1)
                    facts["filter_version"] = pin("evil")
                    facts["targets"][0]["profile_sha256"] = pin("evil")
                    facts["targets"][0]["profile_name"] = "evil"
                    facts["targets"][0]["weights"]["wd"] = pin("evil")
                    facts["targets"][0]["weights"]["detectors"]["p"] = pin("evil")

        stream = self.strict_stream()
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_adapter(mutating(stream), tmp,
                                      replay_terminal=stream,
                                      expected_replay_facts=facts)
        receipt = result["replay_receipt"]
        # The frozen copy, not the mutated caller dict, bound the verdict.
        self.assertEqual(receipt["filter_version"], self.FILTER_PIN)
        self.assertEqual(receipt["targets"][0]["profile_sha256"], pin("A"))
        self.assertEqual(receipt["targets"][0]["profile_name"], "pilot")
        self.assertEqual(receipt["targets"][0]["weights_sha256"],
                         {"wd": self.WD_PIN, "detectors": {}})

    def test_one_stuck_spool_never_blocks_the_others(self):
        real_unlink = Path.unlink

        def picky(self, missing_ok=False):
            if self.name.startswith("A-"):
                raise OSError(13, "permission denied")
            return real_unlink(self, missing_ok=missing_ok)

        def failing():
            rows = make_rows()
            yield rows[0]
            raise TypeError("private-boom")

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Path, "unlink", picky):
                with self.assertRaises(PodScoringError) as failure:
                    self.run_adapter(failing(), tmp)
            self.assertEqual(str(failure.exception),
                             "Invalid or incomplete pod scoring stream")
            self.assertNotIn(tmp, str(failure.exception))  # no path leak
            self.assertNotIn(".values", str(failure.exception))
            # The cleanup failure is visible to the caller on the raised
            # error, like pod_scoring_history attaches it.
            self.assertIs(failure.exception.spool_cleanup_failed, True)
            stuck = list(Path(tmp).glob("A-*.values"))
            removed = list(Path(tmp).glob("C-*.values"))
            self.assertEqual(len(stuck), 1)   # deletion refused for one
            self.assertEqual(len(removed), 0)  # the other was still removed
            stuck[0].unlink()  # test cleanup only

    def test_success_close_failure_refused_impersonal(self):
        events = []

        class StickyHandle:
            """Spool write handle whose first close reports an error
            after the data reached the disk."""

            def __init__(self, handle):
                self._handle = handle

            def __getattr__(self, name):
                return getattr(self._handle, name)

            def close(self):
                events.append("close")
                result = self._handle.close()
                if events.count("close") == 1:
                    raise OSError(28, "no space")
                return result

        real_open = Path.open

        def sticky_open(path, mode="r", *args, **kwargs):
            handle = real_open(path, mode, *args, **kwargs)
            if "+" in mode:  # spool create handles (w+b/x+b)
                return StickyHandle(handle)
            return handle

        stream = self.strict_stream()
        with patch.object(Path, "open", sticky_open), \
                tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PodScoringError) as failure:
                self.run_adapter(stream, tmp, replay_terminal=stream,
                                 expected_replay_facts=self.strict_facts())
            # Impersonal classification, no paths; every spool was still
            # attempted (two closes in close_all -- the first reported the
            # storage error, the second still ran -- and two more in
            # discard) and the files were still removed.
            self.assertEqual(str(failure.exception), "spool cleanup failed")
            self.assertNotIn(tmp, str(failure.exception))
            self.assertNotIn(".values", str(failure.exception))
            self.assertEqual(events, ["close", "close", "close", "close"])
            self.assertEqual(list(Path(tmp).glob("*.values")), [])

    def test_close_failure_plus_read_failure_keeps_cleanup_flag(self):
        closes = []
        reads = []

        class StickyHandle:
            """Spool write handle whose first close reports an error
            after the data reached the disk."""

            def __init__(self, handle):
                self._handle = handle

            def __getattr__(self, name):
                return getattr(self._handle, name)

            def close(self):
                closes.append(1)
                result = self._handle.close()
                if len(closes) == 1:
                    raise OSError(28, "no space")
                return result

        real_open = Path.open

        def failing_open(path, mode="r", *args, **kwargs):
            if "+" in mode:
                return StickyHandle(real_open(path, mode, *args, **kwargs))
            if mode == "rb" and not reads:
                reads.append(1)
                raise OSError(30, "read error")  # re-read/refuse after close
            return real_open(path, mode, *args, **kwargs)

        stream = self.strict_stream()
        with patch.object(Path, "open", failing_open), \
                tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PodScoringError) as failure:
                self.run_adapter(stream, tmp, replay_terminal=stream,
                                 expected_replay_facts=self.strict_facts())
            # The re-read refusal stays primary; the close_all failure is
            # still visible on the raised error, with no paths anywhere.
            self.assertEqual(str(failure.exception),
                             "Invalid or incomplete pod scoring stream")
            self.assertIs(failure.exception.spool_cleanup_failed, True)
            self.assertNotIn(tmp, str(failure.exception))
            self.assertNotIn(".values", str(failure.exception))
            # Both spools attempted in close_all and again in discard.
            self.assertEqual(len(closes), 4)
            self.assertEqual(list(Path(tmp).glob("*.values")), [])

    def test_spool_create_is_exclusive_never_truncates_foreign_file(self):
        # Direct unit: a file already at the spool path refuses creation,
        # its bytes survive, and the foreign path is not registered.
        with tempfile.TemporaryDirectory() as tmp:
            foreign = Path(tmp) / f"A-{pin('A')}.values"
            foreign.write_bytes(b"keep")
            spools = scoring._Spools()
            with self.assertRaises(PodScoringError):
                spools.create(foreign, "A")
            self.assertEqual(foreign.read_bytes(), b"keep")
            self.assertEqual(spools.records, [])
            self.assertFalse(spools.cleanup_failed)
        # The race itself: a file hidden from the pre-check (as if it
        # appeared between the check and the open) must not be truncated.
        with tempfile.TemporaryDirectory() as tmp:
            foreign = Path(tmp) / f"C-{pin('C')}.values"
            foreign.write_bytes(b"keep")
            with patch.object(Path, "is_symlink", lambda self: False):
                spools = scoring._Spools()
                with self.assertRaises(PodScoringError):
                    spools.create(foreign, "C")
            self.assertEqual(foreign.read_bytes(), b"keep")
            self.assertEqual(spools.records, [])
        # A pre-existing file in the full run also refuses cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / f"A-{pin('A')}.values").write_bytes(b"keep")
            with self.assertRaises(PodScoringError) as failure:
                self.run_adapter(iter(make_rows()), tmp)
            self.assertEqual(
                (Path(tmp) / f"A-{pin('A')}.values").read_bytes(), b"keep")
            self.assertEqual(str(failure.exception),
                             "Invalid or incomplete pod scoring stream")
            self.assertFalse(hasattr(failure.exception, "spool_cleanup_failed")
                             and failure.exception.spool_cleanup_failed)

    def test_cancellation_cleans_spools_without_path_leak(self):
        import asyncio

        real_unlink = Path.unlink

        def picky(self, missing_ok=False):
            if self.name.startswith("C-"):
                raise OSError(13, "permission denied")
            return real_unlink(self, missing_ok=missing_ok)

        def cancelled():
            rows = make_rows()
            yield rows[0]
            raise asyncio.CancelledError()

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Path, "unlink", picky):
                with self.assertRaises(asyncio.CancelledError) as caught:
                    self.run_adapter(cancelled(), tmp)
            # The original cancellation propagates untouched in type and
            # message, with only the impersonal cleanup note attached.
            self.assertIs(caught.exception.spool_cleanup_failed, True)
            self.assertNotIn(tmp, str(caught.exception))
            self.assertEqual(list(Path(tmp).glob("A-*.values")), [])
            stuck = list(Path(tmp).glob("C-*.values"))
            self.assertEqual(len(stuck), 1)
            stuck[0].unlink()  # test cleanup only
        # KeyboardInterrupt (BaseException) behaves the same way.
        def interrupted():
            rows = make_rows()
            yield rows[0]
            raise KeyboardInterrupt()

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyboardInterrupt) as caught:
                self.run_adapter(interrupted(), tmp)
            self.assertNotIn(tmp, str(caught.exception))
            self.assertEqual(list(Path(tmp).glob("*.values")), [])

    # -- boundary: no local inference/replay/decode, no disclosure path --

    def test_adapter_imports_no_inference_replay_or_disclosure_stack(self):
        source = Path(scoring.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        for module in imported:
            self.assertNotIn("torch", module)
            self.assertNotIn("PIL", module)
            self.assertNotIn("replay", module)
            self.assertNotIn("disclosure", module)
            self.assertNotIn("archive_check", module)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for forbidden in ("apply_filters", "disclose", "project", "frame_signature"):
            self.assertNotIn(forbidden, names)
            self.assertNotIn(forbidden, attrs)
        self.assertNotIn("frame_signature", source)
        self.assertNotIn("decisions", source)
        self.assertNotIn("optimizer_parity", source)
        self.assertFalse(hasattr(scoring, "disclose"))
        self.assertFalse(hasattr(scoring, "project"))
        self.assertFalse(hasattr(scoring, "replay"))


if __name__ == "__main__":
    unittest.main()
