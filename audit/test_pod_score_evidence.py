"""Temporary sealed synthetic campaign; real compact replay, scoring and journal."""
import copy
import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from Scripts.optimizer_parity import frame_signature
from audit import pod_score_evidence as evidence
from audit import test_pod_scoring_history as history
from audit.test_pod_disclosures import frames as synthetic_frames
from manager.pod_disclosure_registry import PodDisclosureRegistry
from manager.pod_disclosures import CandidateProfile, PodDisclosureJournal
from manager.pod_metrics import StreamingScorer, _canonical, digest


class ScoreEvidence(unittest.TestCase):
    def setUp(self):
        self.memory = self.enterContext(patch.object(evidence.LowRamMonitor, "preflight"))
        self.memory.return_value = {"available_bytes": 4 << 30}
        fixture = history.PodScoringHistory()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.world = w = fixture.make_world()
        p = w.projection
        self.path = w.tmp / "private.jsonl"
        self.headers = fixture._score_kwargs(None, None, None)["profile_headers"]
        self.headers["A"]["measurements"] = dict(
            duration_us=17, ram_bytes=800, traffic_bytes=0, cost_microrub=21)
        self.headers["C"]["measurements"] = dict(duration_us=9, vram_bytes=1024)
        with tempfile.TemporaryDirectory() as spool:
            summary = fixture.call(w, rows=self.stream(), spool_dir=spool,
                                   profile_headers=self.headers)
        receipt = summary["registry_receipt"]
        self.pins = evidence.OperatorPins(digest(summary), summary["head_after"],
                                          receipt["seq"], receipt["head_sha256"])
        self.context = dict(
            projection=p, summary=summary, pins=self.pins, journal_root=w.journal_root,
            registry=PodDisclosureRegistry(fixture.catalog_new),
            references=lambda key: [fixture.label_texts[key]],
            general_vocabulary=history.VOCAB_CSV)

    def stream(self):
        p = self.world.projection
        rows = self.fixture.strict_full_rows(p)
        for row in rows:
            if row["target"] == 1:
                result = row["result"]
                result["full_image"]["general"]["y"] = 0.8
                result["merged_tags"]["general"] = {"y": 0.8}
                row["caption"] = "y"
                row["parity"] = frame_signature(result)
        return self.fixture.strict_stream(p, full=rows)

    def save(self, rows=None, headers=None):
        evidence.save_evidence(self.path, self.stream() if rows is None else rows,
                               profile_headers=self.headers if headers is None else headers,
                               **self.context)

    def refused(self, **overrides):
        with self.assertRaises(evidence.EvidenceError) as failure:
            next(evidence.read_evidence(self.path, **(self.context | overrides)))
        self.assertEqual(str(failure.exception), "Operator score evidence unavailable")

    def registry_bytes(self, pins):
        with self.fixture.catalog_new.open() as db:
            db.execute("BEGIN")
            return evidence._registry_bytes(db, pins)

    def another_campaign(self):
        w = self.world
        PodDisclosureJournal.initialize(
            w.tmp / "unrelated", split="search", population=digest("unrelated"),
            frames=synthetic_frames(512, prefix="unrelated"), registry=w.registry,
            expected_registry_head=w.registry.head())
        head = w.registry.head()
        return replace(self.pins, registry_seq=head["seq"], registry_head=head["head_sha256"])

    def test_global_registry_budget_and_stale_head_before_any_registry_replay(self):
        self.save()
        before = self.registry_bytes(self.pins)
        updated = self.another_campaign()
        after = self.registry_bytes(updated)
        self.assertGreater(after - before, 512 * 512)
        work = evidence._working_bytes(self.world.projection, self.context["summary"],
                                       history.VOCAB_CSV)
        with patch.object(PodDisclosureRegistry, "_verified_inner") as verify, \
                patch.object(evidence, "StreamingScorer") as scoring:
            self.refused()
            self.memory.return_value = dict(available_bytes=(768 << 20) + work + after - 1)
            self.refused(pins=updated)
            self.context["pins"] = updated
            with self.assertRaises(evidence.EvidenceError):
                self.save(iter(()))
            verify.assert_not_called()
            scoring.assert_not_called()
        self.memory.return_value = dict(available_bytes=(768 << 20) + work + after)
        self.assertEqual(sum(1 for _ in evidence.read_evidence(self.path, **self.context)),
                         len(self.world.projection.source_entries) + 1)

    def test_registry_growth_during_scoring_refuses_before_global_verification(self):
        self.save()
        advanced = []

        def references(key):
            if not advanced:
                advanced.append(self.another_campaign())
            return [self.fixture.label_texts[key]]

        with patch.object(self.context["registry"], "_verified") as verify:
            self.refused(references=references)
            self.assertTrue(advanced)
            verify.assert_not_called()

    def test_append_during_verified_snapshot_cannot_issue_stale_evidence(self):
        self.save()
        registry = self.context["registry"]
        verify = registry._verified
        observed = []

        def append_then_verify(db):
            newer = self.another_campaign()  # independent WAL writer
            verified = verify(db)
            observed.append((newer.registry_seq, verified["seq"]))
            return verified

        with patch.object(registry, "_verified", side_effect=append_then_verify):
            self.refused()
        self.assertEqual(len(observed), 1)
        self.assertGreater(observed[0][0], self.pins.registry_seq)
        self.assertEqual(observed[0][1], self.pins.registry_seq)

    def test_oversized_registry_body_rejected_by_sql_without_decoding(self):
        self.save()
        with self.fixture.catalog_new.open(True) as db:
            db.execute("UPDATE pod_disclosure_registry_entries SET body=? WHERE seq=1",
                       (" " * 65537,))
        with patch.object(PodDisclosureRegistry, "_verified_inner") as verify:
            self.refused()
            verify.assert_not_called()

    def test_admission_before_copy_scoring_or_consumption(self):
        p = self.world.projection
        work = evidence._working_bytes(p, self.context["summary"], history.VOCAB_CSV)
        threshold = (768 << 20) + work + self.registry_bytes(self.pins)
        consumed = []

        def replay():
            consumed.append(True)
            yield from self.stream()

        with patch.object(evidence, "projection_digest") as hashing, \
                patch.object(evidence, "StreamingScorer") as scorer, \
                patch.object(tempfile, "TemporaryDirectory") as staging:
            for available in (threshold - 1, None, True, 768 << 20):
                self.memory.return_value = dict(available_bytes=available)
                with self.assertRaises(evidence.EvidenceError):
                    self.save(replay())
            hashing.assert_not_called()
            scorer.assert_not_called()
            staging.assert_not_called()
        self.assertFalse(consumed)
        self.assertFalse(self.path.exists())
        self.memory.return_value = dict(available_bytes=threshold)
        self.save()
        self.memory.return_value = dict(available_bytes=threshold - 1)
        with patch.object(tempfile, "TemporaryFile") as snapshot:
            self.refused()
            snapshot.assert_not_called()
        self.memory.side_effect = [dict(available_bytes=threshold)] * 2 + [
            dict(available_bytes=(768 << 20) + work - 1)]
        with patch.object(evidence, "StreamingScorer") as scorer:
            self.refused()
            scorer.assert_not_called()
        self.memory.side_effect = RuntimeError("private telemetry failure")
        self.refused()

    def test_estimate_scales_with_profiles_frames_split_and_nested_projection(self):
        p = self.world.projection

        def estimate(**changes):
            return evidence._working_bytes(replace(p, **changes), self.context["summary"],
                                           history.VOCAB_CSV)

        base = estimate()
        n = len(p.source_entries)
        wider = estimate(approved_targets=p.approved_targets * 2,
                         approved_profiles=p.approved_profiles * 2)
        self.assertGreaterEqual(wider - base, n * len(p.approved_targets) * (2 * 65 + 65))
        self.assertGreater(estimate(split_frames=p.split_frames * 2), base)
        self.assertGreater(estimate(manifest=dict(p.manifest, extra="a" * 4096)), base)
        smaller = estimate(source_entries=p.source_entries[:1],
                           source_plan=replace(p.source_plan, inputs=p.source_plan.inputs[:1],
                                               ends=(1,)),
                           expected_refs=p.expected_refs[:1])
        self.assertLess(smaller, base)

    def test_oversized_inputs_refused_before_hash_or_scorer(self):
        p = self.world.projection
        with patch.object(evidence, "projection_digest") as hashing, \
                patch.object(evidence, "StreamingScorer") as scorer:
            for invalid in (
                    replace(p, source_entries=(p.source_entries[0],) * 4097),
                    replace(p, split_frames=(p.split_frames[0],) * 8193),
                    replace(p, manifest=dict(p.manifest, extra="x" * 65537)),
                    replace(p, manifest=dict(p.manifest, extra=["x" * 65536] * 200))):
                with self.assertRaises(evidence.EvidenceError):
                    evidence.save_evidence(self.path, iter(()), profile_headers=self.headers,
                                           **(self.context | {"projection": invalid}))
            hashing.assert_not_called()
            scorer.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_new_profile_suppressed_by_support_not_previously_released(self):
        w = copy.copy(self.world)
        p = w.projection
        w.projection = self.fixture.build(
            source_plan=p.source_plan, source_profiles=p.source_profiles,
            approved_targets=(history.ApprovedTarget("A", p.approved_profiles[0]),
                              history.ApprovedTarget("E", p.approved_profiles[1])),
            expected_filter_version=self.fixture.FILTER_PIN)
        headers = {"A": self.headers["A"], "E": self.headers["C"]}
        # E has exactly C's predictions: zero groups differ from prior C.
        with tempfile.TemporaryDirectory() as spool:
            summary = self.fixture.call(w, rows=self.stream(), spool_dir=spool,
                                        profile_headers=headers,
                                        expected_head_sha256=self.pins.journal_head)
        self.assertTrue(summary["suppressed"])
        self.assertEqual(summary["previously_released"], ["A"])
        self.assertEqual(summary["allowed"], [])
        self.context.update(summary=summary, projection=w.projection,
                            pins=replace(self.pins, summary_sha256=digest(summary)))
        self.save(headers=headers)
        self.assertEqual(sum(1 for _ in evidence.read_evidence(self.path, **self.context)),
                         len(p.source_entries) + 1)
        with patch.object(evidence, "_supported", return_value=True) as support:
            self.refused()
            support.assert_called_once()

    def test_suppressed_and_original_reopen_after_later_publications(self):
        self.save()
        w = self.world
        p = w.projection
        with tempfile.TemporaryDirectory() as spool:
            repeated = self.fixture.call(
                w, rows=self.stream(), spool_dir=spool, profile_headers=self.headers,
                expected_head_sha256=self.pins.journal_head)
        self.assertTrue(repeated["suppressed"])
        self.assertEqual(repeated["previously_released"], ["A", "C"])
        self.assertIsNone(repeated["batch_index"])
        repeat_path = self.path.with_name("suppressed.jsonl")
        repeat_context = self.context | dict(
            summary=repeated, pins=replace(self.pins, summary_sha256=digest(repeated)))
        evidence.save_evidence(repeat_path, self.stream(), profile_headers=self.headers,
                               **repeat_context)
        self.assertEqual(len(list(evidence.read_evidence(repeat_path, **repeat_context))),
                         len(p.source_entries) + 1)
        journal = PodDisclosureJournal.open(w.journal_root, split=p.split_id,
                                            population=p.manifest_sha256)
        head = self.pins.journal_head
        for code, tags in (("E", ["z"]), ("G", ["x", "z"])):
            decision = journal.disclose(
                w.registry, [CandidateProfile(code, digest(code),
                                              [digest(tags)] * len(p.source_entries))],
                expected_head_sha256=head, expected_registry_head=w.registry.head())
            self.assertEqual(decision["allowed"], [code])
            head = decision["head_after"]
        current = w.registry.head()
        self.refused()  # stale current heads must not be refreshed internally
        with patch.object(PodDisclosureJournal, "disclose",
                          side_effect=AssertionError("unexpected publication")):
            for path, context in ((self.path, self.context), (repeat_path, repeat_context)):
                pins = replace(context["pins"], journal_head=head,
                               registry_seq=current["seq"], registry_head=current["head_sha256"])
                rows = evidence.read_evidence(path, **(context | {"pins": pins}))
                self.assertEqual(next(rows)["summary_sha256"], pins.summary_sha256)
                self.assertEqual(sum(1 for _ in rows), len(p.source_entries))
        self.assertEqual(w.registry.head(), current)
        self.assertEqual(journal.head_state()["local_head"], head)

    def test_round_trip_after_spool_cleanup_without_new_disclosure(self):
        p = self.world.projection
        before = self.world.registry.head()
        seen = set()

        def reference(key):
            seen.add(key)
            return [self.fixture.label_texts[key]]

        self.context["references"] = reference
        with patch.object(PodDisclosureJournal, "disclose",
                          side_effect=AssertionError("second publication")):
            self.save()
            keys = {p.frame_id_for_ref(e.ref) for e in p.source_entries}
            self.assertEqual(seen, keys)
            seen.clear()
            self.context["summary"] = json.loads(json.dumps(self.context["summary"]))
            rows = evidence.read_evidence(self.path, **self.context)
            header = next(rows)
            self.assertEqual(seen, keys)  # even the header waits for the last frame
            self.assertEqual(header["status"], "research_only")
            self.assertFalse(header["eligible"])
            self.assertEqual(header["source_profiles"], list(p.source_profiles))
            self.assertEqual(header["profiles"]["C"], p.approved_profiles[1])
            self.assertEqual(header["observations"]["A"]["cost_us"], 100)
            a = header["observations"]["A"]["measurements"]
            c = header["observations"]["C"]["measurements"]
            self.assertEqual((a["duration_us"], a["ram_bytes"], a["traffic_bytes"],
                              a["cost_microrub"]), (17, 800, 0, 21))
            self.assertIsNone(a["vram_bytes"])
            self.assertEqual(c["vram_bytes"], 1024)
            self.assertIsNone(c["cost_microrub"])
            for entry, row in zip(p.source_entries, rows, strict=True):
                self.assertEqual(row, dict(ref=entry.ref, A=["x"],
                                           deltas={"C": dict(added=["y"], removed=["x"])}))
        self.assertEqual(before, self.world.registry.head())
        self.assertEqual(self.fixture.journal_head(self.world)["local_head"],
                         self.pins.journal_head)
        raw = self.path.read_text(encoding="utf-8")
        for label in self.fixture.label_texts.values():
            self.assertNotIn(json.dumps(label), raw)
        for frame in p.split_frames:
            if frame["ref"] not in p.expected_refs:
                self.assertNotIn(json.dumps(frame["ref"]), raw)
        for forbidden in ("label_sha256", "control_groups", "closed", "missing",
                          "reference", "selected", "recall"):
            self.assertNotIn(json.dumps(forbidden), raw)

    def test_incomplete_or_substituted_replay_and_measurements_never_publish_file(self):
        rows = list(self.stream())
        changed = copy.deepcopy(self.headers)
        changed["A"]["measurements"]["duration_us"] += 1
        for stream, headers in ((rows[:-1], self.headers), (rows + rows[:1], self.headers),
                                (rows[1:] + rows[:1], self.headers), (rows, changed)):
            with self.assertRaises(evidence.EvidenceError):
                self.save(stream, headers)
            self.assertFalse(self.path.exists())
        self.save(rows)
        original = self.path.read_bytes()
        with self.assertRaises(evidence.EvidenceError):
            self.save(rows)
        self.assertEqual(original, self.path.read_bytes())

    def test_canonical_forgery_truncation_and_trailing_rows_refuse_before_header(self):
        self.save()
        lines = self.path.read_bytes().splitlines(keepends=True)
        for index, mutate in (
                (0, lambda h: h["profiles"]["A"].update(name="other")),
                (0, lambda h: h["observations"]["C"]["measurements"].update(cost_microrub=0)),
                (0, lambda h: h["observations"]["A"]["measurements"].pop("vram_bytes")),
                (-1, lambda r: r["deltas"]["C"].update(added=["z"])),
                (-1, lambda r: r["deltas"]["C"].update(removed=[])),
                (-1, lambda r: r.update(ref="0" * 32)),
                (-1, lambda r: r.update(reference=["secret"]))):
            modified = lines.copy()
            value = json.loads(lines[index])
            mutate(value)
            modified[index] = _canonical(value) + b"\n"
            self.path.write_bytes(b"".join(modified))
            self.refused()
        for data in (b"".join(lines[:-1]), b"".join(lines + lines[-1:]),
                     b"x" * (evidence._LINE + 1), b"".join(lines)[:-1]):
            self.path.write_bytes(data)
            self.refused()

    def test_real_reference_commitment_required_even_with_same_predictions(self):
        self.save()
        original = StreamingScorer._commitment
        domains = set()

        def substitute(scorer, domain, name, state, digests):
            domains.add(domain)
            result = original(scorer, domain, name, state, digests)
            return "0" * 64 if domain == "pod-tag-delta-v1" else result

        with patch.object(StreamingScorer, "_commitment", substitute):
            self.refused()
        self.assertEqual(domains, {"pod-output-v1", "pod-tag-delta-v1"})
        self.refused(references=lambda key: ["another_label"])
        self.refused(references=None)

    def test_independent_pins_and_private_journal_required(self):
        self.save()
        with self.assertRaises(FrozenInstanceError):
            self.pins.registry_seq = 0
        for key in ("summary_sha256", "journal_head", "registry_head"):
            self.refused(pins=replace(self.pins, **{key: "0" * 64}))
        forged = copy.deepcopy(self.context["summary"])
        forged["calculation_receipt"]["scoring_sha256"] = "a" * 64
        forged["calculation_receipt_sha256"] = digest(forged["calculation_receipt"])
        self.refused(summary=forged)
        self.refused(journal_root=Path(self.world.tmp) / "absent")
        p = self.world.projection
        journal = PodDisclosureJournal.open(self.world.journal_root, split=p.split_id,
                                            population=p.manifest_sha256)
        next((journal.directory / "profiles").glob("*.jsonl")).unlink()
        self.refused()


if __name__ == "__main__":
    unittest.main()
