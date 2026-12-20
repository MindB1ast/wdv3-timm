"""Synthetic operator handoff, with a disposable Manager catalog and no service."""
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from manager import optimizer_data as data, pod_client, pod_report_preview as preview
from manager.optimizer_contract import digest
from wdv3_server import report_preview as wire
from wdv3_server.inference import Inference
from wdv3_server.manifest import Memory, Original

from . import pod_session as pod, pod_session_preview as session, pod_visual_handoff as handoff
from . import test_cohort_visual_package as fixture, test_pod_session as sessions
from .test_cohort_visual_report import image
from .test_pod_report_preview import KEY, authorization


class _VisualSeries(unittest.TestCase):
    before_replay = False
    remote = False

    def search_series(self, entries, seal, pins):
        operator = self.operator = sessions.SessionTest()
        self.addCleanup(operator.doCleanups)
        operator.setUp()
        bridge = operator.tag_bridge()
        base, = operator.series.portions
        profile, = bridge.materials[base.plan.sha256].spec.profiles
        auth = authorization(entries, seal)
        portions, specs = [], {}
        for i in (4, 5):
            sid = f"{i:032x}"
            slot = replace(base.session, session_id=sid, journal_id=sid, role="search")
            profiles = (dict(profile, tagger=dict(model="wd", weights_sha256=digest(i))),)
            plan = replace(auth["plan"], session_id=sid, profiles_sha256=pod.digest(profiles))
            directory = operator.root / sid
            directory.mkdir()
            job = pod_client.Plan(plan.sha256, 1, "operator", pins.run_id)
            ref, = pod_client.provision(directory / "pod-jobs.sqlite", slot, [job])
            portions.append(pod.Portion(slot, plan, ref, job.grant, job.run, archive_bytes=1024))
            specs[ref] = Inference(plan, entries, profiles)
        operator.manifest = lambda part: specs[part.ref]
        activate = operator.activate

        async def open_slot(runtime, part, deadline):
            _, client = await activate(runtime, part, deadline)
            client.approval.access.grants = {part.grant: dict(split_id=pins.split)}
            return runtime, client

        operator.activate = open_slot
        operator.inputs = AsyncMock(return_value=None)
        operator.archive = AsyncMock(side_effect=lambda client, part, deadline: digest(part.ref))
        operator.series = replace(operator.series, portions=tuple(portions), split=pins.split)
        return dict(plan=plan, grant=dict(auth["grant"], session_id=sid, plans=[plan.sha256]))

    def setUp(self):
        case = self.case = fixture.VisualPackage()
        self.addCleanup(case.doCleanups)
        case.setUp()
        pins = case.sources
        access = data.AccessContext("queue", pins.split, pins.run_id)
        self.box = [8, 6, 40, 30]
        region = handoff.report_region(case.key, "face", self.box)
        with case.catalog.open() as db:
            db.execute("BEGIN")
            rows = data._eligible_frames(db, pins.split, "search")
            originals = {ref: image(int(Path(f["id"]).stem)) for f, ref in rows}
            entries = tuple(Original(ref, f["image_sha256"], len(originals[ref]), "png", 80, 60)
                            for f, ref in rows)
            auth = self.search_series(entries, data._split(db, pins.split)["manifest_digest"], pins)
            selected = {ref: (region,) if f["id"] == case.key else () for f, ref in rows}
            self.other = next(f["id"] for f, _ in rows if f["id"] != case.key)
            with patch.object(preview.pod_preparation, "authorize_search", return_value=entries):
                scope = dict(**auth, selected=selected, node_sha256=digest("node"),
                             search_environment=object(), split_sha256=pins.split_sha256,
                             search_sha256=pins.search_sha256)
                if self.before_replay:
                    approved = preview.approve_before_replay(db, access, object(), (), **scope)
                else:
                    approved = preview.approve(db, access, object(), (), **scope,
                                               manifest_sha256=pins.manifest_sha256,
                                               run_sha256=pins.run_sha256)
        packet = wire.produce(approved.selection, **auth, entries=entries, key=KEY,
                              open_original=lambda ref: BytesIO(originals[ref]),
                              available=lambda: Memory(2 << 30, 0))
        operator = self.operator
        limits = (sha256(approved.header()).hexdigest(), sha256(KEY).hexdigest(), len(packet), 5, 5)
        with ExitStack() as stack:
            stack.enter_context(patch("audit.pod_session_manager.refresh_search"))
            if self.remote:
                token = digest("synthetic transfer token")
                spec = session.RemotePreview(*limits, token_sha256=sha256(token.encode()).hexdigest())
                export = session.RemoteHandoff(approved, KEY, token)
                last = operator.series.portions[-1]
                operator.materials = {last.plan.sha256: SimpleNamespace(
                    spec=operator.manifest(last), archive_root=operator.root / "archive")}
                # Substitute the live archive ledger and SSH GET at the transfer boundary.
                receive = stack.enter_context(patch.object(session.Transfer, "packet", return_value=packet))
            else:
                spec = session.Preview(*limits)
                export = session.Handoff(approved, KEY, packet)
            series = replace(operator.series, preview=spec)
            approval = series.approval(operator.initial)
            self.summary = pod.run_series(
                operator.r, operator.initial, series, catalog=operator.root, endpoint=operator.ssh,
                operator=operator, approval=approval, handoff=export)
            if self.remote:
                receive.assert_called_once_with(token)
        self.assertEqual(operator.fake.calls, ["create", "stop"])
        self.assertEqual(len(self.summary["confirmed"]), 2)
        self.registry = pod.registry(operator.root, series, create=False)
        self.summary_file = self.registry / ("summary-" + approval)
        receipt = self.summary["preview"]
        self.path = self.registry / receipt["spool"]
        if not self.before_replay:
            case.sources = replace(pins, journal_sha256=receipt["journal_sha256"],
                                   previews_sha256=receipt["previews_sha256"])
        self.options = dict(series_catalog=operator.root, series=series, initial=operator.initial,
                            approval_sha256=approval, summary_sha256=pod.digest(self.summary),
                            approved=approved, key=KEY,
                            catalog=case.catalog, access=case.access, replay_base=case.replay_base,
                            replay_configs=case.configs, record_prepared=case.append,
                            **{k: case.inputs[k] for k in ("manifest", "labels", "vocabulary", "run",
                                                          "evidence", "measurements")})

    def prepare(self, **changes):
        options = dict(self.options, sources=self.case.sources)
        return handoff.prepare_after_stop(self.case.packages, **(options | changes))


class PodVisualHandoff(_VisualSeries):
    def combined(self, frame, source, box):
        evidence = {frame: {"ribbon": [dict(source=source, bbox=box, reason="unknown")]}}
        other = digest(dict(trace=evidence))
        journal = preview.journal_pin(approved=self.options["approved"],
                                      package_sha256=self.summary["preview"]["package_sha256"],
                                      other_journal_sha256=other)
        sources = replace(self.case.sources, evidence_sha256=digest(evidence), journal_sha256=journal)
        return dict(sources=sources, evidence=evidence, other_journal_sha256=other)

    def test_confirm_prepare_pin_issue(self):
        case = self.case
        options = self.combined(case.key, "face", self.box)
        prepared = self.prepare(**options)
        self.assertEqual(case.log, [prepared])
        self.path.unlink()
        issue = dict(catalog=case.catalog, access=case.access, sources=options["sources"],
                     prepared=case.log[0])
        with self.assertRaises(ValueError):
            handoff.issue_report(case.packages, case.reports, **issue)
        self.assertEqual(case.freeze(), prepared.final_sha256)
        html = handoff.issue_report(case.packages, case.reports, **issue).read_text(encoding="utf-8")
        self.assertIn("Лицо №1", html)
        self.assertIn("left:10.0000%;top:10.0000%;width:40.0000%;height:40.0000%", html)
        self.assertIn("data:image/jpeg;base64,", html)
        self.assertNotIn("private/", html)
        self.assertNotIn(case.closed.encode(), next(case.packages.iterdir()).read_bytes())

    def test_preview_only_and_late_prepare(self):
        self.prepare()
        self.case.freeze()
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertIn("Нет трассировки", self.case.issue().read_text(encoding="utf-8"))

    def test_rejected_before_spool_read(self):
        receipt = self.summary["preview"]
        changes = [dict(stopped=False), dict(billing_verified=False), dict(success=False),
                   dict(stop_error="unknown"), dict(guard_error="failed"), dict(original_error="failed"),
                   dict(observed="running"), dict(desired="running"), dict(billing_unverified=True),
                   dict(disk_kop_day=self.summary["disk_kop_day"] + 1), dict(cost_kop=-1),
                   dict(cost_kop=self.summary["initial_cost"] + 301), dict(initial_cost=-1),
                   dict(stop_checked=self.summary["stop_deadline"]), dict(approval=digest("other")),
                   dict(confirmed=self.summary["confirmed"][1:])]
        for field, value in (("status", "incomplete"), ("spool", "../" + self.path.name),
                             ("selection_sha256", digest("other")), ("receipt", digest("other")),
                             ("journal_sha256", digest("other"))):
            changes.append(dict(preview=dict(receipt, **{field: value})))
        with patch.object(preview, "reload") as reload:
            for change in changes:
                altered = dict(self.summary, **change)
                pod.write(self.summary_file, altered, replace=True)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    # A new digest alone cannot resolve contradictory evidence.
                    self.prepare(summary_sha256=pod.digest(altered))
            reload.assert_not_called()
        self.assertFalse(self.case.log)

    def test_external_pins_and_series_are_mandatory(self):
        with self.assertRaises(TypeError):
            self.prepare(summary=self.summary, last_receipt_sha256=self.summary["confirmed"][-1])
        series, initial = self.options["series"], self.operator.initial
        for changes in (dict(summary_sha256=digest("other")), dict(approval_sha256=digest("other")),
                        dict(initial=dict(initial, generation=initial["generation"] + 1)),
                        dict(series=replace(series, portions=series.portions[::-1]))):
            with self.assertRaises(ValueError):
                self.prepare(**changes)
        # Semantically valid journal edit, rejected solely by the independent pin.
        pod.write(self.summary_file, dict(self.summary, upload=self.summary["upload"] + 1), replace=True)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.case.log)

    def test_changed_history_or_missing_dispatch(self):
        for name in ("claim-0", "receipt-0", "receipt-1"):
            path = self.registry / name
            original = path.read_bytes()
            path.write_bytes(b"{}")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.prepare()
            path.write_bytes(original)
        next(self.registry.glob("dispatch-*")).unlink()
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.case.log)

    def test_relinked_claim_must_match_approved_generation_and_plan(self):
        claim_file = self.registry / "claim-1"
        claim = json.loads(claim_file.read_bytes())
        receipt_file = self.registry / "receipt-1"
        receipt = json.loads(receipt_file.read_bytes())
        binding = claim["binding"]
        first = self.options["series"].portions[0]
        for change in (dict(binding=dict(binding, generation=binding["generation"] + 1)),
                       dict(plan=first.plan.sha256), dict(ref=first.ref)):
            altered = dict(claim, **change)
            pod.write(claim_file, altered, replace=True)
            pod.write(self.registry / ("dispatch-" + pod.digest(altered)), dict(approval=claim["approval"]))
            linked = dict(receipt, claim=pod.digest(altered))
            pod.write(receipt_file, linked, replace=True)
            pin = pod.digest(linked)
            summary = dict(self.summary, confirmed=[self.summary["confirmed"][0], pin],
                           preview=dict(self.summary["preview"], receipt=pin))
            pod.write(self.summary_file, summary, replace=True)
            pod.next_position(self.registry, summary["confirmed"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.prepare(summary_sha256=pod.digest(summary))
        self.assertFalse(self.case.log)

    def test_no_raw_projection_or_unverified_pins(self):
        for field in ("preview_records", "previews"):
            with self.assertRaises(TypeError):
                self.prepare(**{field: self.case.inputs[field]})
        for field in ("journal_sha256", "previews_sha256", "run_sha256"):
            with self.assertRaises(ValueError):
                self.prepare(sources=replace(self.case.sources, **{field: digest("other")}))
        with self.assertRaises(ValueError):
            self.prepare(key=b"x" * 32)
        self.path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.case.log)
        self.assertFalse(list(self.case.packages.iterdir()))

    def test_even_pinned_evidence_requires_matching_frame_source_and_box(self):
        key = self.case.key
        for frame, source, box in ((self.other, "face", self.box), (key, "person", self.box),
                                   (key, "face", [9, 6, 40, 30]), (key, "full", self.box),
                                   (key, "face", None)):
            with self.subTest(frame=frame, source=source, box=box), self.assertRaises(ValueError):
                self.prepare(**self.combined(frame, source, box))
        options = self.combined(key, "face", self.box)
        with self.assertRaises(ValueError):
            self.prepare(**dict(options, other_journal_sha256=None))
        self.assertFalse(self.case.log)
        self.assertFalse(list(self.case.packages.iterdir()))


class DeferredReplay(_VisualSeries):
    before_replay = True

    def setUp(self):
        super().setUp()
        pins = self.case.sources
        self.replay = preview.ReplayPins(pins.split, pins.run_id, pins.split_sha256,
                                         pins.search_sha256, pins.manifest_sha256, pins.run_sha256)
        self.bound = []

    def append_binding(self, binding):
        self.bound.append(binding)
        return True

    def bind(self, **changes):
        options = {k: self.options[k] for k in (
            "series_catalog", "series", "initial", "approval_sha256", "summary_sha256",
            "approved", "key", "manifest", "run")}
        options.update(replay=self.replay, record_bound=self.append_binding)
        return handoff.bind_after_stop(**(options | changes))

    def test_deferred_replay_to_html(self):
        case = self.case
        approved = self.options["approved"]
        self.assertIs(type(approved.selection), wire.BeforeReplay)
        self.assertNotIn(self.replay.run_sha256.encode(), approved.header())
        self.assertNotIn(self.replay.manifest_sha256.encode(), approved.header())
        evidence = {case.key: {"ribbon": [dict(source="face", bbox=self.box, reason="unknown")]}}
        other = digest(dict(trace=evidence))
        binding = self.bind(other_journal_sha256=other)
        self.assertEqual(self.bound, [binding])
        receipt = self.summary["preview"]
        self.assertEqual(binding.preview_journal_sha256, receipt["journal_sha256"])
        self.assertNotEqual(binding.sha256, receipt["journal_sha256"])
        case.sources = replace(case.sources, journal_sha256=binding.sha256,
                               previews_sha256=receipt["previews_sha256"], evidence_sha256=digest(evidence))
        options = dict(evidence=evidence, other_journal_sha256=other, replay_binding=self.bound[0])
        with patch.object(preview, "bind_replay", side_effect=AssertionError):
            for change in (dict(replay_binding=None), dict(other_journal_sha256=digest("another trace")),
                           dict(sources=replace(case.sources, journal_sha256=receipt["journal_sha256"])),
                           dict(replay_binding=replace(binding, previews_sha256=digest("another batch")))):
                with self.assertRaises(ValueError):
                    self.prepare(**(options | change))
            self.assertFalse(case.log)
            prepared = self.prepare(**options)
        self.path.unlink()
        self.assertEqual(case.freeze(), prepared.final_sha256)
        html = case.issue().read_text(encoding="utf-8")
        self.assertIn("Лицо №1", html)
        self.assertIn("data:image/jpeg;base64,", html)
        self.assertNotIn("private/", html)

    def test_refuse_unverified_binding(self):
        for change in (dict(replay=replace(self.replay, run_sha256=digest("unrelated"))),
                       dict(summary_sha256=digest("wrong summary")), dict(record_bound=lambda row: False)):
            with self.assertRaises(ValueError):
                self.bind(**change)
        self.path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.bind()
        self.assertFalse(self.bound)
        self.assertFalse(self.case.log)


class RemoteDeferredReplay(DeferredReplay):
    remote = True
