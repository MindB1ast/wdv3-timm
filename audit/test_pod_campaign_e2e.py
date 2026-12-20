"""3.4/4.1: one synthetic sealed campaign across a guarded Manager restart."""
import hashlib
import hmac
import json
import os
import secrets
import shutil
import sys
import tempfile
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

from audit import pod_campaign_e2e as server


def _client(pipe, root, evidence, token, restart):
    from audit import pod_client_memory as memory

    if "manager.catalog" in sys.modules or memory._guard_recorder is not None:
        raise AssertionError("Manager must start in a fresh interpreter")
    # In-process only: do not export guard settings via sitecustomize or env.
    recorder = memory.install_guard(evidence, token=token)
    try:
        pipe.send((os.getpid(), "installed"))
        if not pipe.poll(memory.GUARD_HANDSHAKE_TIMEOUT_SECONDS) or pipe.recv() != "verified":
            raise AssertionError("guard installation not verified by parent")
        from manager.catalog import Catalog

        case = CampaignTest()
        if restart:
            case.resume(root, Catalog, pipe.recv())
        else:
            handoff = case.campaign(root, Catalog)
            # Private operator pipe only. No agent response carries this context.
            pipe.send((os.getpid(), handoff))
        loaded = memory._loaded_forbidden()
        if loaded:
            recorder.violation("forbidden_import", loaded[0])
        if recorder.violations:
            raise AssertionError("guard violation caught by client code")
    except memory.BlockedClientOperation:
        recorder.record("child_exit", outcome="blocked", returncode=memory.BLOCKED_EXIT_CODE)
        raise SystemExit(memory.BLOCKED_EXIT_CODE)
    except BaseException:
        recorder.record("child_exit", outcome="failed", returncode=1)
        raise
    recorder.record("child_exit", outcome="completed", returncode=0)


class CampaignTest(unittest.TestCase):
    def test_prepare_tag_search_recover_and_simulate_once(self):
        from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as error:
            self.skipTest(error.reason)
        with tempfile.TemporaryDirectory(prefix="pod-campaign-") as work:
            root = Path(work).resolve()
            handoff = self.guarded_manager(root)
            # The publisher has exited. No compact rows or live scorer objects
            # are needed for the operator's second pass.
            shutil.rmtree(root / "replay")
            self.guarded_manager(root, handoff)

    def guarded_manager(self, root, handoff=None):
        from audit import pod_client_memory as memory

        restart = handoff is not None
        evidence = root / ("restart-guard.jsonl" if restart else "manager-guard.jsonl")
        token = secrets.token_hex(32)
        with server.child(_client, root, evidence, token, restart) as (pipe, receive, process):
            pid = process.pid
            self.assertEqual(receive(), "installed")
            event, = memory._install_events_from_evidence(evidence, token)
            self.assertEqual(event["pid"], pid)
            self.assertTrue(memory._pillow_install_confirmed(event))
            self.assertEqual(event["forbidden_imports"], sorted(memory.FORBIDDEN_IMPORT_ROOTS))
            pipe.send("verified")
            if restart:
                pipe.send(handoff)
            else:
                try:
                    handoff = receive(900)
                except EOFError:
                    # Check the failed publisher's guard record and exit code too.
                    handoff = None
            process.join(900)
            self.assertIsNotNone(process.exitcode, "Manager campaign timed out")
            report = memory._validate_guard_evidence(
                evidence, root_pid=pid, expected_token=token, returncode=process.exitcode)
            self.assertFalse(report["corrupt"])
            self.assertEqual(report["reasons"], [])
            self.assertEqual(report["violations"], [])
            self.assertEqual(process.exitcode, 0)
            self.assertTrue(report["token_verified"] and report["recorder_kinship_confirmed"])
            self.assertEqual(report["installed_pids"], [pid])
            self.assertEqual(report["pillow_guard_pids"], [pid])
            self.assertEqual(report["events"], 2)
            self.assertIsNotNone(handoff)
        return handoff

    def campaign(self, root, catalog_type):
        from manager import optimizer_data as data
        from wdv3_server.receipts import Environment
        from manager.optimizer_contract import digest

        self.root = root
        with server.child(server.seed, root) as (_, receive, _):
            (pilots, inventory, source, ordinary, self.vocabulary, self.profile,
             self.versions, self.version_pin) = receive()
        self.catalog = catalog_type(root / "manager")
        self.originals = {c.original.image_sha256: c.original for c in inventory.candidates}
        self.assertNotIn(ordinary.image_sha256, self.originals)
        self.assertNotIn(ordinary.ref, {e.ref for e in self.originals.values()})
        self.vocab = inventory.vocabulary_sha256
        self.assertEqual(hashlib.sha256(self.vocabulary).hexdigest(), self.vocab)
        self.search = Environment("operator", "pod2 ssh-ed25519 eHl6", 8189, "b"*32, digest("B"))
        with patch.object(data, "REVEALED_PILOT_IMAGE_SHA256", frozenset(pilots)):
            self.prepare(catalog_type(root / "trusted"), inventory, source)
            tag = self.inference("tag", (ordinary,), None)
            tag_env = Environment("operator", "pod4 ssh-ed25519 Z2hp", 8189, "d"*32, digest("D"))
            receipt, captions = self.dispatch(tag, tag_env)
            caption, = captions
            self.assertEqual(caption["ref"], ordinary.ref)
            self.assertTrue(caption["caption"])
            self.verify_archive(tag, receipt, early=caption)
            spec, projection = self.search_plan()
            receipt, _ = self.dispatch(spec, self.search)
            terminal = self.verify_archive(spec, receipt)
            anchor = self.score(spec, projection, receipt, terminal)
            return (pilots, self.campaign_spec, self.keys, self.isolation, self.attempt,
                    self.vocabulary, projection, anchor)

    def prepare(self, trusted, inventory, source):
        from audit.pod_campaign_fixture import _grants
        from manager import pod_preparation as prep
        from manager.optimizer_contract import digest
        from wdv3_server.receipts import Challenge, Environment

        env = Environment("operator", "pod1 ssh-ed25519 YWJj", 8189, "a"*32, digest("A"))
        self.isolation = prep.Isolation(inventory.commitment, (env,), self.search, True)
        challenge = Challenge(secrets.token_hex(16), env.node, self.versions["code"],
                              digest(self.versions), self.isolation.evidence_sha256, env.commitment)
        self.campaign_spec = prep.Campaign.build(inventory, [(secrets.token_hex(16), 1, challenge)])
        spec, = self.campaign_spec.requests
        self.keys = (secrets.token_bytes(32),)
        operator = secrets.token_bytes(32)
        hashes = [hashlib.sha256(self.keys[0]).hexdigest()]
        payload = prep.audit_payload(source, self.isolation, [spec.plan.sha256], hashes)
        with self.catalog.open(True) as db, trusted.open() as old:
            prep.copy_pilots(db, old)
            prep.provision(db, self.campaign_spec, inventory_sha256=inventory.commitment,
                           grants=[_grants(spec.plan)], key_hashes=hashes, inventory_receipt=source,
                           isolation=self.isolation, operator_key=operator,
                           audit_mac=hmac.digest(operator, payload, "sha256").hex())
            with self.assertRaises(ValueError):
                prep.plan_split(db, self.campaign_spec, self.keys)
        envelope, _ = self.dispatch(spec, env, self.keys[0])
        with self.catalog.open(True) as db:
            args = db, self.campaign_spec, self.keys
            prep.import_receipt(*args, 0, job_id=envelope["job_id"], envelope=envelope)
            with self.assertRaises(ValueError):
                prep.import_receipt(*args, 0, job_id=envelope["job_id"], envelope=envelope)
            planned = prep.plan_split(*args)
            self.split = prep.seal_split(*args, self.isolation, expected_plan_sha256=digest(planned))
        self.facts = {row["image_sha256"]: row for row in envelope["result"]["frames"]}
        self.assertEqual(self.facts.keys(), self.originals.keys())

    def inference(self, role, entries, manifest):
        from wdv3_server import contract
        from wdv3_server.inference import Inference
        from wdv3_server.manifest import LIMITS, schedule

        profiles = (self.profile,)
        plan = contract.Plan(contract.PROTOCOL, secrets.token_hex(16), 1, role,
                             contract.PARTITIONS[role], manifest, tuple(e.commitment for e in entries),
                             schedule(entries), contract.digest(profiles), LIMITS, self.version_pin, self.vocab)
        return Inference(plan, entries, profiles)

    def search_plan(self):
        from audit.test_optimizer_store import plan
        from manager import optimizer_data as data, optimizer_store as store, pod_api
        from manager.optimizer_api import OptimizerAccess
        from manager.optimizer_contract import apply_changes, validate_profile
        from manager.pod_scoring_catalog import ApprovedTarget, build_projection

        request = plan()
        changes = [dict(op="set_full_threshold", category="general", value=.3)]
        request["profile"] = baseline = validate_profile(self.profile)
        request["bounds"]["detectors"] = ["person", "face"]
        request["hypothesis"].update(targets=dict(tags=["bow"]), changes=changes,
                                     change="Lower the full-image threshold")
        with self.catalog.open(True) as db:
            request["snapshot"] = data.search_snapshot(db, self.split)
            self.run = store.create_run(db, request, split_id=self.split, versions=self.versions)["id"]
            self.attempt = store.reserve_attempt(db, self.run, changes)["attempt"]["id"]
        self.token = secrets.token_hex(32)
        config = dict(schema_version=1, operator_token_sha256=secrets.token_hex(32),
                      grants=dict(podgrant=dict(token_sha256=hashlib.sha256(self.token.encode()).hexdigest(),
                                                split_id=self.split, pod_only=True, versions=self.versions)))
        (self.catalog.data / "optimizer-access.json").write_text(json.dumps(config), encoding="utf-8")
        auth = OptimizerAccess(self.catalog)
        with self.catalog.open(True) as db:
            db.execute("INSERT INTO optimizer_api_runs VALUES(?,?,?)",
                       (self.run, "podgrant", auth._policy("podgrant")))
        with pod_api.search_access(auth, "podgrant", surface="queue", write=True) as (db, scope, run):
            self.assertEqual((scope.split_id, run), (self.split, self.run))
            rows = data._eligible_frames(db, self.split, "search")
            entries = tuple(replace(self.originals[f["image_sha256"]], ref=r) for f, r in rows)
            self.assertEqual(len(entries), 100)
            self.manifest = data._split(db, self.split)["manifest_digest"]
            spec = self.inference("search", entries, self.manifest)
            full = dict(baseline, detectors=[dict(d, enabled=False) for d in baseline["detectors"]])
            targets = (ApprovedTarget("A", full), ApprovedTarget("C", apply_changes(baseline, changes)))
            filters = Path(__file__).resolve().parents[1] / "comfy_evidence.py"
            projection = build_projection(
                db, scope, self.campaign_spec, self.keys, source_plan=spec.plan,
                source_profiles=spec.profiles, expected_node_sha256=self.search.node,
                grant_name="podgrant", approved_targets=targets,
                expected_filter_version=hashlib.sha256(filters.read_bytes()).hexdigest())
            self.assertEqual(projection.source_entries, entries)
            self.assertEqual(projection.control_groups, 25)
        return spec, projection

    def _synthetic_evaluation(self, control, wire, session):
        """Operator-side exchange for this campaign's synthetic child only."""
        from manager.pod_client import canonical
        from wdv3_server import contract

        plan = control.plan
        self.assertEqual(wire.node, session.node)
        health = wire.request("GET", "/v1/health")
        self.assertIs(health["ready"], True)
        self.assertIs(type(health["generation"]), int)
        self.assertEqual(health, dict(**session.identity(), protocol=session.protocol, ready=True))
        body = canonical(plan.request(session.journal_id))
        request_key = secrets.token_hex(16)
        state = wire.request("POST", "/v1/jobs", body, request_key)
        job = state["job_id"]
        self.assertTrue(contract.is_hex(job))
        total = len(plan.inputs)
        self.assertIs(type(state["completed"]), int)
        self.assertIs(type(state["total"]), int)
        self.assertEqual(state, dict(job_id=job, state="queued", completed=0, total=total))
        path = f"/v1/jobs/{job}"
        while state["state"] != "completed":
            self.assertLess(time.time(), session.deadline)
            time.sleep(.1)
            previous = state
            state = wire.request("GET", path)
            self.assertEqual(set(state), set(previous))
            self.assertIs(type(state["total"]), int)
            self.assertEqual((state["job_id"], state["total"]), (job, total))
            allowed = ("running", "completed") if previous["state"] == "running" else (
                "queued", "running", "completed")
            self.assertIn(state["state"], allowed)
            self.assertIs(type(state["completed"]), int)
            self.assertTrue(previous["completed"] <= state["completed"] <= total)
        self.assertEqual(state["completed"], total)
        envelope = wire.request("GET", path + "/result")
        contract.accept_result(plan, job, envelope, control.accept)
        self.assertEqual(wire.submissions, [(request_key, body, job)])
        # Replay the exact POST independently of any client cache. The child
        # also checks its single journal row and executor call at shutdown.
        self.assertEqual(wire.transport.request("POST", "/v1/jobs", body, request_key), state)
        self.assertEqual(wire.transport.request("GET", path + "/result"), envelope)
        return canonical(envelope)

    def dispatch(self, spec, environment, key=None, *, evaluation_pins=None):
        from audit.pod_campaign_fixture import _grants
        from fastapi import Request
        from manager import pod_api, pod_client as client, pod_upload
        from wdv3_server import contract

        plan = spec.plan
        role = plan.role
        search = role == "search"
        if role == "evaluate":
            from audit.pod_evaluation_fixture import PIN_NAMES
            from audit.pod_synthetic_control import SyntheticControl
            from manager.pod_evaluation import EvaluationPins

            self.assertIs(type(spec), SyntheticControl)
            self.assertIs(type(evaluation_pins), EvaluationPins)
            self.assertEqual(evaluation_pins.environment_sha256, environment.commitment)
            self.assertEqual(spec.fixture._pins, tuple(getattr(evaluation_pins, k) for k in PIN_NAMES))
            spec._check(plan)
        grant = spec.grants if role == "evaluate" else _grants(plan)
        directory = self.root / role
        directory.mkdir(mode=0o700)
        with server.child(server.serve, directory, spec, grant, environment, key) as (pipe, receive, _):
            ready = receive()
            wire = server.Wire(ready, search)
            session = client.Session(plan.protocol, environment.node, plan.session_id, plan.generation,
                                     ready["journal_id"], role, 10, 1, int(time.time()) + 600)
            path = self.root / (role + ".sqlite")
            name, run = ("podgrant", self.run) if search else ("", "")
            ref, = client.provision(path, session, [client.Plan(plan.sha256, 1, name, run)])
            lease = pod_api.GuardLease(self.root / (role + ".lease"))

            def renew():
                lease.path.write_text(json.dumps(dict(active=True, session=asdict(session),
                                                      until=min(session.deadline, int(time.time()) + 55))),
                                      encoding="utf-8")

            def connect():
                approval = None
                access = pod_api.access_from_storage(self.catalog) if search else None
                if role in ("prepare", "search"):
                    approval = pod_api.Approval(self.catalog, self.campaign_spec, self.keys,
                                                {ref: (plan, grant)}, access)
                tag = (plan, spec.entries) if role == "tag" else None
                return client.PodClient(path, session, lease, wire, approval=approval, tag_spec=tag)

            def call(action):
                renew()
                if not search:
                    return pod.call(ref, action)
                access = pod.approval.access
                request = Request(dict(type="http", method="POST",
                                       path=f"/api/optimizer/pod/{action}/{ref}",
                                       headers=[(b"authorization", b"Bearer " + self.token.encode())]))
                self.assertTrue(access.protect(request))
                self.assertEqual(request.state.optimizer_role, "agent")
                return pod_api.dispatch(access, request.state.optimizer_grant, ref, action, pod)

            pod = connect()
            renew()
            if role == "evaluate":
                observed = Mock(spec=wire, wraps=wire, node=wire.node)
                pod.transport = observed
                with self.assertRaises(client.Denied):
                    pod.ready()
                for action in ("submit", "status", "cancel", "result"):
                    with self.assertRaises(client.Denied):
                        pod.call(ref, action)
                self.assertEqual(observed.mock_calls, [])
                self.assertEqual(wire.submissions, [])
                self.assertIsNone(wire.envelope)
                pod.transport = None
                pod.check_owner(ref, "", "", plan.sha256)
                self.assertEqual(pod.call(ref, "status")["link"], "paused")

            unauthorized = replace(wire.transport, token=secrets.token_hex(32))
            headers = "Content-Type: application/json\r\nContent-Length: 0\r\n"
            with unauthorized.response("GET", "/v1/health", headers, (), 0, 10) as response:
                self.assertEqual(response.status, 401)
            if role == "evaluate":
                saved = self._synthetic_evaluation(spec, wire, session)
                pipe.send("stop")
                job, captions = receive()
                self.assertEqual(job, wire.submissions[0][2])
                # Offline replay against the child's witness, without inventing
                # a successful submission in the denied Manager ledger.
                envelope = json.loads(saved)
                contract.accept_result(plan, job, envelope, spec.accept)
                self.assertEqual(envelope, wire.envelope)
                return envelope, captions
            if search:
                from manager import pod_preparation as prep

                missing = Request(dict(type="http", method="POST",
                                       path=f"/api/optimizer/pod/submit/{ref}", headers=[]))
                self.assertFalse(pod.approval.access.protect(missing))
                with pod_api.search_access(pod.approval.access, name, write=True,
                                           surface="queue") as (db, scope, _):
                    options = dict(node_sha256=wire.node, search_environment=prep.LiveSearchEnvironment(session, wire))
                    args = db, scope, self.campaign_spec, self.keys
                    for bad in (replace(plan, split_sha256=secrets.token_hex(32)),
                                replace(plan, inputs=plan.inputs[::-1])):
                        with self.assertRaises(ValueError):
                            prep.authorize_search(*args, **options, plan=bad, grant=_grants(bad))
                    with self.assertRaises(ValueError):
                        prep.authorize_search(*args, **options, plan=plan, grant=dict(grant, role="tag"))
                    self.assertEqual(prep.authorize_search(*args, **options, plan=plan, grant=grant), spec.entries)
            for entry in spec.entries:
                renew()
                pod_upload.upload(pod, ref, plan, entry, self.root / entry.image_sha256, grant=name)
            state = call("submit")
            if search:
                self.assertEqual((state["state"], state["link"]), ("unknown", "offline"))
                pod = connect()  # reopen the same ledger, fresh grant from operator storage
                self.assertEqual(call("status")["link"], "unconfirmed")
                state = call("submit")
                self.assertEqual(len(wire.submissions), 2)
                self.assertEqual(*wire.submissions)
            while state["state"] in ("queued", "running") and time.time() < session.deadline:
                time.sleep(.1)
                state = call("status")
            self.assertEqual((state["state"], state["completed"]), ("completed", len(plan.inputs)))
            result = call("result")["result"]
            envelope = wire.envelope
            if role == "prepare":
                self.assertEqual(pod.preparation_envelope(ref), envelope)
            if search:
                self.assertEqual(result, {"processed": len(plan.inputs)})
            pipe.send("stop")
            job, captions = receive()
            self.assertEqual(job, wire.submissions[0][2])
            self.assertEqual(envelope["job_id"], job)
            self.assertEqual(envelope["plan_sha256"], plan.sha256)
            return envelope, captions

    def verify_archive(self, spec, envelope, early=None):
        from Scripts.low_ram_monitor import LowRamMonitor
        from manager.pod_archive_check import dictionary, validate
        from wdv3_server.archive_stream import PodRecords, V2
        from wdv3_server.manifest import RESERVE

        plan, link = spec.plan, envelope["result"]
        self.assertEqual((link["schema"], link["archive"]), (V2, plan.sha256))
        directory = self.root / plan.role
        archive = directory / "archive" / (plan.sha256 + ".jsonl")
        vocab = directory / "vocabulary.csv"
        vocab.write_bytes(self.vocabulary)
        labels = dictionary(vocab, self.vocab)
        prepared = None
        if plan.role == "search":
            prepared = {e.ref: dict(self.facts[e.image_sha256], ref=e.ref) for e in spec.entries}
        available = LowRamMonitor().preflight()["available_bytes"]

        def admit(size):
            self.assertLessEqual(size + RESERVE, available)

        with archive.open("rb") as stream:
            ranges = list(validate(stream, spec, labels, admit, prepared=prepared, early=early,
                                   schema=V2, scratch=directory))
        self.assertEqual(tuple(r["end"] for r in ranges), plan.ends)
        records = PodRecords(archive, spec, link["sha256"], link["size"], admit)
        count = 0
        for item in records.records():
            if "raw" in item:
                count += 1
                if plan.role == "tag":
                    self.assertNotIn(item["identity"]["pixel_sha256"],
                                     {r["pixel_sha256"] for r in self.facts.values()})
        self.assertEqual(count, len(spec.entries))
        self.assertEqual(item["end"], plan.sha256)
        return item

    def score(self, spec, projection, envelope, terminal):
        from audit import pod_campaign_evidence as evidence
        from audit.test_pod_archive_to_history import _CompactDeferred
        from manager.pod_disclosure_registry import PodDisclosureRegistry
        from manager.pod_disclosures import PodDisclosureJournal
        from manager.pod_metrics import project_split_frames

        bundle = self.root / "replay"
        bundle.mkdir(mode=0o700)
        shutil.copyfile(self.root / "search" / "archive" / (spec.plan.sha256 + ".jsonl"), bundle / "archive.v2")
        (bundle / "vocabulary.csv").write_bytes(self.vocabulary)
        for name, value in (("spec", asdict(spec)), ("receipt", envelope["result"]),
                            ("targets", projection.approved_profiles),
                            ("expected-facts", projection.expected_replay_facts)):
            (bundle / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
        replay, shared = evidence.measure_replay(bundle)
        self.assertEqual((replay["rows_emitted"], replay["model_calls_total"]), (200, 0))
        self.assertFalse(replay["torch_loaded_real"])
        receipt = json.loads((bundle / "replay_receipt.json").read_bytes())
        receipt["targets"] = tuple(receipt["targets"])
        end = dict(end=spec.plan.sha256, sequence_sha256=receipt["sequence_sha256"],
                   rows=receipt["rows"], by_target=receipt["by_target"])
        cohort = project_split_frames(
            projection.split_frames, manifest=projection.manifest, manifest_sha256=self.manifest,
            vocabulary_sha256=self.vocab, search_snapshot_sha256=projection.search_snapshot_sha256,
            group_assignments_sha256=projection.group_assignments_sha256)
        registry = PodDisclosureRegistry(self.catalog)
        journal = self.root / "history"
        info = PodDisclosureJournal.initialize(journal, split=self.split, population=self.manifest,
                                               frames=cohort, registry=registry,
                                               expected_registry_head=registry.head())
        pins = self.root / "operator-pins"
        pins.mkdir(mode=0o700)
        compact = bundle / "compact.jsonl"
        with tempfile.TemporaryDirectory(dir=self.root) as spool:
            summary, anchor = evidence.publish(
                self.root / "operator-score", pins / "publication.json",
                compact=compact, reader_factory=lambda rows: _CompactDeferred(rows, end, receipt),
                projection=projection, shared=shared, catalog=self.catalog, grant_name="podgrant",
                campaign=self.campaign_spec, keys=self.keys, journal_root=journal, registry=registry,
                expected_head_sha256=info["head"], expected_registry_head=registry.head(),
                expected_node_sha256=self.search.node, general_vocabulary=self.vocabulary,
                references=self.reference, terminal=terminal, spool_dir=spool)
        self.assertEqual((summary["status"], summary["eligible"]), ("research_only", False))
        self.assertEqual((summary["split"], summary["frames"]), (self.split, len(spec.entries)))
        self.assertEqual(summary["registry_receipt"], registry.head())
        self.assertNotEqual(summary["head_after"], info["head"])
        self.assertIn("C", summary["allowed"])
        calculation = summary["calculation_receipt"]
        self.assertEqual(calculation["source_plan_sha256"], spec.plan.sha256)
        return anchor, compact.stat().st_size

    @staticmethod
    def reference(frame):
        return ["bow", "item" + Path(frame).stem]

    def resume(self, root, catalog_type, handoff):
        from audit import pod_campaign_evidence as evidence
        from manager import optimizer_data as data
        from manager.pod_disclosures import PodDisclosureJournal

        (pilots, self.campaign_spec, self.keys, self.isolation, self.attempt,
         self.vocabulary, projection, (anchor, imported_bytes)) = handoff
        self.root = root
        self.catalog = catalog_type(root / "manager")
        self.originals = {c.original.image_sha256: c.original for c in self.campaign_spec.inventory.candidates}
        self.split, self.run = projection.split_id, projection.run_id
        self.manifest, self.vocab = projection.manifest_sha256, projection.vocabulary_sha256
        self.assertFalse((root / "replay").exists())
        with patch.object(data, "REVEALED_PILOT_IMAGE_SHA256", frozenset(pilots)):
            def reopen(pin):
                return evidence.reopen(
                    root / "operator-score", root / "operator-pins" / "publication.json", pin,
                    catalog=self.catalog, journal_root=root / "history", projection=projection,
                    campaign=self.campaign_spec, keys=self.keys, expected_node_sha256=self.isolation.search.node,
                    references=self.reference, general_vocabulary=self.vocabulary)

            with patch.object(PodDisclosureJournal, "disclose", side_effect=AssertionError("republish")) as publish:
                with self.assertRaises(evidence.EvidenceError):
                    reopen(secrets.token_hex(32))
                summary, shared, observations = reopen(anchor)
                publish.assert_not_called()
            self.assertEqual(set(observations), {"A", "C"})
            self.assertEqual(sum(v["measurements"]["traffic_bytes"] for v in observations.values()),
                             imported_bytes)
            for value in observations.values():
                self.assertGreater(value["cost_us"], 0)
                measured = value["measurements"]
                self.assertGreater(measured["traffic_bytes"], 0)
                for name in ("replay_us", "peak_ram_bytes", "vram_bytes", "cost_microrub"):
                    self.assertIsNone(measured[name])
            for name in ("replay_us", "peak_rss_bytes", "rss_samples"):
                self.assertGreater(shared[name], 0)
            for name in ("vram_bytes", "cost_microrub", "cost_microusd"):
                self.assertIsNone(shared[name])
            self.evaluate(summary["calculation_receipt"])

    def evaluate(self, calculation):
        from audit.pod_evaluation_fixture import NAMES, build_fixture
        from audit.pod_synthetic_control import wrap_fixture
        from manager import optimizer_data as data, optimizer_evaluation, optimizer_store, pod_evaluation
        from manager.optimizer_contract import digest, snapshot_digest
        from manager.pod_metrics import label_sha256
        from wdv3_server.receipts import Environment

        env = Environment("operator", "pod3 ssh-ed25519 ZGVm", 8189, "c"*32, digest("C"))
        access = data.AccessContext("evaluation", self.split, self.run)
        with self.catalog.open(True) as db:
            optimizer_store.update_attempt(db, self.attempt, state="completed", result=calculation)
            candidate = optimizer_evaluation._pin(db, access, self.attempt)
            self.assertEqual(candidate, calculation["profiles"]["C"]["profile_sha256"])
            with self.assertRaises(data.AccessDenied):
                optimizer_evaluation._pin(db, access, self.attempt)
            with self.assertRaises(data.AccessDenied):
                data.assert_search_open(db, self.split)
        with self.catalog.open(True) as db:
            db.execute("PRAGMA query_only=ON")
            body, pin = db.execute("SELECT body,digest FROM optimizer_evaluation_finals WHERE split=? AND run=?",
                                   (self.split, self.run)).fetchone()
            final = json.loads(body)
            self.assertEqual(digest(final), pin)
            permission = pod_evaluation.ClosedTransferPermission(
                self.split, self.run, self.manifest, final["closed_snapshot"], pin, env.commitment, True)
            args = db, access, self.campaign_spec, self.keys
            for bad in (None, replace(permission, allow_closed_transfer=False)):
                with self.assertRaises(data.AccessDenied):
                    pod_evaluation.preflight(*args, isolation=self.isolation, environment=env, permission=bad)
            pins = pod_evaluation.preflight(*args, isolation=self.isolation, environment=env, permission=permission)
            self.assertEqual((pins.status, pins.eligible), ("research_only", False))
            snapshot = json.loads(db.execute("SELECT body FROM optimizer_snapshots WHERE digest=?",
                                             (final["closed_snapshot"],)).fetchone()[0])
            self.assertEqual(snapshot_digest(snapshot), final["closed_snapshot"])
            closed = snapshot["frames"]
            self.assertEqual(closed, data._unique_pixels([f for f, _ in data._frames(db, self.split, "closed")]))
            search = [f for f, _ in data._frames(db, self.split, "search")]
            for field in ("image_sha256", "pixel_sha256", "id"):
                self.assertTrue({f[field] for f in closed}.isdisjoint(f[field] for f in search))
            entries = tuple(replace(self.originals[f["image_sha256"]], ref=secrets.token_hex(16)) for f in closed)
            fixture = build_fixture(entries, profiles=final["profiles"], versions=final["versions"],
                                    vocabulary_sha256=self.vocab, pins=asdict(pins),
                                    session_id=secrets.token_hex(16), generation=1, synthetic=True)
            control = wrap_fixture(
                fixture, entries, profiles=final["profiles"],
                pixels={f["image_sha256"]: f["pixel_sha256"] for f in closed}, synthetic=True)
            # Only the operator sees the references. Bind every label to the
            # sealed snapshot before starting the synthetic control.
            references = {}
            odd = 0
            for frame in closed:
                stem = Path(frame["id"]).stem
                labels = ["bow", "item" + stem]
                self.assertEqual(label_sha256(labels), frame["label_sha256"])
                references[frame["image_sha256"]] = labels
                odd += int(stem) % 2
            self.assertEqual(len(references), 25)
            envelope, captions = self.dispatch(control, env, evaluation_pins=pins)
            self.assertEqual(captions, [])
            result = envelope["result"]
            self.assertIs(result["simulated"], True)
            self.assertEqual(result["status"], "research_only")
            self.assertIs(result["eligible"], False)
            self.assertEqual((result["frames"], result["projections"], result["model_calls"]), (25, 75, 0))
            self.assertEqual([p["name"] for p in result["profiles"]], list(NAMES))
            self.assertEqual([row["count"] for row in result["profiles"]], [25]*3)
            self.assertEqual(result["profiles"][2]["profile_sha256"], candidate)
            for row, entry, frame in zip(result["rows"], entries, closed, strict=True):
                self.assertEqual(row["input_sha256"], entry.commitment)
                self.assertEqual(row["pixel_sha256"], frame["pixel_sha256"])
                self.assertEqual(set(row["general"]), set(NAMES))

            wire = json.dumps(envelope)
            for frame in closed:
                self.assertNotIn(frame["id"], wire)
                self.assertNotIn(frame["label_sha256"], wire)
                self.assertNotIn(references[frame["image_sha256"]][1], wire)
            for detector in final["profiles"]["regional_base"]["detectors"]:
                self.assertNotIn(detector["model_path"], wire)

            # Compare only after transport acceptance and replay. The synthetic
            # candidate emits an extra non-reference tag for odd seed indices.
            summary = control.compare(envelope["result"], references)
            self.assertEqual(summary, dict(
                status="research_only", eligible=False, simulated=True, frames=25,
                plan_sha256=fixture.plan.sha256, result_sha256=digest(result),
                profiles=dict(full=dict(tp=0, fp=0, fn=50),
                              regional_base=dict(tp=25, fp=0, fn=25),
                              candidate=dict(tp=25, fp=odd, fn=25))))
            self.assertIs(summary["eligible"], False)
            for table in ("optimizer_evaluation_reports", "optimizer_split_reveals"):
                self.assertIsNone(db.execute(f"SELECT 1 FROM {table}").fetchone())
