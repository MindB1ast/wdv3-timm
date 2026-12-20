"""Manager placement fences, history and one-shot remote authority (no live server)."""

import json
import threading
import time
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

from audit import test_manager_tag_jobs as api
from audit import test_pod_archive_search as sealed
from audit import test_pod_evaluation_fixture as evaluation
from audit import test_tag_execution as execution
from manager import pod_client
from manager.pod_api import configured_client
from manager.tag_jobs import Start, TagJobs, lookup
from wdv3_server.contract import authorize, digest


class PlacementAPI(unittest.TestCase):
    # Share the fixtures without inheriting and rediscovering their test methods.
    setUp = api.TagJobsTest.setUp
    client = api.TagJobsTest.client
    wait = api.TagJobsTest.wait

    def switch(self, source, outcome, *, cancel=True):
        # Manager login stays valid. Compute permissions are tested separately below.
        local = dict(self.body, mode="local", device="cpu")
        remote = dict(self.body, mode="remote", device="cuda")
        first, next_job = (local, remote) if source == "local" else (remote, local)
        next_job["id"] = "b" * 32
        path = f"{api.PATH}/{first['id']}"
        ready, release = threading.Event(), threading.Event()
        observed = []

        def disconnected(catalog, job, progress, cancelled):
            ready.set()
            if release.wait(10):
                observed.append(cancelled())
            raise ConnectionError

        def blocked(client, saved):
            self.assertFalse(saved["terminal"])
            self.assertEqual(client.post(api.PATH, json=first).json(), saved)
            for body in (dict(first, id="c" * 32), next_job, dict(next_job, id=first["id"])):
                self.assertEqual(client.post(api.PATH, json=body).status_code, 409)
            self.assertEqual(client.get(api.PATH).json()["current"], saved)
            self.engine.execute.assert_called_once()

        self.engine.execute.side_effect = disconnected
        with self.client() as client:
            client.post(api.PATH, json=first).raise_for_status()
            try:
                self.assertTrue(ready.wait(5))
                pending = client.post(path + "/cancel").json() if cancel else client.get(path).json()
                self.assertEqual(pending["state"], "cancelling" if cancel else "running")
                blocked(client, pending)
            finally:
                release.set()
            unknown = self.wait(client, first["id"])
            self.assertEqual(observed, [cancel])
            self.assertEqual(unknown["state"], "unknown")
            blocked(client, unknown)

        with self.client() as client:
            if cancel:
                self.assertEqual(client.post(path + "/cancel").json(), unknown)
            self.assertEqual(client.post(path + "/reconcile").json(), unknown)
            blocked(client, unknown)
            self.engine.reconcile.return_value = self.results if outcome == "completed" else outcome
            saved = client.post(path + "/reconcile").json()
            self.assertTrue(saved["terminal"])
            self.assertEqual(saved["state"], outcome)
            self.assertEqual(saved["results"], self.results if outcome == "completed" else [])
            self.engine.execute.side_effect = None
            client.post(api.PATH, json=next_job).raise_for_status()
            current = self.wait(client, next_job["id"])
            self.assertEqual(current["state"], "completed")

        with self.client() as client:
            self.assertEqual(client.get(path).json(), saved)
            self.assertEqual(client.post(api.PATH, json=first).json(), saved)
            self.assertEqual(client.post(path + "/reconcile").json(), saved)
            self.assertEqual(client.get(api.PATH).json()["current"], current)
        self.assertEqual([c.args[1] for c in self.engine.execute.call_args_list], [first, next_job])
        self.assertEqual([c.args[1] for c in self.engine.reconcile.call_args_list], [first, first])

    def test_local_to_remote_after_confirmed_cancel(self):
        self.switch("local", "cancelled")

    def test_remote_to_local_after_confirmed_cancel(self):
        self.switch("remote", "cancelled")

    def test_local_to_remote_after_completion_wins_cancel(self):
        self.switch("local", "completed")

    def test_remote_to_local_after_completion_wins_cancel(self):
        self.switch("remote", "completed")

    def test_local_to_remote_after_running_disconnect(self):
        self.switch("local", "completed", cancel=False)

    def test_remote_to_local_after_running_disconnect(self):
        self.switch("remote", "completed", cancel=False)


class PlacementExecution(unittest.TestCase):
    save = execution.TagExecution.save
    remote = execution.TagExecution.remote

    def setUp(self):
        execution.TagExecution.setUp(self)
        self.jobs = TagJobs(self.catalog)
        self.jobs.authority = ("standalone", "c" * 64)

    def submit(self, number, mode, state):
        request = Start(**dict(self.job, id=f"{number:032x}", mode=mode,
                               device="cuda" if mode == "remote" else "cpu"))
        self.jobs.start(request)
        self.jobs.worker.join(10)
        self.assertFalse(self.jobs.worker.is_alive())
        with self.catalog.open() as db:
            job = lookup(db, request.id)
        self.assertEqual((job["mode"], job["state"]), (mode, state))
        return job

    def renew_remote(self, previous):
        """Provision another generation on the same host, preserving the old ledger."""
        directory = self.root / "renewed"
        directory.mkdir()
        (directory / "pod-known-hosts").write_bytes((previous.directory / "pod-known-hosts").read_bytes())
        (directory / "pod-token").write_text("renewed-fixture")
        settings = json.loads((previous.directory / "pod-v1.json").read_bytes())
        session = replace(previous.session, session_id="6" * 32,
                          generation=previous.session.generation + 1, journal_id="7" * 32)
        self.wire.journal = session.journal_id
        self.wire.remote = "8" * 32
        self.wire.start(dict(session_id=session.session_id, generation=session.generation,
                             device="cuda", entries=settings["tag_spec"]["entries"],
                             profile=execution.validate_profile(self.profile)))
        plan = self.wire.spec.plan
        ref, = pod_client.provision(directory / "pod-jobs.sqlite", session,
                                    [pod_client.Plan(plan.sha256, 1)])
        settings["session"] = asdict(session)
        settings["tag_spec"]["plan"] = asdict(plan)
        (directory / "pod-v1.json").write_text(json.dumps(settings))
        (directory / "pod-lease.json").write_text(json.dumps(
            dict(session=asdict(session), active=True, until=int(time.time()) + 45)))
        self.row["remote"].update(directory=str(directory), ref=ref,
                                  session_sha256=digest(asdict(session)), plan_sha256=plan.sha256)
        self.save()
        return configured_client(directory)

    def test_remote_access_cannot_be_reused_after_local_round_trip(self):
        directory = self.remote()
        previous = configured_client(directory)
        old = self.row["remote"].copy()
        previous.check_owner(old["ref"], "", "", old["plan_sha256"])
        first = self.submit(1, "remote", "completed")
        self.assertTrue(previous.lease.revoked(previous.session))
        self.submit(2, "local", "completed")
        self.assertFalse(previous.lease.active(previous.session))
        routes = list(self.wire.routes)
        self.submit(3, "remote", "failed")
        self.assertEqual(self.wire.routes, routes)
        self.assertEqual(len(self.wire.uploads), 2)

        current = self.renew_remote(previous)
        remote = self.row["remote"]
        fresh = remote["ref"]
        self.assertNotEqual(fresh, old["ref"])
        self.assertNotEqual(remote["plan_sha256"], old["plan_sha256"])
        self.assertTrue(current.lease.active(current.session))
        with self.assertRaises(pod_client.LeasePaused):
            previous.transport.request("GET", "/v1/health")
        current.check_owner(fresh, "", "", remote["plan_sha256"])
        remote["ref"] = old["ref"]
        self.save()
        self.submit(4, "remote", "failed")
        self.assertEqual(self.wire.routes, routes)
        self.assertFalse((current.directory / "tag-execution.claim").exists())
        remote["ref"] = fresh
        self.save()
        self.submit(5, "remote", "completed")
        self.assertEqual(len(self.wire.uploads), 3)
        self.assertEqual(self.wire.routes.count(("POST", "/v1/jobs")), 3)
        self.assertTrue(current.lease.revoked(current.session))
        with self.catalog.open() as db:
            self.assertEqual(lookup(db, first["id"]), first)
        self.server.start.assert_called_once()
        self.server.close.assert_called_once()

    def approved_search(self):
        """Exercise a real pod-only grant against a separate sealed synthetic catalog."""
        catalog = sealed.Catalog(self.root / "search")
        pilots = [digest(["pilot", i]) for i in range(4)]
        self.enterContext(patch.object(sealed.data, "REVEALED_PILOT_IMAGE_SHA256", frozenset(pilots)))
        wire = sealed.SearchArchive()
        wire.environment = sealed.receipts.Environment(
            "fixture", "search.invalid ssh-ed25519 BBBB", 8189, "6" * 32, "7" * 64)
        wire.node = wire.environment.node
        wire.nonces, wire.starts = set(), 0
        wire.session = pod_client.Session(sealed.PROTOCOL, wire.node, "a" * 32, 1, "b" * 32,
                                          "search", 20, 10, int(time.time()) + 300)
        vocabulary = self.profile["tagger"]["labels_sha256"]
        campaign, keys, access, split, run = sealed.prepare(catalog, vocabulary, wire.environment, pilots)
        with catalog.open(True) as db:
            entries = sealed.prep.search_entries(
                db, sealed.data.AccessContext("queue", split, run), campaign, keys,
                node_sha256=wire.node, search_environment=sealed.prep.LiveSearchEnvironment(wire.session, wire))
            seal = sealed.data._split(db, split)["manifest_digest"]
        profiles = (self.profile,)
        plan = sealed.Plan(sealed.PROTOCOL, wire.session.session_id, 1, "search", "search", seal,
                           tuple(e.commitment for e in entries), sealed.manifest.schedule(entries),
                           digest(profiles), sealed.manifest.LIMITS, "d" * 64, vocabulary)
        wire.spec = sealed.Inference(plan, entries, profiles)
        ledger = self.root / "search.sqlite"
        grant = "alice"
        ref, = pod_client.provision(ledger, wire.session, [pod_client.Plan(plan.sha256, 10, grant, run)])
        approval = sealed.Approval(catalog, campaign, keys, {ref: (plan, sealed.grant(plan))}, access)
        client = pod_client.PodClient(ledger, wire.session, wire, wire, approval=approval)
        self.assertEqual(client.call(ref, "submit", grant=grant, run=run)["state"], "completed")
        self.assertEqual(wire.starts, 1)
        return campaign.requests[0], wire.session, ref, grant, run

    def test_local_to_remote_rechecks_role_and_approval_before_upload(self):
        preparation, search, search_ref, grant, run = self.approved_search()
        case = evaluation.EvaluationFixtureTest()
        self.addCleanup(case.doCleanups)
        case.setUp()
        roles = [(search, search_ref)]
        for plan, grants, node in (
            (preparation.plan, sealed.grant(preparation.plan), preparation.challenge.node_sha256),
            (case.plan, case.fixture.grants, digest("evaluation node")),
        ):
            self.assertEqual(authorize((plan,), grants), {plan.sha256: plan})
            session = replace(search, role=plan.role, session_id=plan.session_id, node=node,
                              generation=plan.generation, journal_id=digest(plan.role)[:32])
            ledger = self.root / f"{plan.role}.sqlite"
            ref, = pod_client.provision(ledger, session, [pod_client.Plan(plan.sha256, 1)])
            pod_client.PodClient(ledger, session, None, None).check_owner(ref, "", "", plan.sha256)
            roles.append((session, ref))

        self.submit(1, "local", "completed")
        directory = self.remote()
        config = directory / "pod-v1.json"
        original = config.read_bytes()
        settings = json.loads(original)
        remote = self.row["remote"]
        approved = remote.copy()
        routes = list(self.wire.routes)
        client = configured_client(directory)
        client.check_owner(approved["ref"], "", "", approved["plan_sha256"])
        for ref, owner, bound_run in ((search_ref, grant, run), (approved["ref"], grant, run),
                                      (approved["ref"], grant, ""), (approved["ref"], "", run)):
            with self.subTest(ref=ref, grant=owner, run=bound_run), self.assertRaises(pod_client.Denied):
                client.call(ref, "submit", grant=owner, run=bound_run)
        for number, (session, _) in enumerate(roles, 2):
            with self.subTest(role=session.role), patch.object(execution.engine, "configured_client") as connect:
                settings["session"] = asdict(session)
                config.write_text(json.dumps(settings))
                # Keep the digest consistent: a stale hash must not mask a missing role check.
                remote["session_sha256"] = digest(settings["session"])
                self.save()
                self.submit(number, "remote", "failed")
                connect.assert_not_called()
        config.write_bytes(original)
        remote.update(approved)
        for number, (session, ref) in enumerate(roles, 5):
            with self.subTest(previous_owner=session.role):
                remote["ref"] = ref
                self.save()
                self.submit(number, "remote", "failed")
        self.assertEqual(self.wire.routes, routes)
        self.assertFalse((directory / "tag-execution.claim").exists())
        remote.update(approved)
        self.save()
        self.submit(8, "remote", "completed")
        self.assertEqual(len(self.wire.uploads), 2)
        self.server.start.assert_called_once()
