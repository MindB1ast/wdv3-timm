"""Synthetic comparison against historical cohort grouping and Manager's raster path."""
import hashlib
import hmac
import io
import json
import secrets
import sqlite3
import tempfile
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from audit import cohort_originals as old
from audit.test_optimizer_store import plan, versions
from manager import optimizer_data as data, optimizer_store, pod_preparation as pod
from manager.catalog import Catalog
from manager.pod_client import Session
from manager.optimizer_contract import digest
from manager.pod_preparation_groups import Candidate, Inventory, Post, Prior, inventory_receipt
from wdv3_server.contract import PROTOCOL, Plan
from wdv3_server.journal import RESULT_LIMIT, encode_result
from wdv3_server.manifest import LIMITS, Memory, Original, schedule
from wdv3_server.prepare import prepare_adapter
from wdv3_server.receipts import Challenge, Environment


def png(index, salt):
    with io.BytesIO() as raw, Image.new("RGB", (2, 1), (index % 256, index // 256, 3)) as img:
        info = PngImagePlugin.PngInfo()
        info.add_text("salt", str(salt))
        img.save(raw, "PNG", pnginfo=info)
        return raw.getvalue()


def md5(raw):
    return hashlib.md5(raw, usedforsecurity=False).hexdigest()


def grant(p):
    return dict(protocol=PROTOCOL, role=p.role, generation=p.generation, session_id=p.session_id, plans=[p.sha256])


class SealTest(unittest.TestCase):
    def setup_campaign(self, count):
        work = self.enterContext(tempfile.TemporaryDirectory())
        trusted = self.enterContext(Catalog(Path(work) / "old").open(True))
        db = self.enterContext(Catalog(Path(work) / "new").open(True))
        pilots = [png(i, "blind") for i in range(1, 5)]
        hashes = [hashlib.sha256(raw).hexdigest() for raw in pilots]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256", frozenset(hashes)))
        data.register_pilot_pixels(trusted, pilots)
        posts, prior, candidates, rows, images = [], [], [], [], {}
        for i in range(1, 15):
            raw = png(i, "original")
            ident = data.image_identity(raw)
            prior.append(Prior(md5(raw), ident["image_sha256"], ident["pixel_sha256"],
                               i if i <= 12 else None, hashes[i - 1] if i <= 4 else None))
            if i <= 12:
                posts.append(Post(i, None, md5(raw)))
        posts.append(Post(90, 1, md5(b"excluded parent")))
        for i in range(100, 100 + count):
            color = {101: 2, 103: 102, 105: 104}.get(i, i)
            raw = png(color, i)
            images[f"{i}.png"] = raw
            ident = data.image_identity(raw)
            label = digest(["label", 102 if i == 103 else i])
            posts.append(Post(i, {100: 90, 106: 101, 109: 108}.get(i), md5(raw)))
            original = Original(f"{i:032x}", ident["image_sha256"], len(raw), "png", 2, 1)
            candidates.append(Candidate(i, original, label))
            rows.append(dict(post_id=i, file_sha256=ident["image_sha256"], pixel_sha256=ident["pixel_sha256"],
                             label_sha256=label, md5=md5(raw)))
        source = inventory_receipt(posts, prior, candidates, digest("vocab"))
        inventory = Inventory(tuple(posts), tuple(prior), tuple(candidates), digest("vocab"), digest(source))
        groups = old.groups([asdict(p) for p in posts], range(1, 13),
                            [dict(asdict(p), file_sha256=p.image_sha256) for p in prior], rows)
        reasons = old.decisions(dict(reasons={str(c.post_id): "candidate" for c in candidates}), rows, groups)
        legacy = dict(schema_version=1, vocabulary_sha256=inventory.vocabulary_sha256,
                      frames=[dict(id=f"{c.post_id}.png", label_status="unverified", label_sha256=c.label_sha256,
                                   group=str(groups[c.post_id]), image_sha256=c.original.image_sha256)
                              for c in candidates if reasons[str(c.post_id)] == "verified"])
        baseline = data.plan_split(trusted, legacy, load_image=images.__getitem__, seed="959816", closed_fraction=.2)
        prep = Environment("operator", "pod1 ssh-ed25519 YWJj", 8189, "a" * 32, digest("volume A"))
        search = Environment("operator", "pod2 ssh-ed25519 eHl6", 8189, "b" * 32, digest("volume B"))
        self.isolation = pod.Isolation(inventory.commitment, (prep,) * ((count + 127) // 128), search, True)
        sessions = [(secrets.token_hex(16), 1, Challenge(secrets.token_hex(16), env.node,
                     digest("code"), digest("versions"), self.isolation.evidence_sha256, env.commitment))
                    for env in self.isolation.prepare]
        campaign = pod.Campaign.build(inventory, sessions)
        envelopes, keys = [], []
        for spec in campaign.requests:
            p, challenge = spec.plan, spec.challenge
            key = secrets.token_bytes(32)
            executor, accept = prepare_adapter(spec, key=key, runtime=challenge, available=lambda: Memory(2 << 30, 0),
                                              upload=lambda ref: io.BytesIO(images[f"{int(ref, 16)}.png"]))
            receipt = accept(p, executor(p, lambda _: None, lambda: False))
            job = secrets.token_hex(16)
            self.assertLessEqual(len(encode_result(job, p.sha256, receipt)), RESULT_LIMIT)
            envelopes.append(dict(job_id=job, plan_sha256=p.sha256, result=receipt))
            keys.append(key)
        for func in ("manager.optimizer_data.image_identity", "PIL.Image.open", "PIL.Image.Image.load"):
            self.enterContext(patch(func, side_effect=AssertionError("client decoded pixels")))
        pod.copy_pilots(db, trusted)
        hashes = [hashlib.sha256(k).hexdigest() for k in keys]
        operator_key = secrets.token_bytes(32)
        payload = pod.audit_payload(source, self.isolation, [s.plan.sha256 for s in campaign.requests], hashes)
        config = dict(inventory_sha256=inventory.commitment, grants=[grant(s.plan) for s in campaign.requests],
                      key_hashes=hashes, inventory_receipt=source, isolation=self.isolation, operator_key=operator_key,
                      audit_mac=hmac.digest(operator_key, payload, "sha256").hex())
        for change in (dict(audit_mac="0" * 64), dict(inventory_receipt=dict(source, prior=[])),
                       dict(isolation=replace(self.isolation, search=replace(prep, ssh_user="other")))):
            with self.assertRaises(data.SplitError):
                pod.provision(db, campaign, **(config | change))
        pod.provision(db, campaign, **config)
        self.args = db, campaign, tuple(keys)
        self.envelopes = envelopes
        self.expected = (*baseline, reasons)

    def import_one(self, index, **changes):
        env = self.envelopes[index]
        pod.import_receipt(*self.args, index, job_id=env["job_id"], envelope=dict(env, **changes))

    def test_exact_coverage_and_search(self):
        self.setup_campaign(297)
        db, campaign, keys = self.args
        self.assertEqual([len(s.entries) for s in campaign.requests], [128, 128, 41])
        for s in campaign.requests:
            self.assertEqual(pod.authorize_prepare(*self.args, node_sha256=s.challenge.node_sha256,
                                                   plan=s.plan, grant=grant(s.plan)), s.entries)
        with self.assertRaises(ValueError):
            pod.authorize_prepare(*self.args, node_sha256=self.isolation.search.node, plan=s.plan, grant=grant(s.plan))
        with self.assertRaises(ValueError):
            pod.authorize_prepare(*self.args, node_sha256=s.challenge.node_sha256, plan=s.plan,
                                  grant=dict(grant(s.plan), protocol="wdv3-search-batch-v2"))
        with self.assertRaises(ValueError):
            pod.authorize_prepare(db, campaign, keys[::-1], node_sha256=s.challenge.node_sha256,
                                  plan=s.plan, grant=grant(s.plan))
        with self.assertRaises(ValueError):
            pod.authorize_prepare(db, replace(campaign, requests=campaign.requests[:-1]), keys[:-1],
                                  node_sha256=s.challenge.node_sha256, plan=s.plan, grant=grant(s.plan))
        self.import_one(1)
        duplicate = self.envelopes[1]["job_id"]
        with self.assertRaises(sqlite3.IntegrityError):
            pod.import_receipt(*self.args, 0, job_id=duplicate, envelope=dict(self.envelopes[0], job_id=duplicate))
        db.commit()
        db.execute("BEGIN IMMEDIATE")
        self.assertEqual(db.execute("SELECT COUNT(*) FROM pod_prepare_consumed").fetchone()[0], 1)
        self.import_one(0)
        with self.assertRaises(ValueError):
            pod.plan_split(*self.args)
        with self.assertRaises(ValueError):
            self.import_one(1)
        self.import_one(2)
        actual = pod.plan_split(*self.args)
        self.assertEqual(actual, self.expected)
        for bad in (replace(self.isolation, isolated=False), replace(self.isolation, search=self.isolation.prepare[0])):
            with self.assertRaises(ValueError):
                pod.seal_split(*self.args, bad, expected_plan_sha256=digest(actual))
        split = pod.seal_split(*self.args, self.isolation, expected_plan_sha256=digest(actual))
        baseline = plan()
        baseline["snapshot"] = data.search_snapshot(db, split)
        run = optimizer_store.create_run(db, baseline, split_id=split, versions=versions())["id"]
        access = data.AccessContext("queue", split, run)
        args = db, access, campaign, keys
        node = self.isolation.search.node
        session = Session(PROTOCOL, node, secrets.token_hex(16), 1, secrets.token_hex(16), "search",
                          10, 1, int(time.time()) + 600)

        class Probe:
            def __init__(self, environment):
                self.node = environment.node
                self.environment = environment
                self.last = None
                self.replay = False

            def _exchange(self, method, path, headers, chunks, size, timeout):
                if not self.replay:
                    self.last = dict(json.loads(chunks[0]), environment=asdict(self.environment))
                return self.last

        probe = Probe(self.isolation.search)
        live = pod.LiveSearchEnvironment(session, probe)
        options = dict(node_sha256=node, search_environment=live)
        entries = pod.search_entries(*args, **options)
        self.assertEqual({e.ref for e in entries}, {r for _, r in data._frames(db, split, "search")})
        self.assertFalse({e.ref for e in entries} & {r for _, r in data._frames(db, split, "closed")})
        p = Plan(PROTOCOL, session.session_id, 1, "search", "search", data._split(db, split)["manifest_digest"],
                 tuple(e.commitment for e in entries), schedule(entries), digest("profiles"), LIMITS, digest("versions"),
                 campaign.inventory.vocabulary_sha256)
        self.assertEqual(pod.authorize_search(*args, **options, plan=p, grant=grant(p)), entries)
        probe.replay = True
        with self.assertRaises(ValueError):
            pod.authorize_search(*args, **options, plan=p, grant=grant(p))
        probe.replay = False
        for change in (dict(volume_id=self.isolation.prepare[0].volume_id), dict(boot_id="1" * 32)):
            probe.environment = replace(self.isolation.search, **change)
            self.assertEqual(probe.environment.node, node)
            with self.assertRaises(ValueError):
                pod.search_entries(*args, **options)
            with self.assertRaises(ValueError):
                pod.authorize_search(*args, **options, plan=p, grant=grant(p))
        probe.environment = self.isolation.search
        with self.assertRaises(ValueError):
            pod.search_entries(*args, node_sha256=node, search_environment=self.isolation.search)
        for bad in (replace(p, inputs=p.inputs[::-1]), replace(p, role="evaluate", partition="closed"),
                    replace(p, split_sha256=digest("foreign")), replace(p, generation=2)):
            with self.assertRaises(ValueError):
                pod.authorize_search(*args, **options, plan=bad, grant=grant(bad))
        for bad in (replace(access, surface="api"), replace(access, run_id="foreign")):
            with self.assertRaises(ValueError):
                pod.search_entries(db, bad, campaign, keys, **options)
        with self.assertRaises(ValueError):
            pod.search_entries(*args, node_sha256=digest("prep"), search_environment=live)
        with self.assertRaises(ValueError):
            data._claim_closed_snapshot(db, replace(access, surface="evaluation"), load_image=self.fail)
        self.assertFalse(db.execute("SELECT 1 FROM optimizer_split_reveals").fetchone())
        with self.assertRaises(ValueError):
            data.verify_search_input(db, access, load_image=self.fail)
        db.execute("UPDATE pod_prepare_consumed SET receipt_sha256='broken'")
        with self.assertRaises(ValueError):
            data.search_snapshot(db, split)

    def test_foreign_receipt_rejected_before_nonce_consumption(self):
        self.setup_campaign(256)
        db, campaign, _ = self.args
        # Keep job and plan 0 intact; only the signed receipt comes from batch 1.
        with self.assertRaises(ValueError):
            self.import_one(0, result=self.envelopes[1]["result"])
        self.assertFalse(db.execute("SELECT 1 FROM pod_preparation_batches").fetchone())

        # The nonce ledger is created lazily. Both originals must still be usable.
        self.import_one(0)
        self.import_one(1)
        self.assertCountEqual(
            [tuple(row) for row in db.execute("SELECT nonce,plan_sha256 FROM pod_prepare_consumed")],
            [(s.challenge.nonce, s.plan.sha256) for s in campaign.requests],
        )

    def test_invalid_facts_pins_and_minimum(self):
        self.setup_campaign(15)
        db, campaign, keys = self.args
        for change in (dict(result={"simulated": True}), dict(job_id="a" * 32),
                       dict(result=dict(self.envelopes[0]["result"], mac="0" * 64)),
                       dict(result={"padding": "Я" * 30720})):
            with self.assertRaises(ValueError):
                self.import_one(0, **change)
        self.assertFalse(db.execute("SELECT 1 FROM pod_preparation_batches").fetchone())
        self.import_one(0)
        spec = campaign.requests[0]
        with self.assertRaises(ValueError):
            pod.authorize_prepare(*self.args, node_sha256=spec.challenge.node_sha256, plan=spec.plan, grant=grant(spec.plan))
        with self.assertRaises(ValueError):
            pod.plan_split(*self.args)
        with self.assertRaises(ValueError):
            pod.plan_split(db, campaign, (secrets.token_bytes(32),))
        inventory = campaign.inventory
        with self.assertRaises(ValueError):
            pod.plan_split(db, replace(campaign, inventory=replace(inventory, prior=inventory.prior[:-1])), keys)
        with self.assertRaises(ValueError):
            pod.plan_split(db, replace(campaign, inventory=replace(inventory, posts=inventory.posts[:-1])), keys)

    def test_isolation_is_not_an_ssh_username(self):
        env = Environment("first", "host ssh-ed25519 YWJj", 8189, "a" * 32, digest("disk"))
        other = Environment("second", "other ssh-ed25519 eHl6", 8189, "b" * 32, digest("other"))
        self.assertTrue(env.separate_from(other))
        for same in (replace(env, ssh_user="second"), replace(other, volume_id=env.volume_id),
                     replace(other, boot_id=env.boot_id), replace(other, host_pin="other ssh-ed25519 YWJj")):
            self.assertNotEqual(env.node, same.node)
            self.assertFalse(env.separate_from(same))
