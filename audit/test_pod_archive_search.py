"""Real sealed Manager catalog and archive consumer, synthetic pod, no sockets."""
import asyncio
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import hmac
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor
from audit.pod_session import Portion
from audit.pod_session_manager import ManagerOperator, Materials
from audit.test_optimizer_store import plan as baseline, versions
from audit.test_pod_archive import counters, full_row
from manager import optimizer_data as data, pod_client, pod_preparation as prep
from manager.catalog import Catalog
from manager.optimizer_api import OptimizerAccess
from manager.optimizer_store import OptimizerStore
from manager.pod_api import Approval
from manager.pod_preparation_groups import Candidate, Inventory, Post, Prior, inventory_receipt
from wdv3_server import inference_export as wire, manifest, receipts
from wdv3_server.archive_stream import V2, Writer
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.inference import Inference


def grant(plan):
    return dict(protocol=PROTOCOL, session_id=plan.session_id, generation=1, role=plan.role, plans=[plan.sha256])


def prepare(catalog, vocabulary, search, pilots):
    posts = tuple(Post(i, None, f"{i:032x}") for i in range(1, 144))
    prior = tuple(Prior(p.md5, digest(["old", i]), digest(["pixel", i]), p.id if i < 12 else None,
                        pilots[i] if i < len(pilots) else None) for i, p in enumerate(posts[:14]))
    candidates = tuple(Candidate(p.id, manifest.Original(p.md5, digest(p.id), 4, "png", 2, 1, p.md5),
                                 digest(["label", p.id])) for p in posts[14:])
    source = inventory_receipt(posts, prior, candidates, vocabulary)
    inventory = Inventory(posts, prior, candidates, vocabulary, digest(source))
    env = receipts.Environment("fixture", "prep.invalid ssh-ed25519 AAAA", 8189, "4"*32, "5"*64)
    isolation = prep.Isolation(inventory.commitment, (env, env), search, True)
    campaign = prep.Campaign.build(inventory, [
        (f"{i:032x}", 1, receipts.Challenge(f"{i+10:032x}", env.node, "2"*64, "3"*64,
                                          isolation.evidence_sha256, env.commitment)) for i in (1, 2)])
    keys = (b"A"*32, b"B"*32)
    hashes = [hashlib.sha256(k).hexdigest() for k in keys]
    audit = prep.audit_payload(source, isolation, [s.plan.sha256 for s in campaign.requests], hashes)
    with catalog.open(True) as db:
        data._register_pixels(db, [dict(image_sha256=h, pixel_sha256=prior[i].pixel_sha256)
                                   for i, h in enumerate(pilots)])
        prep.provision(db, campaign, inventory_sha256=inventory.commitment,
                       grants=[grant(s.plan) for s in campaign.requests], key_hashes=hashes,
                       inventory_receipt=source, isolation=isolation, operator_key=b"O"*32,
                       audit_mac=hmac.digest(b"O"*32, audit, "sha256").hex())
        args = db, campaign, keys
        for i, spec in enumerate(campaign.requests):
            frames = [dict(ref=e.ref, image_sha256=e.image_sha256, pixel_sha256=digest(e.image_sha256),
                           width=2, height=1, size=e.size, status="verified", format="PNG") for e in spec.entries]
            payload = dict(spec.header(), frames=frames)
            job = f"{i+20:032x}"
            envelope = dict(job_id=job, plan_sha256=spec.plan.sha256,
                            result=dict(payload, mac=receipts.mac(keys[i], payload)))
            prep.import_receipt(*args, i, job_id=job, envelope=envelope)
        split = prep.seal_split(*args, isolation, expected_plan_sha256=digest(prep.plan_split(*args)))
    base = baseline()
    profile = OptimizerStore(catalog).save_profile(base["profile"])
    policy = dict(split_id=split, token_sha256="b"*64, versions=versions(), pod_only=True,
                  profile_id=profile["id"], **{k: base[k] for k in ("hypothesis", "bounds", "metric", "budget")})
    (catalog.data / "optimizer-access.json").write_text(json.dumps(
        dict(schema_version=1, operator_token_sha256="a"*64, grants={"alice": policy})))
    access = OptimizerAccess(catalog)
    return campaign, keys, access, split, access.create_run("alice")


class Reply(io.BytesIO):
    status = 200

    @property
    def length(self):
        return len(self.getbuffer()) - self.tell()

    def getheader(self, name):
        return wire.MEDIA if name == "Content-Type" else None


class SearchArchive(unittest.TestCase):
    def active(self, session):
        return session == self.session and LowRamMonitor().preflight()["ok"]

    def _exchange(self, method, path, headers, blocks, size, seconds):
        self.assertEqual((method, path), ("POST", "/v1/environment"))
        request = json.loads(b"".join(blocks))
        self.assertNotIn(request["nonce"], self.nonces)
        self.nonces.add(request["nonce"])
        return dict(request, environment=asdict(self.environment))

    def request(self, method, path, body=b"", key=""):
        if path == "/v1/health":
            return dict(**self.session.identity(), protocol=PROTOCOL, ready=True)
        job = "f"*32
        if path == "/v1/jobs":
            self.assertEqual(method, "POST")
            self.starts += 1
            n = len(self.spec.entries)
            return dict(job_id=job, state="completed", total=n, completed=n)
        self.assertEqual((method, path), ("GET", f"/v1/jobs/{job}/result"))
        return dict(job_id=job, plan_sha256=self.spec.plan.sha256, result=self.link)

    @contextmanager
    def response(self, method, path, headers, blocks, size, seconds):
        self.assertEqual((method, path), ("GET", "/v1/jobs/" + "f"*32 + "/archive"))
        fields = dict(line.split(": ") for line in headers.splitlines())
        offset = int(fields["X-Archive-Offset"])
        self.offsets.append(offset)
        packets = wire.blocks(self.archive, self.link["size"], offset)
        with Reply() as reply:
            for i, packet in enumerate(packets):
                if offset == 0 and i == 16:
                    reply.write(packet[:-1])
                    break
                reply.write(packet)
            reply.seek(0)
            yield reply

    def test_operator_resume_sealed_search(self):
        LowRamMonitor().preflight()
        root = Path(self.enterContext(TemporaryDirectory()))
        labels = root / "labels.csv"
        labels.write_bytes(b"name,category\nbow,0\n")
        vocabulary = hashlib.sha256(labels.read_bytes()).hexdigest()
        catalog = Catalog(root / "manager")
        pilots = [digest(["pilot", i]) for i in range(4)]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256", frozenset(pilots)))
        self.environment = receipts.Environment("fixture", "search.invalid ssh-ed25519 BBBB", 8189, "6"*32, "7"*64)
        self.node = self.environment.node
        self.session = pod_client.Session(PROTOCOL, self.node, "a"*32, 1, "b"*32, "search",
                                          20, 10, int(time.time()) + 300)
        self.nonces, self.offsets, self.starts = set(), [], 0
        campaign, keys, access, split, run = prepare(catalog, vocabulary, self.environment, pilots)
        with catalog.open(True) as db:
            scope = data.AccessContext("queue", split, run)
            entries = prep.search_entries(db, scope, campaign, keys, node_sha256=self.node,
                                          search_environment=prep.LiveSearchEnvironment(self.session, self))
            seal = data._split(db, split)["manifest_digest"]
        profiles = tuple(dict(schema_version=1, name=f"fixture{i}", detectors=[],
                              tagger=dict(model="vit", weights_sha256="a"*64, labels_sha256=vocabulary),
                              full=dict(gen_threshold=threshold, char_threshold=.7))
                         for i, threshold in enumerate((.3, .4, .5)))
        plan = Plan(PROTOCOL, self.session.session_id, 1, "search", "search", seal,
                    tuple(e.commitment for e in entries), manifest.schedule(entries), digest(profiles),
                    manifest.LIMITS, "d"*64, vocabulary)
        self.spec = Inference(plan, entries, profiles)
        self.archive = root / "pod.jsonl"
        with self.archive.open("w", encoding="utf-8", newline="\n") as out:
            writer = Writer(out)
            writer.section("header", dict(schema=V2, **asdict(self.spec)))
            for i, entry in enumerate(entries):
                if i % 16 == 0:
                    LowRamMonitor().preflight()
                for j in range(len(profiles)):
                    row = full_row(self.spec, i, j)
                    row["identity"]["pixel_sha256"] = digest(entry.image_sha256)
                    writer.row(row)
            writer.section("end", dict(end=plan.sha256, counters=[counters(len(entries)), counters(0), counters(0)]))
        with self.archive.open("rb") as stream:
            self.link = dict(schema=V2, archive=plan.sha256, size=self.archive.stat().st_size,
                             sha256=hashlib.file_digest(stream, "sha256").hexdigest())
        self.assertGreater(self.link["size"], manifest.MIB)
        ledger = root / "ledger"
        ref, = pod_client.provision(ledger, self.session, [pod_client.Plan(plan.sha256, 10, "alice", run)])
        approval = Approval(catalog, campaign, keys, {ref: (plan, grant(plan))}, access)
        client = pod_client.PodClient(ledger, self.session, self, self, approval=approval)
        for action in ("submit", "result"):
            self.assertEqual(client.call(ref, action, grant="alice", run=run)["state"], "completed")
        portion = Portion(self.session, plan, ref, "alice", run, 4*manifest.MIB)
        output = root / "operator"
        materials = Materials(root, self.spec, {}, labels, output, V2, plan.versions_sha256)
        operator = ManagerOperator(None, {plan.sha256: materials}, catalog, access)

        def consume():
            return asyncio.run(operator.archive(client, portion, self.session.deadline))

        with self.assertRaises(ConnectionError):
            consume()
        final = output / plan.sha256
        self.assertFalse(final.exists())
        client.approval = replace(approval, keys=keys[::-1])
        with self.assertRaises(ValueError):
            consume()
        self.assertEqual(self.offsets, [0])
        client.approval = approval
        pin = consume()
        receipt = json.loads((final / "receipt.json").read_bytes())
        self.assertEqual(pin, digest(receipt))
        self.assertEqual(receipt["link"], self.link)
        self.assertEqual([r["end"] for r in receipt["ranges"]], list(plan.ends))
        previous = receipt["pin"]
        with (final / "archive.jsonl").open("rb") as stream:
            for item in receipt["ranges"]:
                self.assertEqual(item["previous"], previous)
                self.assertEqual(item["inputs"], digest(plan.inputs[item["start"]:item["end"]]))
                stream.seek(item["offset"])
                self.assertEqual(item["sha256"], hashlib.sha256(stream.read(item["stop"]-item["offset"])).hexdigest())
                previous = digest(item)
        self.assertEqual(receipt["head"], previous)
        self.assertEqual(consume(), pin)
        with (final / "archive.jsonl").open("r+b") as stream:
            stream.write(b"!")
        with self.assertRaises(pod_client.Denied):
            consume()
        self.assertEqual((self.starts, self.offsets, receipt["reserved_cost"]), (1, [0, manifest.MIB], 10))


if __name__ == "__main__":
    unittest.main()
