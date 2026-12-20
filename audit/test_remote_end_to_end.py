"""Offline pilot: only the provider, SSH transport, hardware and networks are fixtures."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from audit import remote_ssh as ssh, remote_import_cli as controller
from audit.remote_package import CONFIG_PINS, build_package, canonical
from audit.remote_rental import GPU, Rental, digest, locked
from audit.test_remote_package import fixture, sha
from audit.test_remote_rental import Fake, P
from audit.test_optimizer_queue import change
from audit.test_optimizer_store import plan
from manager.catalog import Catalog
from manager.optimizer_queue import LocalWorker, OptimizerQueue
from manager.optimizer_store import OptimizerStore
from Scripts.artifact_store import ArtifactStore
from Scripts.remote_snapshot import snapshot


class Node:
    def __init__(self, path):
        self.path = path
        path.mkdir()
        self.active = False
        self.live_reads = 0
        self.final_reads = 0

    @asynccontextmanager
    async def connect(self, *args, **kwargs):
        assert kwargs["client_factory"]().validate_host_public_key(
            None, None, None, self.get_server_host_key())
        yield self

    def get_server_host_key(self):
        return NS(get_fingerprint=lambda kind: "fixture")

    @asynccontextmanager
    async def start_sftp_client(self):
        yield self

    async def makedirs(self, path, **kwargs):
        (self.path/path).mkdir(parents=True, **kwargs)

    async def posix_rename(self, src, dest):
        (self.path/src).replace(self.path/dest)

    async def lstat(self, name):
        st = (self.path/name).lstat()
        return NS(permissions=st.st_mode, size=st.st_size)

    @asynccontextmanager
    async def open(self, name, mode):
        with (self.path/name).open(mode) as stream:
            async def write(data):
                return stream.write(data)

            async def read(size):
                if self.active and "/objects/" in name:
                    self.live_reads += 1
                    (self.path/name.split("/")[0]/"first-read").touch()
                if not self.active and name.endswith("cuda.jsonl"):
                    self.final_reads += 1
                return stream.read(size)
            yield NS(read=read, write=write)

    async def run(self, cmd, *, input, check, timeout):
        data = json.loads(input)
        if cmd == ssh.HASH:
            if isinstance(data, dict):
                scope = {}
                exec(ssh.CODE_GUARD, scope)
                _, checked = scope["verified_sources"](self.path/data["root"], data["code"])
                result = {data["root"]+"/code/"+k: sha(v) for k,v in checked.items()}
            else:
                result = {k: sha((self.path/k).read_bytes()) for k in data if (self.path/k).exists()}
        elif cmd == ssh.SYNTHETIC:
            raw = bytes.fromhex(data)
            result = sha(raw[15:21]+raw[27:33])
        elif cmd == ssh.PROBE:
            lock = self.path/data["root"]/"code/audit/remote_package_linux.lock"
            packages = dict(s.split("==") for s in lock.read_text().splitlines() if s and s[0] != "#")
            result = self.runtime = dict(platform="linux", python="3.11", cuda="12.6", versions=packages,
                                         arch="x86_64", device="cuda", devices=1, gpu="NVIDIA GeForce RTX 3060",
                                         ram_mib=16000, vram_mib=12000, synthetic=sum(i*(i^3) for i in range(16)))
        else:
            root = self.path / ("wdv3-" + data["binding"]["package_sha256"])
            self.active = True
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-B", str(Path(__file__).with_name("remote_import_fixture.py")),
                cwd=root, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
            try:
                out, _ = await asyncio.wait_for(child.communicate(canonical([data, CONFIG_PINS, self.runtime])), timeout)
                assert child.returncode == 0, out
                result = json.loads(out)
            finally:
                if child.returncode is None:
                    child.kill()
                    await child.wait()
                self.active = False
        return NS(stdout=json.dumps(result))


class Offline(unittest.TestCase):
    def test_pilot(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (base/"sitecustomize.py").write_text("""
import sys
def deny(event, args):
    if event in ('socket.connect', 'socket.sendto', 'socket.getaddrinfo'):
        raise AssertionError(event)
sys.addaudithook(deny)
""")
        self.enterContext(patch.dict(os.environ, PYTHONPATH=str(base), HF_HUB_OFFLINE="1",
                                     YOLO_OFFLINE="true", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        job, search = fixture(base, case=self)
        job["baseline_profile"]["tagger"]["preprocess"] = {"input_size": [3, 384, 384]}
        steps = json.loads((base/"preprocess.json").read_bytes())["test"]
        for op in steps[:3]:
            op["size"] = 384
        steps[-1].update(mean=[.5]*3, std=[.5]*3)
        prep = canonical(dict(test=steps, val=steps))
        (base/"preprocess.json").write_bytes(prep)
        CONFIG_PINS["preprocess.json"] = sha(prep)
        directory = base/"bundle"
        pin = build_package(directory, pilot=job)["plan_sha256"]
        manifest = json.loads((directory/"plan.json").read_bytes())
        node = Node(base/"node")
        transport = NS(SSHClient=object, connect=node.connect, import_known_hosts=lambda _: ())
        provider = Fake()
        now = int(time.time())
        rental = Rental(GPU(provider, prefix_matches=lambda x: x == "fixture"), base/"db", lambda: now)
        self.enterContext(locked(rental.path.with_suffix(".nonce.lock")))
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            rental._watch_cycle("nonce")
        terms = rental.terms("create", replace(P, work_s=900, budget_kop=500))
        rental.apply(terms, "create " + digest(terms))
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            rental._watch_cycle("nonce")
        previous = base/"previous"
        previous.write_bytes(b"".join(canonical(dict(event=e, plan_digest="a"*64))+b"\n"
                                      for e in ("warmup_started", "warmup_interrupted")))
        store = ArtifactStore(base, base/"local")
        with rental.guard(), patch.dict(sys.modules, asyncssh=transport), \
                patch("audit.remote_cuda_control.Rental", return_value=rental):
            receipt = asyncio.run(ssh.deliver(directory, pin, host="host", port=22, user="root",
                                  key="fixture", fingerprint="fixture", approve=lambda terms: True,
                                  rental=rental, job=job))
            receipt_file = base/"receipt"
            receipt_file.write_bytes(canonical(receipt))
            options = dict(directory=directory, key=receipt_file, job=job, receipt_file=receipt_file,
                           approval=receipt["approval_sha256"], previous_journal=previous,
                           previous_plan="a"*64, expires=now+800, store_path=store.root)
            preview = asyncio.run(controller.run(**options, confirmation=None))
            done = asyncio.run(controller.run(**options, confirmation=preview["confirm_sha256"]))
            self.assertGreaterEqual(node.final_reads, 2)
            with patch("audit.remote_import_cli.Rental", return_value=rental), \
                    patch.object(node, "run", side_effect=AssertionError("read only")):
                recovered = asyncio.run(controller.run(**options, pull_only=True,
                                                        confirmation=preview["confirm_sha256"]))
                self.assertEqual(recovered["remote_snapshot"], done["remote_snapshot"])
            oracle = json.loads((node.path/receipt["root"]/"oracle.json").read_bytes())
        self.assertEqual(provider.calls, ["create", "stop"])
        shutil.rmtree(node.path)
        shutil.rmtree(directory)
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("offline")))
        ref = done["remote_snapshot"]
        data = snapshot(store, ref, verify=True)
        self.assertEqual(data["approval"], preview["confirm_sha256"])
        self.assertTrue(data["parents"])
        self.assertGreater(node.live_reads, 0)
        db = OptimizerStore(Catalog(job["catalog"]))
        for letter in [*"ABCDEF", None]:
            worker = LocalWorker(sys.executable, **job["settings"], store_path=store.root, attempt_seconds=90,
                                 mode="reuse_only", verify_versions=True, remote_snapshot=ref if letter else None)
            queue = OptimizerQueue(db, worker)
            profile = manifest["profiles"][letter or "E"]
            request = dict(plan(), profile=dict(profile, full=dict(profile["full"], gen_threshold=.4)),
                           snapshot=search)
            request["bounds"]["detectors"] = ["person", "face"]
            request["hypothesis"]["targets"]["detectors"] = ["person"]
            request["hypothesis"]["changes"] = change(.15)
            request["budget"].update(max_seconds=100, max_candidates=4, max_attempts=4, max_cost=0)
            run = db.create_run(request, split_id=job["split"], versions=worker.current_versions())["id"]
            queue.enqueue(run, [change(.15)])
            status = queue.advance(run)
            attempt = status["items"][0]["attempt"]
            result = json.loads((queue.root/attempt/"receipt.json").read_bytes())
            self.assertEqual(status["items"][0]["state"], "completed" if letter else "failed",
                             (status, result.get("detail")))
            self.assertEqual(result["complete"], bool(letter))
            report = result["report"]
            self.assertFalse(any(report["costs"]["model_calls"].values()))
            if not letter:
                self.assertEqual(result["reason"], "incomplete_evidence")
                continue
            self.assertEqual(len(report["frames"]), 4)
            for f, remote in zip(search["frames"], manifest["frames"], strict=True):
                before = oracle[letter]["frames"][remote["id"]]
                after = report["frames"][f["id"]]
                for field in ("merged_tags", "regions", "parity"):
                    self.assertEqual(before[field], after[field], (letter, field))
                self.assertEqual({s["name"] for s in before["geometry"]["yolo"]},
                                 {s["name"] for s in after["geometry"]["yolo"]})
                self.assertTrue(after["merged_tags"]["general"])
        self.assertEqual(snapshot(store, ref, verify=True), data)
