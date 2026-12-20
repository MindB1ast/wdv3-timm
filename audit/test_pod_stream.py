"""Tiny v2 framing/import tests. No raster, model or FastAPI server."""
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor
from Scripts.optimizer_parity import frame_signature
from audit.test_pod_archive import full_row
from manager.optimizer_contract import digest as content_hash
from manager.pod_archive_check import _evidence_hash, validate
from manager.pod_client import Denied
from wdv3_server.archive_stream import PodRecords, V2, Writer
from wdv3_server.contract import Plan, PROTOCOL, digest
from wdv3_server.inference import Inference
from wdv3_server.manifest import LIMITS, Original, RESERVE
from wdv3_server import replay

LIMIT = 384


class Stream(unittest.TestCase):
    def setUp(self):
        LowRamMonitor().preflight()
        self.path = Path(self.enterContext(TemporaryDirectory())) / "v2.jsonl"
        entry = Original("1"*32, "a"*64, 4, "png", 2, 1)
        profiles = (dict(schema_version=1, name="fixture", tagger=dict(model="vit"), detectors=[],
                         full=dict(gen_threshold=.4, char_threshold=.7)),)
        plan = Plan(PROTOCOL, "a"*32, 1, "tag", "ordinary", None, (entry.commitment,), (1,),
                    digest(profiles), LIMITS, "2"*64, "3"*64)
        self.spec = Inference(plan, (entry,), profiles)
        self.header = dict(schema=V2, **asdict(self.spec))
        self.tail = dict(end=plan.sha256, counters=[dict(
            wd_load=1, wd_inference=1, yolo_load=0, yolo_inference=0, sam_inference=0)])
        self.row = row = full_row(self.spec, 0)
        values = row["raw"]["frames"][0]["full_image"]
        result = row["result"]
        result["full_image"]["general"] = dict(values["general"])
        result["merged_tags"]["general"] = dict(values["general"])
        for i in range(260):
            tag = f"низкий_{i}"
            values["general"][tag] = .01
            item = dict(score=.01, status="rejected", reason="below_threshold")
            result["full_image"]["decisions"]["general"][tag] = item
            result["decisions"].append(dict(item, tag=tag, category="general", source="full", region_id=None))
        model = row["raw"]["model"]
        self.labels = {k: set(v) for k, v in values.items()}
        model["categories"]["general"] = sorted(values["general"])
        model["labels_count"] = 261
        model["labels_sha256"] = _evidence_hash(model["categories"])
        stage, = row["stages"]
        stage["artifact_id"] = content_hash(dict(schema_version=1, computation_key=stage["computation_key"],
            stage="wd_full", **stage["publication"], dependencies=[], blobs={}, payload=values))
        row["parity"] = frame_signature(result)

    def archive(self):
        stream = io.StringIO()
        writer = Writer(stream, limit=LIMIT)
        writer.section("header", self.header)
        writer.row(self.row)
        writer.section("end", self.tail)
        return stream.getvalue().encode()

    def source(self, data):
        self.path.write_bytes(data)
        def admit(size):
            self.assertLessEqual(size + RESERVE, LowRamMonitor().preflight()["available_bytes"])
        return PodRecords(self.path, self.spec, hashlib.sha256(data).hexdigest(), len(data),
                          admit, limit=LIMIT)

    def check(self, data):
        with patch.object(PodRecords, "records", side_effect=AssertionError):
            return list(validate(io.BytesIO(data), self.spec, self.labels, lambda _: None,
                                 schema=V2, limit=LIMIT, scratch=self.path.parent))

    def test_fragmented_decisions_and_replay_contract(self):
        data = self.archive()
        self.assertLessEqual(max(map(len, data.splitlines(True))), LIMIT)
        self.assertEqual(self.check(data)[0]["end"], 1)
        source = self.source(data)
        factory, schema, charge = replay._resolve_source(source, None, None, None)
        self.assertEqual((schema, charge), (V2, True))
        with self.assertRaises(replay.ReplayError):
            replay._resolve_source(source, None, source.expected_sha256, len(data))
        for _ in range(2):
            header, row, tail = factory()
            self.assertEqual(digest(header), digest(self.header))
            self.assertEqual(set(row), replay.ROW_KEYS)
            self.assertEqual((row, tail), (self.row, self.tail))
        with self.assertRaises(MemoryError):
            list(replace(source, admit=self.deny_large).records())
        self.path.write_bytes(data.replace(b'"end"', b'"bad"'))
        with self.assertRaises(ValueError):
            next(factory())

    @staticmethod
    def deny_large(size):
        if size > 1 << 20:
            raise MemoryError

    def test_damage_order_tail_and_wrong_pin_before_first_yield(self):
        data = self.archive()
        lines = data.splitlines(True)
        fields = json.loads(lines[-1])
        fields[3] = "A"*44
        for damaged in (b"".join(lines[:-1]), lines[1]+lines[0]+b"".join(lines[2:]),
                        b"".join(lines[:-1])+json.dumps(fields).encode()+b"\n", data+b"\n"):
            with self.assertRaises(ValueError):
                next(self.source(damaged).records())
        source = self.source(data)
        for bad in (replace(source, expected_sha256="0"*64), replace(source, expected_size=1)):
            with self.assertRaises(ValueError):
                next(bad.records())

    def test_rehashed_missing_or_reordered_rejections(self):
        result = self.row["result"]
        decisions = result["decisions"]
        decisions[2], decisions[3] = decisions[3], decisions[2]
        with self.assertRaises(Denied):
            self.check(self.archive())
        decisions[2], decisions[3] = decisions[3], decisions[2]
        decisions[-1]["reason"] = "invented"
        self.row["parity"] = frame_signature(result)
        with self.assertRaises(Denied):
            self.check(self.archive())
        decisions.pop()
        self.row["parity"] = frame_signature(result)
        with self.assertRaises(Denied):
            self.check(self.archive())


if __name__ == "__main__":
    unittest.main()
