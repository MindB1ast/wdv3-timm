import base64
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from wdv3_server.archive_stream import Writer
from . import pod_cohort_budget as budget


def inventory():
    entries = [SimpleNamespace(size=1_000_000, cdn_md5=None) for _ in range(293)]
    entries[0].size += 18_245_077
    candidates = tuple(SimpleNamespace(original=e) for e in entries)
    return SimpleNamespace(
        inventory=SimpleNamespace(candidates=candidates),
        report=dict(status="preliminary", authorized=False, registry="checked",
                    history="checked", plannable=293, bytes=311_245_077, private="secret"))


class CohortBudget(unittest.TestCase):
    def test_prepare_and_private_cli(self):
        labels = {"general": {f"secret_{i}" for i in range(12_476)}}
        out = StringIO()
        with patch.object(budget, "dictionary", return_value=labels) as csv, \
                patch.object(budget, "check_inventory", return_value=inventory()) as check, \
                redirect_stdout(out):
            self.assertEqual(budget.main(["--root", "secret", "--trusted-catalog", "private",
                                          "--check-only"]), 0)
        csv.assert_called_once_with(budget.CSV, budget.PIN)
        check.assert_called_once_with("secret", budget.PIN, trusted_catalog="private", verify_history=True)
        self.assertNotIn("secret", out.getvalue())
        self.assertNotIn("private", out.getvalue())
        report = json.loads(out.getvalue())
        self.assertFalse(report["authorized"])
        self.assertEqual(report["quantity"], "admission_reservations")
        self.assertFalse(report["compressed_wire_traffic"])
        search = report["conditional_full_search"]
        self.assertEqual(search["schema"], "pod-inference-jsonl-v2")
        self.assertEqual(search["applies_only_to"], "current_cuda_search_unsplit_full_scope_v2")
        self.assertEqual(search["universal_floor_without_csv"]["download_bytes"], 122_510_657)
        self.assertEqual(report["prepare_portions"], [128, 128, 37])
        for row, retries, controls in zip(report["prepare_reservations"], (0, 1), (682, 1274), strict=True):
            self.assertEqual(row["input_retries"], retries)
            up = (1 + retries) * 311_245_077 + controls * 66_560 + 409_600
            down = controls * 131_073 + 409_600
            self.assertEqual(row["upload_bytes"], up)
            self.assertEqual(row["download_bytes"], down)
            self.assertEqual(row["download_headroom_bytes"] >= 0, retries == 0)
            for cap in (7_000_000_000, 15_000_000_000):
                self.assertEqual(row["upload_headroom_bytes"][str(cap)], cap - up)

    def test_writer_row_keeps_both_full_maps_in_one_base64_section(self):
        labels = {"general": {'a"b', "é", "x\\y"}, "character": {"猫"}, "ratings": {"general"}}
        raw, encoded = budget._full_floor(labels)
        source = {k: dict.fromkeys(v, 0) for k, v in labels.items()}
        stream = StringIO()
        Writer(stream, limit=192).row({
            "raw": {"frames": [{"full_image": source, "detectors": {}}]},
            "result": {"full_image": {"raw_scores": source, "decisions": {}},
                       "detectors": {}, "decisions": []},
        })
        chunks = [json.loads(line) for line in stream.getvalue().splitlines()]
        scores = [chunk for chunk in chunks if chunk[1] == "scores"]
        self.assertEqual(len({chunk[0] for chunk in scores}), 1)
        payloads = [chunk[5] for chunk in scores]
        self.assertGreater(len(payloads), 1)
        data = b"".join(base64.b64decode(p, validate=True) for p in payloads)
        self.assertEqual(json.loads(data), ["full", None, source, {"raw_scores": source}])
        self.assertEqual(2 * raw, len(data) - len(b'["full",null,,{"raw_scores":}]'))
        self.assertEqual("".join(payloads), base64.b64encode(data).decode("ascii"))
        self.assertGreaterEqual(sum(map(len, payloads)), len(base64.b64encode(bytes(2 * raw))))
        self.assertEqual(encoded, len(base64.b64encode(bytes(raw))))

    def test_universal_floor_without_csv_or_inventory(self):
        floor = budget._universal_floor()
        self.assertEqual(floor["full_pair_base64_floor_per_frame"], 199_616)
        self.assertEqual(floor["download_bytes"], 122_510_657)
        self.assertGreater(floor["download_bytes"], budget.DOWNLOAD)

    def test_one_full_profile_blocks_even_without_preview(self):
        entries = [c.original for c in inventory().inventory.candidates]
        labels = {"general": {f"label_{i}" for i in range(12_476)}}
        search = budget._search(entries, labels)
        self.assertEqual(search, budget._search(entries[::-1], labels))
        self.assertEqual(search["control_exchanges"], 321)
        self.assertEqual(search["archive_attempts"], 2)
        archive = 100 * search["full_pair_base64_floor_per_frame"]
        raw = search["raw_full_json_bytes_per_frame"]
        self.assertEqual(archive, 100 * len(base64.b64encode(bytes(2 * raw))))
        down = 321 * 131_073 + 2 * (2 * archive + 131_072) + 327_680
        self.assertEqual(search["lower_bound"]["download_bytes"], down)
        self.assertGreater(down, 100_000_000)
        self.assertTrue(search["blocked_for_every_split_at_or_above_minimum"])
        self.assertEqual(search["lower_bound"]["upload_bytes"],
                         100_000_000 + 321 * 66_560 + 2 * 65_536 + 327_680)
        self.assertEqual(search["with_max_remote_preview"]["download_bytes"],
                         down + budget.MAX_PACKAGE + 131_073 + 65_536)

    @unittest.skipUnless(budget.CSV.is_file(), "local CAFormer CSV unavailable")
    def test_pinned_vocabulary_with_mandatory_reservations(self):
        labels = budget.dictionary(budget.CSV, budget.PIN)
        self.assertEqual(sum(map(len, labels.values())), 12_476)
        search = budget._search([c.original for c in inventory().inventory.candidates], labels)
        self.assertEqual(search["lower_bound"]["download_bytes"], 287_457_857)
        self.assertEqual(search["with_max_remote_preview"]["download_bytes"], 304_956_402)

    def test_reject_drift_and_redact_errors(self):
        checked = inventory()
        checked.inventory.candidates[0].original.size -= 1
        with patch.object(budget, "dictionary", return_value={"general": range(12_476)}), \
                patch.object(budget, "check_inventory", return_value=checked):
            with self.assertRaises(ValueError):
                budget.assess("root", "catalog")
        for extra in ([], ["--secret"]):
            out = StringIO()
            with patch.object(budget, "dictionary", side_effect=ValueError("secret")), \
                    redirect_stdout(out), redirect_stderr(out):
                self.assertEqual(budget.main(["--root", "secret", "--trusted-catalog", "secret",
                                              "--check-only", *extra]), 1)
            self.assertEqual(json.loads(out.getvalue()), {"status": "rejected", "authorized": False})
