"""Synthetic v3 exports only. Frame bytes deliberately are not images."""
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from audit import pod_cohort_inventory as adapter


PIN = "a" * 64
DATE = "2026-01-01T00:00:00+00:00"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def _fixture(root):
    frames = root / "frames"
    frames.mkdir()
    (frames / "298.part").write_bytes(b"partial")
    current, first, prior = {}, {}, []
    ancestors, sizes, geometry, headers = [], [], [], []
    stage = dict(complete=False, files={}, excluded={})
    for i in range(1, 912):
        raw = f"synthetic-{i}".encode()
        md5 = hashlib.md5(raw).hexdigest()
        ext = "webm" if 299 <= i <= 301 else "jpg"
        parent = None
        if i <= 48:
            parent = i + 1000
            ancestors.append(dict(id=parent, parent_id=None, md5=f"{parent:032x}"))
        url = f"https://cdn.donmai.us/original/{md5[:2]}/{md5[2:4]}/{md5}.{ext}"
        post = dict(id=i, uploader_id=adapter.cohort.USER if i <= 492 else 123,
                    created_at=DATE, updated_at=DATE, at=DATE, rating="g" if i <= 301 else "s",
                    is_deleted=False, parent_id=parent, md5=md5, file_url=url, file_ext=ext,
                    tag_string_general="private_tag bow")
        current[i] = post
        if i <= 492:
            first[i] = dict(post_id=i, updater_id=adapter.cohort.USER, version=1, updated_at=DATE)
        if 302 <= i <= 313:
            prior.append(dict(source="danbooru", post_id=i, md5=md5, file_sha256=_sha(raw),
                              pixel_sha256=_sha(b"pixel" + raw)))
        if i > 301:
            continue
        sizes.append(dict(id=i, md5=md5, file_size=(32 << 20) + 1 if i == 298 else len(raw)))
        if i <= 298:
            geometry.append(dict(id=i, image_width=5000, image_height=4000, file_ext=ext, md5=md5))
        if i <= 297:
            (frames / f"{i}.jpg").write_bytes(raw)
            headers.append(dict(key=str(i), pixels=20_000_000, fmt="JPEG"))
            stage["files"][str(i)] = _sha(raw)
        else:
            stage["excluded"][str(i)] = dict(md5=md5, reason="too_large" if i == 298 else "not_static")
    for row, sha in zip(prior, sorted(adapter.REVEALED_PILOT_IMAGE_SHA256)):
        row["staged_sha256"] = sha
    for i in (1, 2):
        prior.append(dict(source="local-shinobu", md5=f"{i:032x}",
                          file_sha256=_sha(bytes([i])), pixel_sha256=_sha(bytes([i, i]))))
    local = dict(first=first, local=current, edits_only=list(range(493, 912)))
    api = adapter.cohort.reconcile(local, list(current.values()))
    api["previous"] = list(range(302, 314))
    _save(root / "inventory.json", local)
    _save(root / "inventory-api-v3.json", api)
    _save(root / "stage-v3.json", stage)
    _save(root / "prior-identities-v3.json", dict(rows=prior))
    _save(root / "prior-local-v3.json", dict(source="local-shinobu", rows=[],
                                             files=[r["md5"] for r in prior[-2:]]))
    _save(root / "geometry-api-v3.json", dict(rows=geometry))
    _save(root / "geometry-headers-checked.json", dict(rows=headers))
    _save(root / "sizes-v3.json", dict(rows=sizes))
    _save(root / "ancestors-v3.json", dict(rows=ancestors))
    (root / "parent-checks").mkdir()
    _save(root / "parent-checks" / "01.json",
          dict(rows=ancestors, complete=True, at=DATE, fields="id,parent_id,md5",
               snapshot_sha256=_sha((root / "ancestors-v3.json").read_bytes())))


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        _fixture(self.root)

    def check(self, **kwargs):
        return adapter.check_inventory(self.root, PIN, **kwargs)

    def test_preflight_and_cli(self):
        with patch.object(adapter.sqlite3, "connect", side_effect=AssertionError), \
                patch.object(adapter.cohort, "api", side_effect=AssertionError):
            result = self.check()
            output = io.StringIO()
            with redirect_stdout(output):
                code = adapter.main(["--root", str(self.root), "--check-only", "--vocabulary-sha256", PIN])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue()), result.report)
        self.assertEqual(result.report["registry"], "unchecked")
        self.assertEqual(result.report["status"], "preliminary")
        self.assertFalse(result.report["authorized"])
        self.assertEqual(result.report["plannable"], 297)
        self.assertEqual(result.report["sessions"], 3)
        self.assertEqual(result.report["ranges"], 75)
        self.assertEqual(result.inventory.inventory_receipt_sha256, adapter.digest(result.receipt))
        first = result.inventory.candidates[0]
        self.assertIsNone(first.original.cdn_md5)
        self.assertEqual(first.label_sha256, _sha(b"bow private_tag"))
        for secret in ("private_tag", "1.jpg", str(self.root), first.label_sha256, first.original.ref):
            self.assertNotIn(secret, output.getvalue())

    def test_prior_relative_links_reencoded_copy_at_snapshot(self):
        path = self.root / "inventory-api-v3.json"
        api = adapter._load(path)
        history = self.root / "prior-identities-v3.json"
        prior = adapter._load(history)
        for row, i in zip(prior["rows"], range(46, 50)):
            api["previous"].remove(row["post_id"])
            api["previous"].append(i)
            row.update(post_id=i, md5=api["current"][str(i)]["md5"],
                       file_sha256=_sha(f"synthetic-{i}".encode()))
        api["previous"].sort()
        # An excluded intermediary must remain in the post graph.
        api["current"]["314"]["parent_id"] = 49
        api["current"]["50"]["parent_id"] = 314
        _save(history, prior)
        _save(path, api)
        result = self.check()
        self.assertEqual(result.report["direct_prior_excluded"], 4)
        self.assertEqual(result.report["plannable"], 293)
        self.assertEqual(result.report["prior_group"], 1)
        self.assertEqual(result.report["usable_upper_bound"], 292)
        inventory = result.inventory
        self.assertIn(49, {p.id for p in inventory.posts})
        self.assertNotIn(49, {c.post_id for c in inventory.candidates})
        self.assertEqual(inventory.components({})[50], 0)
        self.assertNotEqual(inventory.components({})[51], 0)
        facts = {}
        for c in inventory.candidates:
            original = c.original
            pixel = 50 if c.post_id == 51 else c.post_id
            facts[original.ref] = dict(image_sha256=original.image_sha256,
                                       pixel_sha256=_sha(f"decoded-{pixel}".encode()),
                                       width=original.width, height=original.height)
        snapshot, reasons = inventory.snapshot(facts)
        self.assertEqual(reasons["50"], "prior_group")
        self.assertEqual(reasons["51"], "prior_group")
        self.assertEqual(len(snapshot["frames"]), 291)
        (self.root / "frames" / "49.jpg").write_bytes(b"synthetic-51")
        with self.assertRaisesRegex(ValueError, "^cache$"):
            self.check()

    def test_ambiguous_prior_identity_rejected(self):
        candidate = self.check().inventory.candidates[0]
        sha = candidate.original.image_sha256
        md5 = hashlib.md5(b"synthetic-1").hexdigest()
        local = adapter.Prior(md5, sha, PIN)
        self.assertTrue(adapter._direct_prior(candidate, md5, [local]))
        for rows in ([adapter.Prior(md5, sha, PIN, 2)],
                     [adapter.Prior(md5, PIN, PIN, 1)],
                     [adapter.Prior("0" * 32, sha, PIN)],
                     [adapter.Prior("0" * 32, PIN, PIN, 2, sha)],
                     [local, adapter.Prior(md5, PIN, PIN, 2)]):
            with self.assertRaises(ValueError):
                adapter._direct_prior(candidate, md5, rows)

    def test_receipt_and_partial_suffix_case(self):
        (self.root / "frames" / "299.PART").write_bytes(b"partial")
        directory = self.root / "parent-checks"
        receipt = adapter._load(directory / "01.json")
        _save(directory / "02.JSON", receipt)
        self.assertEqual(self.check().report["cached"], 297)
        _save(directory / "03.JsOn", dict(receipt, complete=False))
        with self.assertRaisesRegex(ValueError, "^history$"):
            self.check()

    def test_case_alias_receipts_rejected_even_on_case_insensitive_hosts(self):
        directory = self.root / "parent-checks"
        paths = [directory / "01.json", directory / "01.JSON"]
        with patch.object(Path, "iterdir", return_value=iter(paths)):
            with self.assertRaisesRegex(ValueError, "^history$"):
                self.check()

    def test_optional_independent_history(self):
        prior = adapter._load(self.root / "prior-identities-v3.json")["rows"]
        history = {p["post_id"]: p["md5"] for p in prior if "post_id" in p}
        extra = adapter._load(self.root / "prior-local-v3.json")
        with patch.object(adapter.cohort, "historical_posts", return_value=history) as historical, \
                patch.object(adapter.cohort, "local_links", return_value=extra) as local:
            self.assertEqual(self.check().report["history"], "unchecked")
            historical.assert_not_called()
            local.assert_not_called()
            output = io.StringIO()
            with redirect_stdout(output):
                code = adapter.main(["--root", str(self.root), "--vocabulary-sha256", PIN,
                                     "--check-only", "--verify-history"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["history"], "checked")
            historical.assert_called_once_with()
            local.assert_called_once_with()
            local.return_value = dict(extra, files=[extra["files"][0], "f" * 32])
            with self.assertRaisesRegex(ValueError, "^history$"):
                self.check(verify_history=True)
            local.return_value = extra
            historical.return_value = {**history, 302: "f" * 32}
            with self.assertRaisesRegex(ValueError, "^history$"):
                self.check(verify_history=True)

    def test_inconsistent_exports(self):
        for name, change, phase in (
            ("inventory-api-v3", lambda d: d["reasons"].update({"1": "deleted"}), "snapshot"),
            ("inventory-api-v3", lambda d: d["current"]["1"].update(rating="s"), "snapshot"),
            ("inventory", lambda d: d["first"]["1"].update(updater_id=42), "snapshot"),
            ("prior-identities-v3", lambda d: d["rows"][0].update(md5="0" * 32), "history"),
            ("prior-local-v3", lambda d: d["files"].pop(), "history"),
            ("parent-checks/01", lambda d: d.update(snapshot_sha256=PIN), "history"),
            ("stage-v3", lambda d: d.update(complete=True), "cache"),
            ("stage-v3", lambda d: d["files"].pop("297"), "cache"),
            ("stage-v3", lambda d: d["files"].update({"1": PIN}), "cache"),
            ("stage-v3", lambda d: d["excluded"]["298"].update(reason="not_static"), "cache"),
            ("sizes-v3", lambda d: d["rows"][297].update(file_size=1), "cache"),
            ("sizes-v3", lambda d: d["rows"][0].update(file_size=1), "cache"),
            ("geometry-api-v3", lambda d: d["rows"][0].update(md5="f" * 32), "cache"),
            ("geometry-api-v3", lambda d: d["rows"][0].update(image_width=12501), "cache"),
            ("geometry-headers-checked", lambda d: d["rows"][0].update(fmt="PNG"), "cache"),
            ("geometry-headers-checked", lambda d: d["rows"][0].update(pixels=1), "cache"),
            ("geometry-headers-checked", lambda d: d["rows"].append(d["rows"][0]), "cache"),
        ):
            path = self.root / (name + ".json")
            with self.subTest(name=name, change=change):
                raw = path.read_bytes()
                try:
                    obj = json.loads(raw)
                    change(obj)
                    _save(path, obj)
                    with self.assertRaisesRegex(ValueError, f"^{phase}$"):
                        self.check()
                finally:
                    path.write_bytes(raw)

    def test_unexpected_and_linked_files(self):
        extra = self.root / "frames" / "unexpected.jpg"
        extra.write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "^cache$"):
            self.check()
        extra.unlink()
        os.link(self.root / "frames" / "10.jpg", self.root / "alias")
        with self.assertRaisesRegex(ValueError, "^cache$"):
            self.check()

    def test_no_catalog_creation_or_registry_substitution(self):
        catalog = self.root / "private.sqlite3"
        with self.assertRaisesRegex(ValueError, "^registry$"):
            self.check(trusted_catalog=catalog)
        self.assertFalse(catalog.exists())
        catalog.touch()
        connect = adapter.sqlite3.connect
        with patch.object(adapter.sqlite3, "connect", wraps=connect) as opened:
            with self.assertRaisesRegex(ValueError, "^registry$"):
                self.check(trusted_catalog=catalog)
            opened.assert_called_once_with(catalog.as_uri() + "?mode=ro&immutable=1", uri=True)
        self.assertEqual(catalog.read_bytes(), b"")
        self.assertEqual(list(self.root.glob("private.sqlite3*")), [catalog])
        (self.root / "private.sqlite3-wal").write_bytes(b"pending")
        with patch.object(adapter.sqlite3, "connect") as opened:
            with self.assertRaisesRegex(ValueError, "^registry$"):
                self.check(trusted_catalog=catalog)
            opened.assert_not_called()

    def test_private_cli_failure(self):
        (self.root / "stage-v3.json").write_bytes(b'{"private_tag":1,"private_tag":2}')
        for extra in ([], ["--unknown", "private_tag"]):
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                code = adapter.main(["--root", str(self.root), "--vocabulary-sha256", PIN,
                                     "--check-only", *extra])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(output.getvalue()), dict(
                status="rejected", authorized=False, phase="arguments" if extra else "cache"))
