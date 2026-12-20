"""Synthetic images, tags, profiles and timings in a disposable local catalog."""
from base64 import b64decode
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import snapshot_digest

from . import danbooru_cohort_scorer as scorer
from .cohort_visual_report import save_report
from .remote_package import split_pin


def pin(raw):
    return sha256(raw).hexdigest()


def image(color, size=(80, 60), fmt="PNG"):
    out = BytesIO()
    Image.new("RGB", size, (color, 10, 80)).save(out, fmt)
    return out.getvalue()


class VisualReport(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.out = root / "reports"
        self.out.mkdir()
        catalog = Catalog(root / "synthetic")
        store = data.OptimizerData(catalog)
        pilot = [image(i) for i in range(4)]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256",
                                      frozenset(map(pin, pilot))))
        store.register_pilot_pixels(pilot)
        vocab = b"name,category\nold,0\nnew,0\n<script>,0\nprivate/path,0\n"
        colors = {"private/frame-a": 50, "private/frame-b": 100,
                  "private/frame-c": 150, "private/frame-d": 200}
        originals = {k: image(c) for k, c in colors.items()}
        refs = {k: ["old", f"private_oov_{c}"] for k, c in colors.items()}
        frames = [dict(id=k, image_sha256=pin(raw), label_status="unverified",
                       label_sha256=pin(" ".join(refs[k]).encode()))
                  for k, raw in originals.items()]
        split = store.seal_split(dict(schema_version=1, vocabulary_sha256=pin(vocab),
                                      frames=frames), load_image=originals.__getitem__)
        db = self.enterContext(catalog.open())
        db.execute("BEGIN")
        search = data.search_snapshot(db, split)
        frame, other = search["frames"]
        key = self.key = frame["id"]
        self.other = other["id"]
        self.closed = min(colors.keys() - {key, self.other})
        groups = dict(db.execute("SELECT frame_id,group_key FROM optimizer_split_frames "
                                 "WHERE split=? AND part='search'", (split,)))
        manifest = dict(schema="cohort-score-v1", part="search", search_sha256=snapshot_digest(search),
                        vocabulary_sha256=pin(vocab), profiles={"A": pin(b"A"), "P01": pin(b"B")},
                        frames={f["id"]: dict(group=groups[f["id"]], size="small",
                                              image_sha256=f["image_sha256"],
                                              label_sha256=f["label_sha256"])
                                for f in search["frames"]})
        flags = dict(mode="reuse_only", complete=True, model_calls=dict.fromkeys(scorer.CALLS, 0))
        run = dict(**flags, part="search", manifest_sha256=scorer.digest(manifest), results={})
        for p, tags in (("A", ["old"]), ("P01", ["new", "<script>", "private/path"])):
            cells = {f["id"]: dict(complete=True, image_sha256=f["image_sha256"],
                                   merged_tags=dict(general=tags if f["id"] == key else ["old"]))
                     for f in search["frames"]}
            run["results"][p] = dict(**flags, profile_sha256=manifest["profiles"][p],
                                     cost_us=0, frames=cells)
        jpeg = image(colors[key], (40, 30), "JPEG") + b"hidden_metadata"
        self.proof = dict(part="search", image_sha256=pin(originals[key]),
                          pixel_sha256=frame["pixel_sha256"], preview_sha256=pin(jpeg),
                          evidence={"old": [dict(source="full", reason="deny", bbox=None,
                                                 trace=dict(rule="remove_tags_from_full", owner="person",
                                                            profile_sha256=pin(b"B"), effect="block",
                                                            decision_index=2))],
                                    "new": [dict(source="face", reason="threshold", a=.5,
                                                 final=.3, bbox=[8, 6, 40, 30],
                                                 trace=dict(rule="region_gen_threshold", owner="face",
                                                            profile_sha256=pin(b"B"), effect="keep",
                                                            score=.4))]})
        second = image(colors[self.other], (40, 30), "JPEG")
        other_proof = dict(part="search", image_sha256=other["image_sha256"],
                           pixel_sha256=other["pixel_sha256"], preview_sha256=pin(second))
        self.receipt = dict(schema="cohort-visual-v1", part="search", synthetic=True,
                            split_sha256=split_pin(db, split), search_sha256=snapshot_digest(search),
                            manifest_sha256=scorer.digest(manifest), run_sha256=scorer.digest(run),
                            final="P01", final_sha256=pin(b"B"),
                            previews={key: self.proof, self.other: other_proof},
                            measurements=[dict(profile="A", mode="warm", size=1,
                                               result=dict(frames=[key], first_s=.1, wall_s=.25)),
                                          dict(profile="P01", mode="cold", size=1,
                                               result=dict(gap="budget"))])
        self.args = dict(db=db, split=split, receipt=self.receipt, manifest=manifest,
                         run=run, vocabulary=vocab,
                         labels={k: dict(general=refs[k]) for k in (key, self.other)},
                         previews={key: jpeg, self.other: second})

    def save(self, trusted=None):
        return save_report(self.out, **self.args, receipt_sha256=trusted or scorer.digest(self.receipt))

    def reject(self):
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_self_contained_synthetic_comparison_and_unique_output(self):
        path = self.save()
        text = path.read_text(encoding="utf-8")
        for term in ("СИНТЕТИКА", "A → P01", "Потери · 1", "Приобретения · 3",
                     "Весь кадр", "Лицо №1", "порог 0.5 → 0.3", "left:10.0000%",
                     "не подтверждено", "вне словаря: 2", "&lt;script&gt;", "нет замера",
                     "лимит бюджета", "4 кадр/с", "100 · Из кэша", "мало кадров",
                     "P01: person.remove_tags_from_full · решение №3", "тег исключён",
                     "P01: face.region_gen_threshold", "оценка 0.4", "в квитанции нет записи"):
            self.assertIn(term, text)
        for term in ("private", "<script", "http:", "https:", self.args["split"], str(self.out)):
            self.assertNotIn(term, text)
        raw = b64decode(re.search(r'base64,([^"]+)', text)[1], validate=True)
        self.assertNotIn(b"hidden_metadata", raw)
        self.assertEqual(Image.open(BytesIO(raw)).size, (40, 30))
        path.write_text("ручная правка", encoding="utf-8")
        self.assertNotEqual(path, self.save())
        self.assertEqual(path.read_text(encoding="utf-8"), "ручная правка")

    def test_two_distinct_cards_and_swapped_previews(self):
        previews = self.args["previews"]
        first, second = previews[self.key], previews[self.other]
        previews.clear()
        previews.update({self.other: second, self.key: first})
        _, card1, card2 = self.save().read_text(encoding="utf-8").split("<article>")
        self.assertIn("Кадр 1 · A: 1 → P01: 3", card1)
        self.assertIn("Кадр 2 · A: 1 → P01: 1", card2)
        self.assertNotIn("region_gen_threshold", card2)
        previews.update({self.key: second, self.other: first})
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(len(list(self.out.iterdir())), 1)

    def test_missing_trace_never_infers_rule(self):
        del self.proof["evidence"]["old"][0]["trace"]
        del self.proof["evidence"]["new"]
        text = self.save().read_text(encoding="utf-8")
        self.assertIn("Нет трассировки: применённое правило не подтверждено", text)
        self.assertIn("Нет трассировки: источник и причина неизвестны", text)
        self.assertNotIn("remove_tags_from_full", text)
        self.assertNotIn("исключающее правило", text)

    def test_close_thresholds_and_score_remain_distinct(self):
        item = self.proof["evidence"]["new"][0]
        item.update(a=0.5000002, final=0.5000001)
        item["trace"]["score"] = 0.50000015
        text = self.save().read_text(encoding="utf-8")
        self.assertIn("порог 0.5000002 → 0.5000001, оценка 0.50000015", text)

    def test_inconsistent_trace_even_with_recomputed_receipt(self):
        trace = self.proof["evidence"]["new"][0]["trace"]
        for fields in (dict(rule="<script>"), dict(owner="person"), dict(effect="block"),
                       dict(score=.3), dict(profile_sha256=pin(b"A"))):
            with self.subTest(fields=fields), patch.dict(trace, fields):
                self.reject()

    def test_baseline_retained(self):
        self.receipt.update(final="A", final_sha256=pin(b"A"))
        self.receipt["measurements"].pop()
        self.proof["evidence"].clear()
        text = self.save().read_text(encoding="utf-8")
        self.assertIn("Финал — базовый профиль A", text)
        self.assertEqual(text.count("4 кадр/с"), 1)
        self.assertNotIn("P01", text)

    def test_reuse_only_renders_zero_calls(self):
        row = self.receipt["measurements"][0]
        row["mode"] = "reuse_only"
        row["result"]["calls"] = 0
        text = self.save().read_text(encoding="utf-8")
        cached = text.split("1 · Из кэша</th>", 1)[1].split("</tr>", 1)[0]
        self.assertIn("0.1 / 0.25 с", cached)
        self.assertIn("Вызовы: 0;", cached)

    def test_reuse_only_needs_zero_calls_in_measurements_and_results(self):
        row = deepcopy(self.receipt["measurements"][0])
        row["mode"] = "reuse_only"
        self.receipt["measurements"].append(row)
        self.reject()
        row["result"]["calls"] = 1
        self.reject()
        row["result"]["calls"] = 0
        run = self.args["run"]
        run["results"]["P01"]["model_calls"] = dict.fromkeys(scorer.CALLS, 0)
        run["results"]["P01"]["model_calls"]["wd_inference"] = 1
        self.receipt["run_sha256"] = scorer.digest(run)
        self.reject()

    def test_measured_series_rejects_short_metric_gap(self):
        result = self.receipt["measurements"][0]["result"]
        result["gaps"] = {"ram_mib": "short"}
        self.reject()

    def test_metric_gap_reason_and_contradiction(self):
        result = self.receipt["measurements"][0]["result"]
        result["gaps"] = {"ram_mib": "failed"}
        with patch.dict(result, ram_mib=1):
            self.reject()
        self.assertIn("RAM, МиБ: — нет замера: сбой выполнения", self.save().read_text(encoding="utf-8"))

    def test_receipt_not_self_authenticating(self):
        trusted = scorer.digest(self.receipt)
        self.receipt["synthetic"] = False
        with self.assertRaises(ValueError):
            self.save(trusted)
        self.assertFalse(list(self.out.iterdir()))

    def test_closed_preview_even_with_new_pin(self):
        self.receipt["previews"][self.closed] = self.receipt["previews"].pop(self.key)
        self.args["previews"][self.closed] = self.args["previews"].pop(self.key)
        self.reject()

    def test_not_just_claimed_search(self):
        for obj, field in ((self.receipt, "search_sha256"), (self.receipt, "split_sha256"),
                           (self.receipt, "final_sha256"), (self.proof, "image_sha256"),
                           (self.proof, "pixel_sha256"), (self.proof, "preview_sha256")):
            with self.subTest(field=field), patch.dict(obj, {field: "0" * 64}):
                self.reject()
        self.proof["part"] = "closed"
        self.reject()

    def test_corrupt_oversized_or_distorted(self):
        for raw in (b"not jpeg", b"x" * 262145, image(20, (641, 481), "JPEG"),
                    image(20, (40, 8), "JPEG"), image(20)):
            self.args["previews"][self.key] = raw
            self.proof["preview_sha256"] = pin(raw)
            self.reject()

    def test_no_free_text_or_invalid_geometry(self):
        item = self.proof["evidence"]["new"][0]
        for change in (dict(source="<img>"), dict(reason="c:/private"), dict(bbox=[0, 0, 81, 61]),
                       dict(bbox=[True, 1, 2, 3]), dict(final="0; background:url(x)")):
            with patch.dict(item, change):
                self.reject()

    def test_only_real_prefix_and_distinct_measurements(self):
        rows = self.receipt["measurements"]
        with patch.dict(rows[0]["result"], frames=[self.closed]):
            self.reject()
        with patch.dict(rows[0]["result"], wall_s=0):
            self.reject()
        rows.append(rows[0])
        self.reject()

    def test_tampered_result_and_labels(self):
        with patch.dict(self.args["labels"][self.key], general=["new"]):
            self.reject()
        self.args["run"]["results"]["A"]["frames"][self.key]["merged_tags"]["general"] = []
        self.reject()
