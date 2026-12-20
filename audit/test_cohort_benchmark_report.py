"""Synthetic benchmark journal through a real Manager seal, final pin and HTML.

The fixture controls both the operator pins and the in-memory journal. This tests
binding to those trusted inputs, not producer authenticity, durable logging or
real inference, timing and billing. Uniform swatches test frame identity, not
natural-image fidelity or the absence of arbitrary covert channels.
"""
from base64 import b64decode, b64encode
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.optimizer_contract import digest, profile_digest
from manager.optimizer_evaluation import OptimizerEvaluator
from manager.optimizer_store import OptimizerStore

from . import cohort_benchmark as benchmark, cohort_search_replay as replay
from . import danbooru_cohort_scorer as scorer
from ._cohort_replay_fixture import definitions
from .cohort_visual_package import SourcePins, issue_report, prepare_package
from .remote_package import split_pin
from .test_cohort_benchmark import observation
from .test_cohort_visual_report import image, pin
from .test_dot_research_pilot import baseline_profile, bounds
from .test_optimizer_store import plan, versions


def swatch(gray):
    out = BytesIO()
    Image.new("RGB", (80, 60), (gray,) * 3).save(out, "PNG")
    return out.getvalue()


def preview(original):
    out = BytesIO()
    with Image.open(BytesIO(original)) as source:
        source.resize((40, 30)).save(out, "JPEG")
    return out.getvalue()


class BenchmarkReport(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.catalog = Catalog(self.root / "synthetic")
        self.packages, self.reports = self.root / "packages", self.root / "reports"
        self.configs = self.root / "configs"
        for directory in (self.packages, self.reports, self.configs):
            directory.mkdir()

        # Substitute only the two fixture commitments, keeping all verifiers live.
        self.enterContext(patch.object(replay, "DEFINITIONS", definitions(self.configs)))
        pilot = [image(i) for i in range(4)]
        self.enterContext(patch.object(data, "REVEALED_PILOT_IMAGE_SHA256",
                                       frozenset(map(pin, pilot))))
        self.store = data.OptimizerData(self.catalog)
        self.store.register_pilot_pixels(pilot)
        self.vocabulary = b"name,category\nbow,0\nribbon,0\n"

    def seal_cohort(self, search_count, controls):
        # Neutral gray survives both JPEG passes without chroma collisions.
        total = search_count + 25
        self.colors = {f"private/frame-{i:03}.png": 2 * i for i in range(total)}
        self.originals = {k: swatch(c) for k, c in self.colors.items()}
        refs = {k: ["bow", f"reference_only_{c}"] for k, c in self.colors.items()}
        frames = [dict(id=k, image_sha256=pin(raw), label_status="unverified",
                       label_sha256=scorer.label_sha256(refs[k])) for k, raw in self.originals.items()]
        # Each linked pair reduces the number of independent groups by one.
        # Pick a synthetic fixture seed by cardinality alone, before sealing.
        pairs = total - 5 * controls
        for i in range(2 * pairs):
            frames[i]["group"] = f"linked-{i // 2}"
        source = dict(schema_version=1, vocabulary_sha256=pin(self.vocabulary), frames=frames)
        options = dict(load_image=self.originals.__getitem__, closed_fraction=.2)
        with self.catalog.open() as db:
            db.execute("BEGIN")
            for i in range(128):
                seed = f"fixture-{i}"
                _, assignments = data.plan_split(db, source, seed=seed, **options)
                if sum(len(items) for _, part, items in assignments if part == "closed") == 25:
                    break
            else:
                self.fail("No synthetic 80/20 group assignment with 25 control frames")
        self.split = self.store.seal_split(source, seed=seed, **options)
        with self.catalog.open() as db:
            db.execute("BEGIN")
            self.snapshot = data.search_snapshot(db, self.split)
            self.seal = split_pin(db, self.split)
            sealed = json.loads(data._split(db, self.split)["body"])
            self.controls = sum(part == "closed" for _, part in sealed["groups"])
            self.groups = dict(db.execute(
                "SELECT frame_id,group_key FROM optimizer_split_frames WHERE split=? AND part='search'",
                (self.split,)))
            self.closed = db.execute(
                "SELECT frame_id,group_key,ref,image_sha256,label_sha256 FROM optimizer_split_frames "
                "WHERE split=? AND part='closed'", (self.split,)).fetchall()
        self.assertEqual(len(self.closed), 25)
        closed_groups = {row["group_key"] for row in self.closed}
        self.assertEqual(len(closed_groups), self.controls)
        self.assertTrue(closed_groups.isdisjoint(self.groups.values()))
        self.assertEqual(len(set(self.groups.values())), 4 * controls)
        self.keys = [f["id"] for f in self.snapshot["frames"]]
        self.assertEqual((len(self.keys), self.controls), (search_count, controls))
        self.assertEqual(set(self.keys), self.groups.keys())
        self.labels = {k: dict(general=refs[k]) for k in self.keys}

    def select_profiles(self):
        base = baseline_profile()
        base["tagger"]["labels_sha256"] = pin(self.vocabulary)
        self.replay_base = dict(split=self.split, snapshot_sha256=digest(self.snapshot),
                                baseline_profile=base, bounds=bounds())
        approved = replay.profiles(self.replay_base, self.configs)["A"]
        proposal = plan()
        proposal.update(snapshot=self.snapshot, bounds=bounds(), profile=dict(
            approved, full=dict(approved["full"], gen_threshold=.35),
            detectors=[dict(d, enabled=True) for d in approved["detectors"]]))
        proposal["hypothesis"]["targets"]["detectors"] = ["person"]
        proposal["hypothesis"]["changes"][0]["detector"] = "person"
        store = OptimizerStore(self.catalog)
        self.manager_run = store.create_run(proposal, split_id=self.split, versions=versions())
        self.access = data.AccessContext("evaluation", self.split, self.manager_run["id"])

        def complete(changes):
            attempt = store.reserve_attempt(self.access.run_id, changes)["attempt"]["id"]
            store.update_attempt(attempt, state="completed")
            return attempt

        self.a_attempt = complete(replay.read(self.configs / "candidates.json")["A"])
        self.attempt = complete([dict(op="set_full_threshold", category="general", value=.42)])
        with self.catalog.open() as db:
            candidate, = db.execute("SELECT profile_digest FROM optimizer_repeats WHERE attempt=?",
                                    (self.attempt,)).fetchone()
        return {"A": profile_digest(approved), "P01": candidate}

    def score_inputs(self, profiles):
        manifest = dict(
            schema="cohort-score-v1", part="search", profiles=profiles, control_groups=self.controls,
            search_sha256=self.manager_run["snapshot_digest"], vocabulary_sha256=pin(self.vocabulary),
            frames={f["id"]: dict(group=self.groups[f["id"]], size="small",
                                  image_sha256=f["image_sha256"], label_sha256=f["label_sha256"])
                    for f in self.snapshot["frames"]})
        flags = dict(mode="reuse_only", complete=True, model_calls=dict.fromkeys(scorer.CALLS, 0))
        run = dict(**flags, part="search", manifest_sha256=digest(manifest), results={})
        for name, profile in profiles.items():
            tags = ["bow", "ribbon"] if name == "A" else ["bow"]
            cells = {k: dict(complete=True, image_sha256=f["image_sha256"],
                             merged_tags=dict(general=tags)) for k, f in manifest["frames"].items()}
            run["results"][name] = dict(**flags, profile_sha256=profile, cost_us=0, frames=cells)
        return dict(manifest=manifest, labels=self.labels, vocabulary=self.vocabulary, run=run)

    def test_sealed_search_to_benchmark_report(self):
        self.seal_cohort(100, 25)
        self.check_report(preliminary=False)

    def test_final_100_search_20_control_groups(self):
        self.seal_cohort(100, 20)
        self.check_report(preliminary=False)

    def test_preliminary_99_search_20_control_groups(self):
        self.seal_cohort(99, 20)
        self.check_report(preliminary=True)

    def test_preliminary_100_search_19_control_groups(self):
        self.seal_cohort(100, 19)
        self.check_report(preliminary=True)

    def check_report(self, *, preliminary):
        profiles = self.select_profiles()
        inputs = self.score_inputs(profiles)
        pins = benchmark.BenchmarkPins(
            search_sha256=self.manager_run["snapshot_digest"], manifest_sha256=digest(inputs["manifest"]),
            run_sha256=digest(inputs["run"]), control_groups=self.controls,
            a_sha256=profiles["A"], final="P01", final_sha256=profiles["P01"])
        summary = scorer.score(**inputs, manifest_sha256=pins.manifest_sha256, run_sha256=pins.run_sha256)
        self.assertEqual(summary["status"], "research_only")
        self.assertIs(summary["eligible"], False)
        self.assertIs(summary["preliminary"], preliminary)
        self.assertEqual(summary["selected"], "P01")
        matrix = benchmark.build_plan(pins=pins, snapshot=self.snapshot, **inputs)
        self.assertIs(matrix["preliminary"], preliminary)
        self.assertEqual(len(matrix["cells"]), 30)
        plan_pin = digest(matrix)
        observations = []
        for cell in matrix["cells"]:
            size = cell["size"]
            self.assertEqual(cell["frames"], self.keys[:size] if size <= len(self.keys) else [])
            row = observation(cell)
            observations.append(row)
            if not cell["frames"]:
                self.assertEqual(row["gap"], "short")
                continue
            if cell["profile"] == "P01":
                row["end_ns"] += 10**9
                row["metrics"]["cost_rub"] = .67
            row["metrics"]["traffic_bytes"] = 128 * cell["size"]
            if cell["mode"] == "warm":
                del row["metrics"]["ram_mib"]
                row["gaps"]["ram_mib"] = "not_recorded"
        journal = dict(plan_sha256=plan_pin, observations=observations)
        journal_pin = digest(journal)
        result = benchmark.project(pins=pins, snapshot=self.snapshot, **inputs, plan=matrix,
                                   plan_sha256=plan_pin, journal=journal, journal_sha256=journal_pin)
        rows = result["measurements"]
        self.assertEqual(len(rows), 30)
        self.assertEqual(digest(rows), result["measurements_sha256"])

        previews = {k: preview(self.originals[k]) for k in self.keys}
        records = {f["id"]: dict(part="search", image_sha256=f["image_sha256"],
                                 pixel_sha256=f["pixel_sha256"], preview_sha256=pin(previews[f["id"]]))
                   for f in self.snapshot["frames"]}
        sources = SourcePins(
            split=self.split, run_id=self.access.run_id, attempt=self.attempt, a_attempt=self.a_attempt,
            plan_sha256=self.manager_run["plan_digest"], versions_sha256=digest(self.manager_run["versions"]),
            split_sha256=self.seal, search_sha256=pins.search_sha256, control_groups=self.controls,
            manifest_sha256=pins.manifest_sha256, run_sha256=pins.run_sha256,
            a_sha256=pins.a_sha256, final=pins.final, final_sha256=pins.final_sha256,
            journal_sha256=digest(dict(benchmark=journal_pin, previews=digest(records))),
            previews_sha256=digest(records), evidence_sha256=None,
            measurements_sha256=result["measurements_sha256"], synthetic=True)
        log = []

        def record(entry):
            log.append(entry)
            return True

        def prepare(measurements):
            return prepare_package(
                self.packages, catalog=self.catalog, access=self.access, sources=sources,
                replay_base=self.replay_base, replay_configs=self.configs, **inputs,
                previews=previews, preview_records=records, evidence={}, measurements=measurements,
                record_prepared=record)

        altered = deepcopy(rows)
        altered[0]["result"]["cost_rub"] = 0
        with self.assertRaises(ValueError):
            prepare(altered)
        self.assertFalse(log)
        self.assertFalse(list(self.packages.iterdir()))
        prepared = prepare(rows)
        self.assertEqual(log, [prepared])
        self.assertEqual(OptimizerEvaluator(self.catalog).pin_final(self.access, self.attempt),
                         profiles["P01"])

        def issue(source):
            return issue_report(self.packages, self.reports, catalog=self.catalog, access=self.access,
                                sources=source, prepared=log[0])

        with self.assertRaises(ValueError):
            issue(replace(sources, measurements_sha256=digest(altered)))
        self.assertFalse(list(self.reports.iterdir()))
        html = issue(sources).read_text(encoding="utf-8")
        count = len(self.keys)
        status = "Предварительно · " if preliminary else ""
        self.assertIn(f"<h1>СИНТЕТИКА · {status}Search · A → P01</h1>", html)
        self.assertEqual("Предварительно" in html, preliminary)
        self.assertIn(f"Кадров: {count}. Превью: {count}. Только для исследования.", html)
        for title, extra, share, f1 in (("База · A", count, "50.0%", "0.500"),
                                        ("Финал · P01", 0, "100.0%", "0.667")):
            self.assertIn(f"<strong>{title}</strong> — совпадений: {count}, "
                          f"пропусков: {count} (вне словаря: {count}), не подтверждено: {extra}. "
                          f"Macro по всем: доля совпадений {share}, полнота 50.0%, F1 {f1}.", html)
        self.check_previews(html)
        self.check_matrix(html)
        for marker in ("closed", "reference_only_", "private/", "frame-", "linked-", str(self.root),
                       self.root.as_posix(), "file://", self.seal, pins.search_sha256):
            self.assertNotIn(marker, html)
        for row in self.closed:
            for value in row:
                self.assertNotIn(value, html)
        for frame in self.snapshot["frames"]:
            self.assertNotIn(frame["label_sha256"], html)
        with self.catalog.open() as db:
            self.assertFalse(db.execute("SELECT 1 FROM optimizer_split_reveals").fetchone())

    def check_previews(self, html):
        cards = re.findall(r"<article>(.*?)</article>", html, re.DOTALL)
        self.assertEqual(len(cards), len(self.keys))
        self.assertEqual(html.count("<img"), len(cards))
        self.assertEqual(html.count("data:image/"), len(cards))
        self.assertEqual(html.count(";base64,"), len(cards))
        original_pins = {pin(raw) for raw in self.originals.values()}
        for raw in self.originals.values():
            self.assertNotIn(b64encode(raw).decode("ascii"), html)
        seen = set()
        for index, (key, card) in enumerate(zip(self.keys, cards, strict=True), 1):
            with self.subTest(card=index):
                self.assertIn(f"<h2>Кадр {index} · A: 2 → P01: 1 · общих: 1</h2>", card)
                sources = re.findall(r'src="data:image/jpeg;base64,([^"]+)"', card)
                self.assertEqual(len(sources), 1)
                raw = b64decode(sources[0], validate=True)
                self.assertNotIn(pin(raw), original_pins)
                self.assertNotIn(b"\x89PNG\r\n\x1a\n", raw)
                with Image.open(BytesIO(raw), formats=["JPEG"]) as decoded:
                    self.assertEqual(decoded.size, (40, 30))
                    self.assertEqual(decoded.mode, "RGB")
                    gray = self.colors[key]
                    self.assertEqual(decoded.getextrema(), ((gray, gray),) * 3)
                    seen.add(decoded.getpixel((0, 0)))
        self.assertEqual(len(seen), len(self.keys))
        self.assertTrue(seen.isdisjoint((self.colors[r["frame_id"]],) * 3 for r in self.closed))

    def check_matrix(self, html):
        self.assertIn("<th>A</th><th>Финал · P01</th>", html)
        rows = re.findall(r"<tr><th>([^<]+)</th><td>(.*?)</td><td>(.*?)</td></tr>", html)
        self.assertEqual(len(rows), 15)
        cells = {key: (a, final) for key, a, final in rows}
        for size in (1, 5, 10, 50, 100):
            for mode in ("Холодный", "Прогретый", "Из кэша"):
                key = f"{size} · {mode}"
                self.assertIn(key, cells)
                for cell, wall, cost in zip(cells[key], (1, 2), (.34, .67), strict=True):
                    with self.subTest(key=key, wall=wall):
                        if size > len(self.keys):
                            self.assertEqual(cell, "— нет замера: мало кадров search")
                            continue
                        self.assertIn(f"<summary>0.25 / {wall} с · {size / wall:g} кадр/с</summary>", cell)
                        self.assertIn(f"Трафик, байт: {size * 128};", cell)
                        self.assertIn(f"Расход, ₽: {cost};", cell)
                        self.assertIn(f"Вызовы: {0 if mode == 'Из кэша' else size};", cell)
                        self.assertIn("VRAM, МиБ: — нет замера: исполнитель недоступен;", cell)
                        ram = "— нет замера: показатель не записан" if mode == "Прогретый" else "42"
                        self.assertIn(f"<small>RAM, МиБ: {ram};", cell)
                        self.assertIn("Доставка, с: 0.1; Модели, с: 0.2; Импорт, с: 0.05; "
                                      "Сборка, с: 0.1; Экспорт, с: 0.05", cell)
