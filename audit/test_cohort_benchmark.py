"""Synthetic private projections; real scorer and visual report contracts."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import unittest

from manager.optimizer_contract import digest, snapshot_digest

from . import cohort_benchmark as benchmark, cohort_visual_report as report
from . import danbooru_cohort_scorer as scorer
from .cohort_visual_package import _projection


def inputs(count=10, controls=20, final="C", groups=5):
    vocabulary = b"name,category\nx,0\n"
    frames = [dict(id=f"frame-{i:03}", image_sha256=digest(i), pixel_sha256=digest([i]),
                   label_status="unverified", label_sha256=sha256(b"x").hexdigest())
              for i in range(count)]
    snapshot = dict(schema_version=1, vocabulary_sha256=sha256(vocabulary).hexdigest(),
                    frames=frames)
    profiles = {name: digest(name) for name in ("A", "C")}
    # A canonical manifest digest alone does not pin dictionary iteration order.
    rows = {f["id"]: dict(group=f"group-{i % groups}", size="small",
                          image_sha256=f["image_sha256"], label_sha256=f["label_sha256"])
            for i, f in enumerate(reversed(frames))}
    manifest = dict(schema="cohort-score-v1", part="search", frames=rows, profiles=profiles,
                    control_groups=controls, search_sha256=snapshot_digest(snapshot),
                    vocabulary_sha256=snapshot["vocabulary_sha256"])
    flags = dict(mode="reuse_only", complete=True, model_calls=dict.fromkeys(scorer.CALLS, 0))
    run = dict(**flags, part="search", manifest_sha256=digest(manifest), results={})
    for name, pin in profiles.items():
        cells = {key: dict(complete=True, image_sha256=row["image_sha256"],
                           merged_tags=dict(general=["x"])) for key, row in rows.items()}
        run["results"][name] = dict(**flags, profile_sha256=pin, frames=cells, cost_us=1)
    pins = benchmark.BenchmarkPins(snapshot_digest(snapshot), digest(manifest), digest(run),
                                   controls, profiles["A"], final, profiles[final])
    return dict(pins=pins, snapshot=snapshot, manifest=manifest, vocabulary=vocabulary,
                labels={key: dict(general=["x"]) for key in rows}, run=run)


def observation(cell):
    frames = cell["frames"]
    if not frames:
        return dict(cell_sha256=digest(cell), gap="short")
    calls = dict.fromkeys(scorer.CALLS, 0)
    if cell["mode"] != "reuse_only":
        calls["wd_inference"] = len(frames)
    metrics = dict(calls=calls, traffic_bytes=128, cost_rub=.34, ram_mib=42,
                   delivery_s=.1, models_s=.2, import_s=.05, assembly_s=.1, export_s=.05)
    return dict(cell_sha256=digest(cell), frames=list(frames), start_ns=10, end_ns=10**9 + 10,
                captions={key: 250_000_010 + i for i, key in enumerate(reversed(frames))},
                metrics=metrics, gaps=dict(vram_mib="unavailable"))


def case(**kwargs):
    source = inputs(**kwargs)
    plan = benchmark.build_plan(**source)
    journal = dict(plan_sha256=digest(plan), observations=list(map(observation, plan["cells"])))
    return dict(**source, plan=plan, plan_sha256=digest(plan),
                journal=journal, journal_sha256=digest(journal))


class Benchmark(unittest.TestCase):
    def test_scorer_boundaries_and_full_matrix(self):
        for n, controls, groups, preliminary in ((99, 20, 5, True), (100, 19, 5, True),
                                                 (100, 20, 5, False), (100, 20, 4, True)):
            with self.subTest(n=n, controls=controls, groups=groups):
                data = case(count=n, controls=controls, groups=groups)
                self.assertIs(data["plan"]["preliminary"], preliminary)
                result = benchmark.project(**data)
                rows = result["measurements"]
                _projection(rows, result["measurements_sha256"], [])
                self.assertEqual(len(rows), 30)
                self.assertEqual({(r["size"], r["mode"], r["profile"]) for r in rows},
                                 {(s, m, p) for s in (1, 5, 10, 50, 100)
                                  for m in ("cold", "warm", "reuse_only") for p in ("A", "C")})
                for row in rows:
                    size, value = row["size"], row["result"]
                    if size > n:
                        self.assertEqual(value, {"gap": "short"})
                        continue
                    self.assertEqual(value["frames"], [f"frame-{i:03}" for i in range(size)])
                    self.assertEqual((value["first_s"], value["wall_s"]), (.25, 1))
                    self.assertEqual(value["calls"], 0 if row["mode"] == "reuse_only" else size)
                    self.assertEqual((value["traffic_bytes"], value["cost_rub"]), (128, .34))
                    self.assertNotIn("vram_mib", value)
                    self.assertEqual(value["gaps"]["vram_mib"], "unavailable")

    def test_final_a_and_documented_gaps(self):
        data = case(final="A")
        log = data["journal"]["observations"]
        log[0] = dict(cell_sha256=log[0]["cell_sha256"], gap="budget")
        del log[1]["metrics"]["cost_rub"]
        log[1]["gaps"]["cost_rub"] = "not_recorded"
        data["journal_sha256"] = digest(data["journal"])
        rows = benchmark.project(**data)["measurements"]
        self.assertEqual(len(rows), 15)
        self.assertEqual(rows[0]["result"], {"gap": "budget"})
        self.assertNotIn("cost_rub", rows[1]["result"])
        html = report._benchmarks(rows, [f["id"] for f in data["snapshot"]["frames"]], "A")
        self.assertIn(report.GAPS["budget"], html)
        self.assertIn(report.GAPS["not_recorded"], html)

    def test_independent_pins_and_rebuilt_plan(self):
        original = case()
        for field in ("journal_sha256", "plan_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                benchmark.project(**dict(original, **{field: digest("other")}))
        for field in ("search_sha256", "manifest_sha256", "run_sha256", "final_sha256", "a_sha256"):
            pins = replace(original["pins"], **{field: digest("other")})
            with self.subTest(field=field), self.assertRaises(ValueError):
                benchmark.project(**dict(original, pins=pins))
        changed = deepcopy(original)
        changed["journal"]["observations"][0]["metrics"]["cost_rub"] = 0
        with self.assertRaises(ValueError):
            benchmark.project(**changed)
        changed["journal"]["plan_sha256"] = digest("another plan")
        changed["journal_sha256"] = digest(changed["journal"])
        with self.assertRaises(ValueError):
            benchmark.project(**changed)
        original["plan"]["cells"][0]["frames"] = ["closed"]
        original["plan_sha256"] = digest(original["plan"])
        log = original["journal"]
        log["plan_sha256"] = original["plan_sha256"]
        log["observations"][0] = observation(original["plan"]["cells"][0])
        original["journal_sha256"] = digest(log)
        with self.assertRaises(ValueError):
            benchmark.project(**original)

    def test_invalid_search_even_with_matching_hashes(self):
        for issue in ("closed", "duplicate_image", "duplicate_pixels", "inference"):
            data = inputs()
            manifest, run = data["manifest"], data["run"]
            a, b = data["snapshot"]["frames"][:2]
            if issue == "closed":
                manifest["frames"][a["id"]]["part"] = "closed"
            elif issue == "duplicate_image":
                a["image_sha256"] = manifest["frames"][a["id"]]["image_sha256"] = b["image_sha256"]
                for profile in run["results"].values():
                    profile["frames"][a["id"]]["image_sha256"] = b["image_sha256"]
            elif issue == "duplicate_pixels":
                a["pixel_sha256"] = b["pixel_sha256"]
            else:
                run["model_calls"]["wd_inference"] = 1
            manifest["search_sha256"] = snapshot_digest(data["snapshot"])
            run["manifest_sha256"] = digest(manifest)
            data["pins"] = replace(data["pins"], search_sha256=manifest["search_sha256"],
                                   manifest_sha256=digest(manifest), run_sha256=digest(run))
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                benchmark.build_plan(**data)

    def test_bad_evidence_even_with_authenticated_journal(self):
        original = case()
        for mutate in (
            lambda rows: rows.pop(),
            lambda rows: rows.append(rows[0]),
            lambda rows: rows.__setitem__(1, rows[0]),
            lambda rows: rows[6]["frames"].reverse(),
            lambda rows: rows[6]["frames"].__setitem__(1, "frame-000"),
            lambda rows: rows[0]["captions"].update(closed=20),
            lambda rows: rows[0].pop("captions"),
            lambda rows: rows[0].update(captions={}),
            lambda rows: rows[0].update(start_ns=300_000_000),
            lambda rows: rows[0].update(end_ns=20),
            lambda rows: rows[0].update(end_ns=10),
            lambda rows: rows[0]["metrics"].update(models_s=.99),
            lambda rows: rows[0]["metrics"].update(cost_rub=-1),
            lambda rows: rows[0]["metrics"].update(traffic_bytes=True),
            lambda rows: rows[0]["metrics"].pop("traffic_bytes"),
            lambda rows: rows[0]["gaps"].update(cost_rub="budget"),
            lambda rows: rows[0]["gaps"].update(vram_mib="missing"),
            lambda rows: rows[4]["metrics"]["calls"].update(extra=1),
            lambda rows: rows[4]["metrics"]["calls"].update(wd_inference=True),
            lambda rows: rows[4]["metrics"]["calls"].pop("wd_load"),
            lambda rows: (rows[4]["metrics"].pop("calls"), rows[4]["gaps"].update(calls="failed")),
            lambda rows: rows[-1].update(gap="missing"),
            lambda rows: rows[-1].update(gap="failed"),
        ):
            data = deepcopy(original)
            mutate(data["journal"]["observations"])
            data["journal_sha256"] = digest(data["journal"])
            with self.subTest(line=mutate.__code__.co_firstlineno), self.assertRaises(ValueError):
                benchmark.project(**data)
