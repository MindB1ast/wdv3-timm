"""Invented synthetic names, pins and timings only. Lightweight; no I/O."""
import copy
import json
from hashlib import sha256
import unittest

from audit.danbooru_cohort_scorer import CALLS, digest as old_digest, score as old_score
from manager import pod_metrics as pod
from manager.optimizer_contract import snapshot_digest
from manager.pod_metrics import PodMetricsError, StreamingScorer, digest as pod_digest


def pin(text):
    return sha256(text.encode()).hexdigest()


VOCAB = b"name,category\nx,0\ny,0\nz,0\nsecret_character,4\nsafe_rating,9\n"
_DIMS = {"small": (10, 10), "medium": (600, 600), "large": (2000, 2000)}


def body_for(frame_id, image, label, orig_group, size):
    width, height = _DIMS[size]
    return dict(id=frame_id, image_sha256=image, label_sha256=label,
                label_status="unverified", evidence={}, width=width, height=height,
                group=orig_group, pixel_sha256=pin("pixel-" + frame_id))


def rows_for_frames(frames):
    """optimizer_split_frames projection rows for a frames-dict fixture.

    ``group_key`` is the split group (frames row ``group``); the body keeps
    a deliberately different snapshot ``group`` so tests prove the split
    column -- never the body group -- is the cohort group.
    """
    rows = []
    for i, (key, row) in enumerate(frames.items()):
        rows.append(dict(
            ref=f"{i:032x}", frame_id=key, group_key=row["group"], part="search",
            image_sha256=row["image_sha256"], label_sha256=row["label_sha256"],
            frame_body=body_for(key, row["image_sha256"], row["label_sha256"],
                                "orig-" + row["group"], row["size"])))
    return rows


def search_pin_for_rows(rows):
    """Search-snapshot pin over representative (unique-pixel) search bodies."""
    bodies = {}
    for row in sorted((r for r in rows if r["part"] == "search"),
                      key=lambda r: r["frame_id"]):
        body = row["frame_body"]
        bodies.setdefault(body["pixel_sha256"], copy.deepcopy(body))
    subset = dict(schema_version=1,
                  vocabulary_sha256=sha256(VOCAB).hexdigest(),
                  frames=[bodies[k] for k in sorted(bodies, key=lambda k: bodies[k]["id"])])
    return snapshot_digest(subset)


def assignments_pin_for_rows(rows):
    return pod.group_assignments_sha256(rows)


class PodMetrics(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(schema="cohort-score-v1", part="search", frames={}, profiles={},
                             vocabulary_sha256=sha256(VOCAB).hexdigest())
        self.labels = {}
        self.predictions = {}
        self.costs = {}
        self.frame(0, ["y", "x", "private_oov", "y"], "private_oov x y")
        self.frame(1, ["y"], "y")
        self.set_profile("A", [["x", "z"], ["y"]], cost=100)

    def frame(self, i, tags, canonical):
        key = f"private-id-{i}"
        self.manifest["frames"][key] = dict(image_sha256=pin(key), label_sha256=pin(canonical),
                                            group=f"private-group-{i}",
                                            size="small" if i < 5 else "large")
        self.labels[key] = dict(general=list(tags), character=["secret_character"])

    def set_profile(self, name, preds, cost=100):
        self.manifest["profiles"][name] = pin(name)
        self.predictions[name] = preds
        self.costs[name] = cost

    def split_manifest(self, closed_count=0, extra_search=0):
        """Trusted Manager split manifest (optimizer_data._persist_split shape)."""
        if type(closed_count) is not int or closed_count < 0:
            closed_count = 0
        groups, seen = [], set()
        for row in self.manifest["frames"].values():
            if row["group"] not in seen:
                seen.add(row["group"])
                groups.append([row["group"], "search"])
        groups.extend([f"private-extra-{i}", "search"] for i in range(extra_search))
        groups.extend([f"control-group-{i}", "closed"] for i in range(closed_count))
        return dict(schema_version=1, source_digest=pin("source"),
                    vocabulary_sha256=sha256(VOCAB).hexdigest(),
                    closed_snapshot=pin("closed"), groups=groups,
                    pod_preparation=pin("evidence"))

    def old_calculate(self):
        keys = list(self.manifest["frames"])
        results = {}
        for name, preds in self.predictions.items():
            frames = {key: dict(complete=True,
                                image_sha256=self.manifest["frames"][key]["image_sha256"],
                                merged_tags=dict(general=list(tags),
                                                 character=["secret_character"],
                                                 ratings=["safe_rating"]))
                      for key, tags in zip(keys, preds, strict=True)}
            results[name] = dict(complete=True, mode="reuse_only",
                                 model_calls=dict.fromkeys(CALLS, 0),
                                 cost_us=self.costs[name], profile_sha256=pin(name),
                                 frames=frames)
        run = dict(part="search", complete=True, mode="reuse_only",
                   model_calls=dict.fromkeys(CALLS, 0), results=results,
                   manifest_sha256=old_digest(self.manifest))
        return old_score(self.manifest, self.labels, VOCAB, run,
                         manifest_sha256=old_digest(self.manifest),
                         run_sha256=old_digest(run))

    def streaming_calculate(self, *, interleaved=False, measurements=None, costs=None,
                            predictions=None, control_groups=0, frames=None,
                            split_rows=None, reverse_feed=False,
                            references=None, general_vocabulary=VOCAB,
                            generator_tags=False):
        measurements = measurements or {}
        costs = costs or self.costs
        predictions = self.predictions if predictions is None else predictions
        frames_dict = self.manifest["frames"] if frames is None else frames
        rows = rows_for_frames(frames_dict) if split_rows is None else split_rows
        split = self.split_manifest(control_groups)
        scorer = StreamingScorer(
            manifest=split, manifest_sha256=pod_digest(split),
            vocabulary_sha256=sha256(VOCAB).hexdigest(),
            profiles=dict(self.manifest["profiles"]),
            split_frames=rows, search_snapshot_sha256=search_pin_for_rows(rows),
            group_assignments_sha256=assignments_pin_for_rows(rows),
            references=self.labels if references is None else references,
            general_vocabulary=general_vocabulary, control_groups=control_groups,
            run_complete=True, run_mode="reuse_only",
            run_model_calls=dict.fromkeys(pod.CALLS, 0))

        def tags(values):
            return (t for t in values) if generator_tags else list(values)

        def begin(name):
            scorer.begin_profile(name, profile_sha256=pin(name), cost_us=costs[name],
                                 complete=True, mode="reuse_only",
                                 model_calls=dict.fromkeys(pod.CALLS, 0),
                                 measurements=measurements.get(name))

        def add(name, idx, key):
            scorer.add_frame(name, key,
                             image_sha256=frames_dict[key]["image_sha256"],
                             general_tags=tags(predictions[name][idx]))

        keys = list(frames_dict)
        if interleaved:
            for name in predictions:
                begin(name)
            for idx, key in enumerate(keys):
                for name in predictions:
                    add(name, idx, key)
            for name in predictions:
                scorer.end_profile(name)
        else:
            order = list(enumerate(keys))
            if reverse_feed:
                order.reverse()
            for name, preds in predictions.items():
                begin(name)
                for idx, key in order:
                    add(name, idx, key)
                scorer.end_profile(name)
        return scorer.finalize()

    def assert_parity(self, new, old):
        self.assertEqual(new["selected"], old["selected"])
        self.assertEqual(new["frames"], old["frames"])
        self.assertEqual(new["groups"], old["groups"])
        self.assertEqual(new["preliminary"], old["preliminary"])
        self.assertEqual(new["cost_us"], old["cost_us"])
        self.assertEqual(new["status"], "research_only")
        self.assertFalse(new["eligible"])
        for name, old_profile in old["profiles"].items():
            new_profile = new["profiles"][name]
            self.assertEqual(new_profile["frames"], old_profile["frames"])
            self.assertEqual(new_profile["oov"], old_profile["oov"])
            for scope in ("all", "reachable"):
                self.assertEqual(new_profile[scope], old_profile[scope], (name, scope))

    def fresh_scorer(self, **overrides):
        control = overrides.get("control_groups", 0)
        split = self.split_manifest(control)
        rows = rows_for_frames(self.manifest["frames"])
        args = dict(manifest=split, manifest_sha256=pod_digest(split),
                    vocabulary_sha256=sha256(VOCAB).hexdigest(),
                    profiles=dict(self.manifest["profiles"]),
                    split_frames=rows,
                    search_snapshot_sha256=search_pin_for_rows(rows),
                    group_assignments_sha256=assignments_pin_for_rows(rows),
                    references=self.labels,
                    general_vocabulary=VOCAB,
                    run_complete=True, run_mode="reuse_only",
                    run_model_calls=dict.fromkeys(pod.CALLS, 0),
                    control_groups=control)
        args.update(overrides)
        if "group_assignments_sha256" not in overrides:
            effective = overrides.get("split_frames", rows)
            try:
                args["group_assignments_sha256"] = assignments_pin_for_rows(effective)
            except Exception:
                args["group_assignments_sha256"] = "0" * 64
        return StreamingScorer(**args)

    def begin_a(self, scorer, **kw):
        kw.setdefault("profile_sha256", pin("A"))
        kw.setdefault("cost_us", 100)
        kw.setdefault("complete", True)
        kw.setdefault("mode", "reuse_only")
        kw.setdefault("model_calls", dict.fromkeys(pod.CALLS, 0))
        scorer.begin_profile("A", **kw)

    # -- parity with the old scorer --

    def test_hand_oracle_parity_bindings_and_no_private_output(self):
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        a = new["profiles"]["A"]
        self.assertEqual((a["all"]["matches"], a["all"]["emitted"], a["all"]["reference"],
                          a["all"]["missing"], a["all"]["unconfirmed"], a["oov"]),
                         (2, 3, 4, 2, 1, 1))
        self.assertEqual(a["all"]["micro"], dict(match_share=2/3, recall=1/2, f1=4/7))
        self.assertEqual(a["all"]["macro"], dict(match_share=3/4, recall=2/3, f1=12/17))
        self.assertEqual(a["reachable"]["micro"], dict.fromkeys(("match_share", "recall", "f1"), 2/3))
        self.assertEqual(a["reachable"]["macro"], dict.fromkeys(("match_share", "recall", "f1"), 3/4))
        digest = new.pop("result_sha256")
        self.assertEqual(digest, pod_digest(new))
        self.assertEqual(new["bindings"]["manifest_sha256"], pod_digest(self.split_manifest(0)))
        self.assertEqual(new["bindings"]["control_groups"], 0)
        self.assertEqual(new["bindings"]["search_groups"], 2)
        self.assertEqual(new["bindings"]["vocabulary_sha256"], sha256(VOCAB).hexdigest())
        self.assertEqual(new["bindings"]["profiles"], {"A": pin("A")})
        rows = rows_for_frames(self.manifest["frames"])
        self.assertEqual(new["bindings"]["search_snapshot_sha256"],
                         search_pin_for_rows(rows))
        self.assertEqual(a["profile_sha256"], pin("A"))
        self.assertEqual(a["delta_vs_a"]["cost_us"], 0)
        self.assertEqual(a["delta_vs_a"]["all"]["macro"]["f1"], 0.0)
        self.assertEqual(a["coverage"]["count"], 2)
        self.assertTrue(a["coverage"]["complete"])
        self.assertEqual(len(a["coverage"]["bitmap_sha256"]), 64)
        self.assertEqual(a["output_commitment"]["count"], 2)
        self.assertEqual(len(a["output_commitment"]["sha256"]), 64)
        self.assertEqual(a["tag_delta_commitment"]["count"], 2)
        self.assertEqual(len(a["tag_delta_commitment"]["sha256"]), 64)
        self.assertNotIn("xor", json.dumps(a))
        text = json.dumps(new)
        for secret in ("private-id-0", "private-group-0", "private_oov",
                       "secret_character", "safe_rating", '"x"'):
            self.assertNotIn(secret, text)
        self.assertFalse(hasattr(pod, "project"))

    def test_empty_denominators_and_oov_parity(self):
        self.frame(0, [], "")
        self.frame(1, ["unknown"], "unknown")
        self.set_profile("A", [[], []])
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        for scope in ("all", "reachable"):
            for mode in ("micro", "macro"):
                self.assertEqual(new["profiles"]["A"][scope][mode],
                                 dict.fromkeys(("match_share", "recall", "f1"), 0))
        self.set_profile("A", [["x"], []])
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        self.assertEqual(new["profiles"]["A"]["all"]["unconfirmed"], 1)

    def test_selection_parity_recall_cost_and_ties(self):
        self.set_profile("A", [["x", "y", "z"], ["x", "y", "z"]], cost=100)
        self.set_profile("C", [["x"], ["y"]], cost=1)
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        self.assertEqual(new["selected"], "A")
        self.set_profile("E", [["x", "y", "z"], ["x", "y", "z"]], cost=99)
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        self.assertEqual(new["selected"], "E")
        self.costs["E"] = 100
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        self.assertEqual(new["selected"], "A")
        self.set_profile("G-fast", [["x", "y"], ["y"]], cost=200)
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        self.assertEqual(new["selected"], "G-fast")

    def test_selection_uses_all_not_reachable_or_micro(self):
        self.frame(0, ["x", "private_oov"], "private_oov x")
        self.set_profile("A", [["x"], []], cost=1)
        self.set_profile("C", [[], ["y"]], cost=100)
        new = self.streaming_calculate()
        self.assert_parity(new, self.old_calculate())
        a, c = new["profiles"]["A"], new["profiles"]["C"]
        self.assertEqual(a["reachable"], c["reachable"])
        self.assertEqual(a["all"]["micro"], c["all"]["micro"])
        self.assertEqual(new["selected"], "C")

    def test_frame_major_profile_major_and_iterable_frames(self):
        for i in range(2, 5):
            self.frame(i, ["x"], "x")
        self.set_profile("A", [["x", "z"], ["y"], [], ["x"], ["z"]], cost=100)
        self.set_profile("C", [["x", "y"], [], ["x"], ["x"], []], cost=50)
        sequential = self.streaming_calculate(generator_tags=True)
        framed = self.streaming_calculate(interleaved=True, generator_tags=True)
        self.assertEqual(sequential, framed)
        self.assert_parity(sequential, self.old_calculate())
        calls = []

        def provider(key):
            calls.append(key)
            return list(self.labels[key]["general"])

        rows = rows_for_frames(self.manifest["frames"])
        via_iterable = self.streaming_calculate(
            split_rows=list(reversed(rows)), references=provider)
        self.assertEqual(via_iterable, sequential)
        self.assertEqual(len(calls), 10)  # provider consulted per profile-frame

    def test_preliminary_boundary_with_control_groups(self):
        manifest = dict(schema="cohort-score-v1", part="search", frames={}, profiles={"A": pin("A")},
                        vocabulary_sha256=sha256(VOCAB).hexdigest(), control_groups=20)
        labels = {}
        for i in range(100):
            key = f"frame-{i:03d}"
            manifest["frames"][key] = dict(image_sha256=pin(key), label_sha256=pin("x"),
                                           group=f"group-{i % 10}", size="small")
            labels[key] = dict(general=["x"])
        split = dict(schema_version=1, source_digest=pin("source"),
                     vocabulary_sha256=sha256(VOCAB).hexdigest(),
                     closed_snapshot=pin("closed"),
                     groups=[[f"group-{i}", "search"] for i in range(10)]
                     + [[f"control-{i}", "closed"] for i in range(20)])
        rows = rows_for_frames(manifest["frames"])
        scorer = StreamingScorer(manifest=split, manifest_sha256=pod_digest(split),
                                 vocabulary_sha256=sha256(VOCAB).hexdigest(),
                                 profiles={"A": pin("A")}, split_frames=rows,
                                 search_snapshot_sha256=search_pin_for_rows(rows),
                                 group_assignments_sha256=assignments_pin_for_rows(rows),
                                 references=labels, general_vocabulary=VOCAB,
                                 run_complete=True, run_mode="reuse_only",
                                 run_model_calls=dict.fromkeys(pod.CALLS, 0))
        scorer.begin_profile("A", profile_sha256=pin("A"), cost_us=1, complete=True,
                             mode="reuse_only",
                             model_calls=dict.fromkeys(pod.CALLS, 0))
        for key, row in manifest["frames"].items():
            scorer.add_frame("A", key, image_sha256=row["image_sha256"], general_tags=["x"])
        scorer.end_profile("A")
        result = scorer.finalize()
        self.assertFalse(result["preliminary"])
        self.assertEqual((result["frames"], result["groups"]), (100, 10))
        self.assertEqual(result["bindings"]["control_groups"], 20)

    # -- streaming consumption / coverage --

    def test_predictions_are_consumed_not_retained(self):
        preds = [["x", "z"], ["y"]]
        self.set_profile("A", preds)
        scorer = self.fresh_scorer()
        self.begin_a(scorer)
        keys = list(self.manifest["frames"])
        gen = (t for t in preds[0])
        scorer.add_frame("A", keys[0], image_sha256=pin(keys[0]), general_tags=gen)
        self.assertEqual(list(gen), [])
        scorer.add_frame("A", keys[1], image_sha256=pin(keys[1]), general_tags=preds[1])
        preds[0].append("y")  # mutating caller data after consumption changes nothing
        preds[1].append("z")
        scorer.end_profile("A")
        a = scorer.finalize()["profiles"]["A"]
        self.assertEqual((a["all"]["matches"], a["all"]["emitted"]), (2, 3))

    def test_coverage_rejections(self):
        keys = list(self.manifest["frames"])
        images = {k: self.manifest["frames"][k]["image_sha256"] for k in keys}

        def add(scorer, key, tags=("x",)):
            scorer.add_frame("A", key, image_sha256=images[key], general_tags=list(tags))

        for case in ("missing", "duplicate", "unknown", "wrong_image", "after_end", "unsealed"):
            with self.subTest(case=case):
                scorer = self.fresh_scorer()
                self.begin_a(scorer)
                if case == "missing":
                    add(scorer, keys[0])
                    with self.assertRaises(PodMetricsError):
                        scorer.end_profile("A")
                    with self.assertRaises(PodMetricsError):
                        scorer.finalize()
                elif case == "duplicate":
                    add(scorer, keys[0])
                    with self.assertRaises(PodMetricsError):  # refused at once
                        add(scorer, keys[0])
                elif case == "unknown":
                    with self.assertRaises(PodMetricsError):
                        scorer.add_frame("A", "no-such-frame", image_sha256=pin("nope"),
                                         general_tags=[])
                elif case == "wrong_image":
                    with self.assertRaises(PodMetricsError):
                        scorer.add_frame("A", keys[0], image_sha256=pin("other"),
                                         general_tags=[])
                elif case == "after_end":
                    add(scorer, keys[0])
                    add(scorer, keys[1], ("y",))
                    scorer.end_profile("A")
                    with self.assertRaises(PodMetricsError):
                        add(scorer, keys[0])
                else:
                    add(scorer, keys[0])
                    add(scorer, keys[1], ("y",))
                    with self.assertRaises(PodMetricsError):
                        scorer.finalize()

    # -- headers, versions, vocabulary --

    def test_header_and_constructor_rejections(self):
        def begin_with(**kw):
            scorer = self.fresh_scorer()
            args = dict(profile_sha256=pin("A"), cost_us=100, complete=True,
                        mode="reuse_only", model_calls=dict.fromkeys(pod.CALLS, 0))
            args.update(kw)
            scorer.begin_profile("A", **args)

        cases = [
            dict(profile_sha256=pin("other")), dict(cost_us=True), dict(cost_us=-1),
            dict(cost_us=1.5), dict(complete=1), dict(mode="reuse"),
            dict(model_calls=None), dict(model_calls={}),
            dict(model_calls=dict.fromkeys(pod.CALLS, 1)),
            dict(model_calls=dict.fromkeys(pod.CALLS, 0) | {"extra": 1}),
            dict(measurements={"duration_us": -1}),
            dict(measurements={"bad key": 1}),
            dict(measurements={"cost_us": 100}),
            dict(measurements={"duration_us": 1.5}),
            dict(measurements={f"m{i}": 0 for i in range(33)}),
        ]
        for kw in cases:
            with self.subTest(kw=sorted(kw)):
                with self.assertRaises(PodMetricsError):
                    begin_with(**kw)
        scorer = self.fresh_scorer()
        self.begin_a(scorer)
        with self.assertRaises(PodMetricsError):
            self.begin_a(scorer)
        with self.assertRaises(PodMetricsError):
            scorer.begin_profile("Z", profile_sha256=pin("Z"), cost_us=1, complete=True,
                                 mode="reuse_only",
                                 model_calls=dict.fromkeys(pod.CALLS, 0))
        # A missing mandatory header argument is a public-input TypeError:
        # it surfaces as PodMetricsError and poisons this scorer for good.
        scorer = self.fresh_scorer()
        with self.assertRaises(PodMetricsError):
            scorer.begin_profile(
                "A", profile_sha256=pin("A"), cost_us=1, mode="reuse_only",
                model_calls=dict.fromkeys(pod.CALLS, 0))
        with self.assertRaises(PodMetricsError):
            scorer.finalize()
        for kw in (dict(run_complete=1), dict(run_complete=False),
                   dict(run_mode="compute"), dict(run_mode="inference"),
                   dict(run_model_calls=None), dict(run_model_calls={}),
                   dict(run_model_calls=dict.fromkeys(pod.CALLS, 1))):
            with self.subTest(kw=kw.keys()):
                with self.assertRaises(PodMetricsError):
                    self.fresh_scorer(**kw)
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(control_groups=-1)
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(control_groups=True)
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(profiles={"C": pin("C")})
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(profiles={"A": pin("A"), "C": pin("A")})
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(profiles={"A": pin("A"), "private-profile": pin("p")})
        with self.assertRaises(PodMetricsError):  # unhashable pin value
            self.fresh_scorer(profiles={"A": ["not-a-pin"]})
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(general_vocabulary=VOCAB.replace(b"x,0", b"x,4"))
        rows = rows_for_frames(self.manifest["frames"])
        dup_image = copy.deepcopy(rows)
        dup_image[1]["image_sha256"] = dup_image[0]["image_sha256"]
        dup_image[1]["frame_body"] = dict(dup_image[1]["frame_body"],
                                          image_sha256=dup_image[0]["image_sha256"])
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=dup_image,
                              search_snapshot_sha256=search_pin_for_rows(dup_image))
        bad_dims = copy.deepcopy(rows)
        bad_dims[0]["frame_body"] = dict(bad_dims[0]["frame_body"], width=0)
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=bad_dims,
                              search_snapshot_sha256=search_pin_for_rows(rows))
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=None)
        # Only real CSV bytes are a vocabulary in the production path.
        for vocab in ({"x", "y", "z"}, ["x", "y"]):
            with self.assertRaises(PodMetricsError):
                self.fresh_scorer(general_vocabulary=vocab)
        # Trusted split manifest: real digest correspondence and shape.
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(manifest_sha256=pin("bogus"))
        tampered = self.split_manifest(0)
        tampered["vocabulary_sha256"] = pin("other-vocab")
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(manifest=tampered, manifest_sha256=pod_digest(tampered))
        missing = self.split_manifest(0)
        del missing["closed_snapshot"]
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(manifest=missing, manifest_sha256=pod_digest(missing))
        wrong_schema = self.split_manifest(0)
        wrong_schema["schema_version"] = 2
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(manifest=wrong_schema,
                              manifest_sha256=pod_digest(wrong_schema))
        dup_group = self.split_manifest(0)
        dup_group["groups"] = dup_group["groups"] + [dup_group["groups"][0]]
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(manifest=dup_group, manifest_sha256=pod_digest(dup_group))
        outside = self.split_manifest(0)
        outside["groups"] = outside["groups"][1:]
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(manifest=outside, manifest_sha256=pod_digest(outside))
        with self.assertRaises(PodMetricsError):  # derived closed count is 0 here
            self.fresh_scorer(control_groups=1, manifest=self.split_manifest(0),
                              manifest_sha256=pod_digest(self.split_manifest(0)))

    def test_prediction_and_reference_rejections_hide_content(self):
        keys = list(self.manifest["frames"])
        for tags in ({"secret_character"}, ["secret_character"], ["safe_rating"], ["unknown_tag"], ["a b"], [""]):
            with self.subTest(tags=tags):
                scorer = self.fresh_scorer()
                self.begin_a(scorer)
                with self.assertRaises(PodMetricsError) as failure:
                    scorer.add_frame("A", keys[0],
                                     image_sha256=self.manifest["frames"][keys[0]]["image_sha256"],
                                     general_tags=tags)
                self.assertEqual(str(failure.exception),
                                 "Invalid or incomplete pod metrics projection")
        scorer = self.fresh_scorer()
        self.begin_a(scorer)
        with self.assertRaises(PodMetricsError) as failure:
            scorer.add_frame("A", keys[0],
                             image_sha256=self.manifest["frames"][keys[0]]["image_sha256"],
                             general_tags=["private secret"])
        self.assertNotIn("private", str(failure.exception))
        saved = self.labels[keys[0]]["general"]
        self.labels[keys[0]]["general"] = ["x"]
        try:
            scorer = self.fresh_scorer()
            self.begin_a(scorer)
            with self.assertRaises(PodMetricsError):
                scorer.add_frame("A", keys[0],
                                 image_sha256=self.manifest["frames"][keys[0]]["image_sha256"],
                                 general_tags=["x"])
        finally:
            self.labels[keys[0]]["general"] = saved

    # -- split projection completeness / bijection / size category --

    def test_projection_must_cover_every_search_group_and_frame(self):
        rows = rows_for_frames(self.manifest["frames"])
        # A whole search group present in the manifest but absent from the
        # projection used to slip through `groups <= search_groups`.
        extra = self.split_manifest(0, extra_search=1)
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(manifest=extra, manifest_sha256=pod_digest(extra))
        # A frame dropped inside a still-present group: pin mismatch.
        self.frame(2, ["x"], "x")
        self.manifest["frames"]["private-id-2"]["group"] = "private-group-0"
        rows3 = rows_for_frames(self.manifest["frames"])
        full_pin = search_pin_for_rows(rows3)
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=rows3[:2],
                              search_snapshot_sha256=full_pin)
        with self.assertRaises(PodMetricsError):  # wrong snapshot pin
            self.fresh_scorer(split_frames=rows3, search_snapshot_sha256=pin("bogus"))
        tampered_body = copy.deepcopy(rows3)
        tampered_body[0]["frame_body"] = dict(tampered_body[0]["frame_body"],
                                              id="other-frame")
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=tampered_body,
                              search_snapshot_sha256=full_pin)
        dup_ref = copy.deepcopy(rows3)
        dup_ref[1]["ref"] = dup_ref[0]["ref"]
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=dup_ref, search_snapshot_sha256=full_pin)
        dup_id = copy.deepcopy(rows3)
        dup_id[1]["frame_id"] = dup_id[0]["frame_id"]
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=dup_id, search_snapshot_sha256=full_pin)
        # group_key must be the split group, not the snapshot body's group.
        wrong_group = copy.deepcopy(rows)
        wrong_group[0]["group_key"] = wrong_group[0]["frame_body"]["group"]
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=wrong_group,
                              search_snapshot_sha256=search_pin_for_rows(rows))
        # Permuting group_keys between frames keeps the group set, the
        # manifest pin and the snapshot pin -- only the authoritative
        # assignments pin (from the Manager split) catches it.
        permuted = copy.deepcopy(rows)
        permuted[0]["group_key"], permuted[1]["group_key"] = (
            permuted[1]["group_key"], permuted[0]["group_key"])
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(
                split_frames=permuted,
                search_snapshot_sha256=search_pin_for_rows(rows),
                group_assignments_sha256=assignments_pin_for_rows(rows))
        # pixel_sha256 is mandatory (as _unique_pixels keys on it): no
        # frame_id fallback identity, even with a matching snapshot pin.
        no_pixel = copy.deepcopy(rows)
        del no_pixel[0]["frame_body"]["pixel_sha256"]
        bodies = [copy.deepcopy(r["frame_body"])
                  for r in sorted(no_pixel, key=lambda r: r["frame_id"])]
        pin_no_pixel = snapshot_digest(
            dict(schema_version=1,
                 vocabulary_sha256=sha256(VOCAB).hexdigest(), frames=bodies))
        with self.assertRaises(PodMetricsError):
            self.fresh_scorer(split_frames=no_pixel,
                              search_snapshot_sha256=pin_no_pixel)
        # Closed rows may ride along in a full projection; they never score.
        with_closed = rows_for_frames(self.manifest["frames"] if len(self.manifest["frames"]) == 2
                                      else {k: v for k, v in list(self.manifest["frames"].items())[:2]})
        split1 = self.split_manifest(1)
        closed_row = dict(ref=f"{99:032x}", frame_id="closed-frame",
                          group_key="control-group-0", part="closed",
                          image_sha256=pin("closed-image"),
                          label_sha256=pin("x"),
                          frame_body=body_for("closed-frame", pin("closed-image"),
                                              pin("x"), "orig-control", "small"))
        scorer = self.fresh_scorer(
            manifest=split1, manifest_sha256=pod_digest(split1), control_groups=1,
            split_frames=with_closed + [closed_row],
            search_snapshot_sha256=search_pin_for_rows(with_closed))
        self.assertEqual([f.key for f in scorer.expected_frames()],
                         sorted(k for k in self.manifest["frames"] if k != "private-id-2")
                         if len(self.manifest["frames"]) > 2 else
                         ["private-id-0", "private-id-1"])
        self.assertEqual(scorer.frame_id_for_ref(with_closed[0]["ref"]),
                         with_closed[0]["frame_id"])
        with self.assertRaises(PodMetricsError):
            scorer.frame_id_for_ref(closed_row["ref"])

    def test_projection_size_category_and_pixel_dedup(self):
        frames = {
            "s0": dict(image_sha256=pin("s0"), label_sha256=pin("x"), group="g0", size="small"),
            "s1": dict(image_sha256=pin("s1"), label_sha256=pin("x"), group="g0", size="medium"),
            "s2": dict(image_sha256=pin("s2"), label_sha256=pin("x"), group="g1", size="large"),
        }
        split = dict(schema_version=1, source_digest=pin("source"),
                     vocabulary_sha256=sha256(VOCAB).hexdigest(),
                     closed_snapshot=pin("closed"),
                     groups=[["g0", "search"], ["g1", "search"]])
        rows = rows_for_frames(frames)
        projected = pod.project_split_frames(
            rows, manifest=split, manifest_sha256=pod_digest(split),
            vocabulary_sha256=sha256(VOCAB).hexdigest(),
            search_snapshot_sha256=search_pin_for_rows(rows),
            group_assignments_sha256=assignments_pin_for_rows(rows))
        self.assertEqual([(f.key, f.group, f.size) for f in projected],
                         [("s0", "g0", "small"), ("s1", "g0", "medium"),
                          ("s2", "g1", "large")])
        # A second search row with the same pixels+label is an alias: only
        # the smallest frame_id representative enters the cohort/snapshot.
        alias = copy.deepcopy(rows[0])
        alias.update(ref=f"{77:032x}", frame_id="s0-alias",
                     image_sha256=pin("s0-alias"))
        alias["frame_body"] = dict(alias["frame_body"],
                                   id="s0-alias", image_sha256=pin("s0-alias"))
        projected = pod.project_split_frames(
            [alias] + rows, manifest=split, manifest_sha256=pod_digest(split),
            vocabulary_sha256=sha256(VOCAB).hexdigest(),
            search_snapshot_sha256=search_pin_for_rows(rows),
            group_assignments_sha256=assignments_pin_for_rows([alias] + rows))
        self.assertEqual([f.key for f in projected], ["s0", "s1", "s2"])

    def test_expectations_frozen_against_caller_mutation(self):
        self.set_profile("C", [["x", "y"], ["y"]], cost=150)
        baseline = self.streaming_calculate()
        rows = copy.deepcopy(rows_for_frames(self.manifest["frames"]))
        pin_rows = search_pin_for_rows(rows)
        profiles = dict(self.manifest["profiles"])
        split = self.split_manifest(0)
        scorer = StreamingScorer(
            manifest=split, manifest_sha256=pod_digest(split),
            vocabulary_sha256=sha256(VOCAB).hexdigest(), profiles=profiles,
            split_frames=rows, search_snapshot_sha256=pin_rows,
            group_assignments_sha256=assignments_pin_for_rows(rows),
            references=self.labels, general_vocabulary=VOCAB,
            run_complete=True, run_mode="reuse_only",
            run_model_calls=dict.fromkeys(pod.CALLS, 0))
        keys = list(self.manifest["frames"])
        images = {k: self.manifest["frames"][k]["image_sha256"] for k in keys}
        # Mutate every caller-owned structure between construction and C.
        profiles.clear()
        rows[0]["image_sha256"] = pin("evil")
        rows[0]["group_key"] = "evil-group"
        rows[0]["frame_body"]["width"] = 99999
        rows[0]["frame_body"]["label_sha256"] = pin("evil")
        del rows[1]
        self.manifest["frames"][keys[0]]["image_sha256"] = pin("evil")
        scorer.begin_profile("A", profile_sha256=pin("A"), cost_us=100, complete=True,
                             mode="reuse_only", model_calls=dict.fromkeys(pod.CALLS, 0))
        scorer.add_frame("A", keys[0], image_sha256=images[keys[0]], general_tags=["x", "z"])
        scorer.add_frame("A", keys[1], image_sha256=images[keys[1]], general_tags=["y"])
        scorer.end_profile("A")
        scorer.begin_profile("C", profile_sha256=pin("C"), cost_us=150, complete=True,
                             mode="reuse_only", model_calls=dict.fromkeys(pod.CALLS, 0))
        scorer.add_frame("C", keys[0], image_sha256=images[keys[0]], general_tags=["x", "y"])
        scorer.add_frame("C", keys[1], image_sha256=images[keys[1]], general_tags=["y"])
        scorer.end_profile("C")
        self.assertEqual(scorer.finalize(), baseline)

    def test_typeerror_and_other_public_errors_poison_finalize(self):
        keys = list(self.manifest["frames"])
        images = {k: self.manifest["frames"][k]["image_sha256"] for k in keys}

        def exploding_tags():
            yield "x"
            raise TypeError("private-boom")

        def trigger(case, scorer):
            if case == "missing_arg":
                scorer.begin_profile("A", profile_sha256=pin("A"), cost_us=1)
            elif case == "exploding_generator":
                self.begin_a(scorer)
                scorer.add_frame("A", keys[0], image_sha256=images[keys[0]],
                                 general_tags=exploding_tags())
            elif case == "unhashable_profile":
                self.begin_a(scorer)
                scorer.add_frame([], keys[0], image_sha256=images[keys[0]],
                                 general_tags=["x"])
            elif case == "unhashable_key":
                self.begin_a(scorer)
                scorer.add_frame("A", {}, image_sha256=images[keys[0]],
                                 general_tags=["x"])
            elif case == "bad_types":
                self.begin_a(scorer)
                scorer.add_frame("A", keys[0], image_sha256=None, general_tags=None)
            elif case == "bad_model_calls":
                scorer.begin_profile("A", profile_sha256=pin("A"), cost_us=1,
                                     complete=True, mode="reuse_only",
                                     model_calls={"wd_load": []})
            elif case == "bad_query":
                scorer.frame_id_for_ref("f" * 32)

        for case in ("missing_arg", "exploding_generator", "unhashable_profile",
                     "unhashable_key", "bad_types", "bad_model_calls", "bad_query"):
            with self.subTest(case=case):
                scorer = self.fresh_scorer()
                with self.assertRaises(PodMetricsError) as failure:
                    trigger(case, scorer)
                self.assertNotIn("private-boom", str(failure.exception))
                # Even a now-correct continuation cannot rehabilitate it.
                with self.assertRaises(PodMetricsError):
                    self.begin_a(scorer)
                with self.assertRaises(PodMetricsError):
                    scorer.finalize()

    # -- commitments bound to frame identity, profile and pin --

    def test_commitments_bind_frame_and_profile_not_just_sets(self):
        # Same reference on both frames: swapping predictions leaves every
        # aggregate unchanged, but commitments must change (permutation).
        self.frame(0, ["x", "y"], "x y")
        self.frame(1, ["x", "y"], "x y")
        p1, p2 = [["x"], ["y"]], [["y"], ["x"]]
        one = self.streaming_calculate(predictions={"A": p1})["profiles"]["A"]
        two = self.streaming_calculate(predictions={"A": p2})["profiles"]["A"]
        self.assertEqual(one["all"], two["all"])
        self.assertEqual(one["reachable"], two["reachable"])
        self.assertEqual(one["coverage"], two["coverage"])
        self.assertNotEqual(one["output_commitment"], two["output_commitment"])
        self.assertNotEqual(one["tag_delta_commitment"], two["tag_delta_commitment"])
        # The same stream under a different profile code/pin binds differently.
        self.set_profile("A", p1, cost=100)
        self.set_profile("C", p2, cost=100)
        both = self.streaming_calculate()["profiles"]
        self.assertEqual(both["A"]["output_commitment"], one["output_commitment"])
        self.assertNotEqual(both["C"]["output_commitment"], two["output_commitment"])
        self.assertEqual(both["A"]["tag_delta_commitment"], one["tag_delta_commitment"])
        self.assertNotEqual(both["C"]["tag_delta_commitment"], two["tag_delta_commitment"])

    def test_commitments_canonical_order_and_pin_binding(self):
        forward = self.streaming_calculate()
        reversed_feed = self.streaming_calculate(reverse_feed=True)
        self.assertEqual(forward, reversed_feed)  # arrival order cannot matter
        # Same code and stream, different profile pin: commitment changes.
        other = self.fresh_scorer(profiles={"A": pin("other-profile")})
        self.begin_a(other, profile_sha256=pin("other-profile"))
        for key, tags in zip(self.manifest["frames"], [["x", "z"], ["y"]]):
            other.add_frame("A", key, image_sha256=pin(key), general_tags=tags)
        other.end_profile("A")
        other_a = other.finalize()["profiles"]["A"]
        self.assertEqual(other_a["all"], forward["profiles"]["A"]["all"])
        self.assertNotEqual(other_a["output_commitment"],
                            forward["profiles"]["A"]["output_commitment"])
        self.assertNotEqual(other_a["tag_delta_commitment"],
                            forward["profiles"]["A"]["tag_delta_commitment"])

    def test_reference_provider_change_between_profiles(self):
        self.set_profile("C", [["x", "y"], ["y"]], cost=150)
        keys = list(self.manifest["frames"])
        state = {"mode": "normal", "calls": 0}

        def provider(key):
            state["calls"] += 1
            tags = list(self.labels[key]["general"])
            if state["mode"] == "dup":  # same set, different representation
                return list(reversed(tags)) + tags[:1]
            if state["mode"] == "bad" and key == keys[0]:
                return ["x"]
            return tags

        def begin(scorer, name, cost):
            scorer.begin_profile(name, profile_sha256=pin(name), cost_us=cost,
                                 complete=True, mode="reuse_only",
                                 model_calls=dict.fromkeys(pod.CALLS, 0))

        scorer = self.fresh_scorer(references=provider)
        begin(scorer, "A", 100)
        begin(scorer, "C", 150)
        scorer.add_frame("A", keys[0], image_sha256=pin(keys[0]), general_tags=["x", "z"])
        state["mode"] = "dup"  # provider changes representation between profiles
        scorer.add_frame("C", keys[0], image_sha256=pin(keys[0]), general_tags=["x", "y"])
        scorer.add_frame("A", keys[1], image_sha256=pin(keys[1]), general_tags=["y"])
        scorer.add_frame("C", keys[1], image_sha256=pin(keys[1]), general_tags=["y"])
        scorer.end_profile("A")
        scorer.end_profile("C")
        self.assert_parity(scorer.finalize(), self.old_calculate())
        self.assertEqual(state["calls"], 4)  # consulted per profile-frame, no cache

        state.update(mode="normal", calls=0)
        scorer = self.fresh_scorer(references=provider)
        begin(scorer, "A", 100)
        begin(scorer, "C", 150)
        scorer.add_frame("A", keys[0], image_sha256=pin(keys[0]), general_tags=["x", "z"])
        state["mode"] = "bad"  # now the same frame's answer no longer fits its pin
        with self.assertRaises(PodMetricsError):
            scorer.add_frame("C", keys[0], image_sha256=pin(keys[0]),
                             general_tags=["x", "y"])
        with self.assertRaises(PodMetricsError):
            scorer.finalize()

    def test_stream_error_irreversibly_poisons_finalize(self):
        keys = list(self.manifest["frames"])
        images = {k: self.manifest["frames"][k]["image_sha256"] for k in keys}
        for case in ("unknown", "wrong_image", "bad_prediction", "duplicate", "bad_begin"):
            with self.subTest(case=case):
                scorer = self.fresh_scorer()
                if case == "bad_begin":
                    with self.assertRaises(PodMetricsError):
                        scorer.begin_profile("A", profile_sha256=pin("other"), cost_us=1,
                                             complete=True, mode="reuse_only",
                                             model_calls=dict.fromkeys(pod.CALLS, 0))
                else:
                    self.begin_a(scorer)
                    if case == "unknown":
                        trigger = lambda: scorer.add_frame(  # noqa: E731
                            "A", "no-such-frame", image_sha256=pin("n"), general_tags=[])
                    elif case == "wrong_image":
                        trigger = lambda: scorer.add_frame(  # noqa: E731
                            "A", keys[0], image_sha256=pin("other"), general_tags=["x"])
                    elif case == "bad_prediction":
                        trigger = lambda: scorer.add_frame(  # noqa: E731
                            "A", keys[0], image_sha256=images[keys[0]],
                             general_tags=["unknown_tag"])
                    else:
                        scorer.add_frame("A", keys[0], image_sha256=images[keys[0]],
                                         general_tags=["x"])
                        trigger = lambda: scorer.add_frame(  # noqa: E731
                            "A", keys[0], image_sha256=images[keys[0]], general_tags=["x"])
                    with self.assertRaises(PodMetricsError):
                        trigger()
                # Even a now-correct continuation cannot rehabilitate the scorer.
                with self.assertRaises(PodMetricsError):
                    self.begin_a(scorer) if case == "bad_begin" else scorer.add_frame(
                        "A", keys[1], image_sha256=images[keys[1]], general_tags=["y"])
                with self.assertRaises(PodMetricsError):
                    scorer.finalize()

    # -- measurements, deltas, digest binding --

    def test_measurements_deltas_and_result_digest(self):
        self.set_profile("C", [["x", "y"], ["y"]], cost=150)
        measurements = {"A": dict(duration_us=10, traffic_bytes=1000),
                        "C": dict(duration_us=25, traffic_bytes=900, peak_memory_bytes=123)}
        result = self.streaming_calculate(measurements=measurements)
        self.assert_parity(result, self.old_calculate())
        c = result["profiles"]["C"]
        self.assertEqual(c["measurements"], measurements["C"])
        self.assertEqual(c["delta_vs_a"]["cost_us"], 50)
        self.assertEqual(c["delta_vs_a"]["measurements"],
                         {"duration_us": 15, "traffic_bytes": -100})
        delta = c["delta_vs_a"]["all"]
        self.assertEqual((delta["matches"], delta["emitted"], delta["reference"],
                          delta["missing"], delta["unconfirmed"]), (1, 0, 0, -1, -1))
        self.assertAlmostEqual(delta["micro"]["f1"], 2/7)
        self.assertAlmostEqual(delta["macro"]["recall"], 1/6)
        other = self.streaming_calculate(
            measurements={"A": dict(duration_us=11, traffic_bytes=1000),
                          "C": measurements["C"]})
        self.assertEqual(other["profiles"]["C"]["all"], c["all"])
        self.assertNotEqual(other["result_sha256"], result["result_sha256"])
        self.assertEqual(result["bindings"]["profiles"], {"A": pin("A"), "C": pin("C")})


if __name__ == "__main__":
    unittest.main()
