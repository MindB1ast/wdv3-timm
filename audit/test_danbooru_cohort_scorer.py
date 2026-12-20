"""Invented names, IDs, timings and dictionary only."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from .danbooru_cohort_scorer import CALLS, digest, score, population, initial_history, project


def pin(text):
    return sha256(text.encode()).hexdigest()


VOCAB = b"name,category\nx,0\ny,0\nz,0\nsecret_character,4\nsafe_rating,9\n"


class Scoring(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(schema="cohort-score-v1", part="search", frames={}, profiles={},
                             vocabulary_sha256=sha256(VOCAB).hexdigest())
        self.labels = {}
        self.run = dict(part="search", complete=True, mode="reuse_only", model_calls=dict.fromkeys(CALLS, 0),
                        results={})
        self.frame(0, ["y", "x", "private_oov", "y"], "private_oov x y")
        self.frame(1, ["y"], "y")
        self.profile("A", [["x", "z"], ["y"]])

    def frame(self, i, tags, canonical):
        key = f"private-id-{i}"
        self.manifest["frames"][key] = dict(image_sha256=pin(key), label_sha256=pin(canonical),
                                              group=f"private-group-{i}", size="small" if i < 5 else "large")
        self.labels[key] = dict(general=tags, character=["secret_character"])

    def profile(self, name, predictions, cost=100):
        self.manifest["profiles"][name] = pin(name)
        frames = {key: dict(complete=True, image_sha256=row["image_sha256"],
                            merged_tags=dict(general=tags, character=["secret_character"], ratings=["safe_rating"]))
                  for (key, row), tags in zip(self.manifest["frames"].items(), predictions, strict=True)}
        self.run["results"][name] = dict(complete=True, mode="reuse_only", model_calls=dict.fromkeys(CALLS, 0),
                                         cost_us=cost, profile_sha256=pin(name), frames=frames)

    def calculate(self):
        self.run["manifest_sha256"] = digest(self.manifest)
        return score(self.manifest, self.labels, VOCAB, self.run,
                     manifest_sha256=digest(self.manifest), run_sha256=digest(self.run))

    def test_hand_oracle(self):
        result = self.calculate()
        a = result["profiles"]["A"]
        full = a["all"]
        self.assertEqual((full["matches"],full["emitted"],full["reference"],full["missing"],
                          full["unconfirmed"],a["oov"]), (2,3,4,2,1,1))
        self.assertEqual(full["micro"], dict(match_share=2/3, recall=1/2, f1=4/7))
        self.assertEqual(full["macro"], dict(match_share=3/4, recall=2/3, f1=12/17))
        self.assertEqual(a["reachable"]["micro"], dict.fromkeys(("match_share","recall","f1"), 2/3))
        self.assertEqual(a["reachable"]["macro"], dict.fromkeys(("match_share","recall","f1"), 3/4))
        self.assertEqual(a["reachable"]["missing"], 1)
        self.assertNotIn("agent", result)
        self.assertEqual(result["status"], "research_only")
        self.assertFalse(result["eligible"])
        self.assertTrue(result["preliminary"])
        self.assertEqual(result["selected"], "A")

    def test_empty_and_oov_denominators(self):
        self.frame(0, [], "")
        self.frame(1, ["unknown"], "unknown")
        self.profile("A", [[], []])
        a = self.calculate()["profiles"]["A"]
        for scope in ("all", "reachable"):
            for mode in ("micro", "macro"):
                self.assertEqual(a[scope][mode], dict.fromkeys(("match_share","recall","f1"),0))
        self.assertEqual(a["oov"], 1)
        self.profile("A", [["x"], []])
        self.assertEqual(self.calculate()["profiles"]["A"]["all"]["unconfirmed"], 1)

    def test_recall_constraint_cost_and_ties(self):
        self.frame(0, ["x","y"], "x y")
        self.profile("A", [["x","y","z"],["x","y","z"]])
        self.profile("C", [["x"],["y"]], cost=1)
        result = self.calculate()
        self.assertGreater(result["profiles"]["C"]["all"]["macro"]["f1"],
                           result["profiles"]["A"]["all"]["macro"]["f1"])
        self.assertEqual(result["selected"], "A")
        self.profile("E", [["x","y","z"],["x","y","z"]])
        self.assertEqual(self.calculate()["selected"], "A")
        self.run["results"]["E"]["cost_us"] = 99
        self.assertEqual(self.calculate()["selected"], "E")
        self.profile("G-fast", [["x","y"],["y"]], cost=200)
        self.assertEqual(self.calculate()["selected"], "G-fast")

    def test_selection_uses_all_not_reachable_or_micro(self):
        # Swapping the one correct prediction leaves micro and reachable tied,
        # but matching the second frame gives strictly higher all-general recall.
        self.frame(0, ["x", "private_oov"], "private_oov x")
        self.profile("A", [["x"], []], cost=1)
        self.profile("C", [[], ["y"]], cost=100)
        result = self.calculate()
        a, c = (result["profiles"][code] for code in ("A", "C"))
        self.assertEqual(a["reachable"], c["reachable"])
        self.assertEqual(a["all"]["micro"], c["all"]["micro"])
        self.assertEqual(result["selected"], "C")

    def test_pins_and_substitutions(self):
        self.calculate()
        pins = dict(manifest_sha256=digest(self.manifest), run_sha256=digest(self.run))
        for i in range(4):
            args = deepcopy([self.manifest,self.labels,VOCAB,self.run])
            if i == 0:
                args[0]["frames"]["private-id-0"]["group"] = "changed"
            if i == 1:
                args[1]["private-id-0"]["general"] = ["x","y"]
            if i == 2:
                args[2] = VOCAB.replace(b"x,0", b"x,4")
            if i == 3:
                args[3]["results"]["A"]["cost_us"] += 1
            with self.subTest(field=i), self.assertRaises(ValueError) as failure:
                score(*args, **pins)
            self.assertNotIn("private", str(failure.exception))

    def test_semantic_failures_even_with_current_pins(self):
        for path, value in [
            (("part",), "closed"), (("complete",), 1), (("mode",),"reuse"),
            (("model_calls","wd_load"),1), (("model_calls","wd_load"),False),
            (("results","A","model_calls"),{}), (("results","A","model_calls","extra"),1),
            (("results","A","profile_sha256"),pin("other")), (("results","A","cost_us"),-1),
            (("results","A","frames"),{}), (("results","A","frames","private-id-1","complete"),False),
            (("results","A","frames","private-id-1","image_sha256"),pin("other")),
            (("results","A","frames","private-id-1","merged_tags","general"),["secret_character"]),
            (("results","A","frames","private-id-1","merged_tags","general"),["safe_rating"]),
        ]:
            original = deepcopy(self.run)
            row = self.run
            for field in path[:-1]:
                row = row[field]
            row[path[-1]] = value
            with self.subTest(field=path), self.assertRaises(ValueError):
                self.calculate()
            self.run = original
        self.labels.pop("private-id-1")
        with self.assertRaises(ValueError):
            self.calculate()

    def release(self, history=None, pin=None):
        self.run["manifest_sha256"] = digest(self.manifest)
        return project(self.manifest, self.labels, VOCAB, self.run,
                       manifest_sha256=digest(self.manifest), run_sha256=digest(self.run),
                       history=history, history_sha256=pin or digest(history))

    def test_no_single_change_even_through_intermediate_round(self):
        for i in range(2, 5):
            self.frame(i, ["x"], "x")
        self.profile("A", [[]]*5)
        self.profile("C", [["x"]] + [[]]*4)
        self.assertEqual(self.release(), ({"suppressed": True}, None))
        genesis = initial_history(population(self.manifest))
        agent, first = self.release(genesis)
        self.assertEqual(set(agent["profiles"]), {"A"})
        self.profile("E", [["y"]]*5)
        agent, second = self.release(first)
        self.assertEqual(set(agent["profiles"]), {"E"})
        self.profile("H", [["z"]] + [[]]*4)
        self.assertEqual(self.release(second), ({"suppressed": True}, None))
        self.assertEqual(self.release(first, digest(second)), ({"suppressed": True}, None))
        self.profile("H", [["x"]] + [["y"]]*4)
        self.assertEqual(self.release(second), ({"suppressed": True}, None))
        self.manifest["frames"]["private-id-0"]["group"] = "other"
        self.assertEqual(self.release(second), ({"suppressed": True}, None))

    def test_current_general_beats_old_dictionary_category(self):
        self.frame(1, ["secret_character"], "secret_character")
        result = self.calculate()["profiles"]["A"]
        self.assertEqual(result["oov"], 2)
        self.assertEqual(result["all"]["reference"], 4)

    def test_many_changed_frames_from_one_group_still_suppressed(self):
        for i in range(2, 9):
            self.frame(i, ["x"], "x")
        for i in range(5):
            self.manifest["frames"][f"private-id-{i}"]["group"] = "one-family"
        self.profile("A", [[]]*9)
        self.profile("C", [["x"]]*5 + [[]]*4)
        agent, _ = self.release(initial_history(population(self.manifest)))
        self.assertEqual(set(agent["profiles"]), {"A"})
        self.assertNotIn("selected", agent)

    def test_three_way_difference_even_across_rounds(self):
        # A covers 11, C covers the first 6, E the last 6. Distances 5, 5, 10.
        # With one label per frame, recall(C)+recall(E)-recall(A) isolates frame 6.
        for i in range(11):
            self.frame(i, ["x"] if i != 5 else ["y"], "x" if i != 5 else "y")
        self.profile("A", [["x"]]*11)
        self.profile("C", [["x"]]*6 + [[]]*5)
        genesis = initial_history(population(self.manifest))
        first, ledger = self.release(genesis)
        self.assertEqual(set(first["profiles"]), {"A", "C"})
        self.profile("E", [[]]*5 + [["x"]]*6)
        self.assertEqual(self.release(ledger), ({"suppressed": True}, None))
        together, _ = self.release(genesis)
        self.assertEqual(together, first)
        # Even a correctly hashed old ledger with an unsafe third release is refused.
        ledger["rounds"].append(dict(index=1, released={"E": dict(
            profile=pin("E"), values=[digest(self.run["results"]["E"]["frames"][k]
                                              ["merged_tags"]["general"]) for k in sorted(self.labels)])}))
        self.profile("H", [["z"]]*11)
        self.assertEqual(self.release(ledger), ({"suppressed": True}, None))

    def test_agent_has_no_text_or_identifiers_and_no_small_residuals(self):
        for i in range(2, 9):
            self.frame(i, ["x"], "x")
        self.profile("A", [["x"]]*9)
        agent, _ = self.release(initial_history(population(self.manifest)))
        self.assertFalse(agent["suppressed"])
        self.assertNotIn("sizes", agent)
        self.frame(9, ["x"], "x")
        self.profile("A", [["x"]]*10)
        agent, _ = self.release(initial_history(population(self.manifest)))
        self.assertEqual(set(agent), {"suppressed", "profiles"})
        text = json.dumps(agent)
        for secret in ("private", "secret_character", "safe_rating", '"x"', "cost_us", pin("A"),
                       "selected", "rank", "missing", "matches", "frames"):
            self.assertNotIn(secret, text)
        for frame in self.manifest["frames"].values():
            frame["group"] = "same"
        self.assertEqual(self.release(initial_history(population(self.manifest)))[0], {"suppressed":True})
        self.profile("private-profile", [["x"]]*10)
        with self.assertRaises(ValueError):
            self.calculate()
