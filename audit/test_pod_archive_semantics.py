"""Parity tests for wdv3_server.archive_semantics (clean shared rules).

The shared caption/weights rules must match manager.pod_archive_check
exactly (which delegates to them), invalid weights must refuse with
ValueError in the shared module and Denied in the Manager delegate, and
the shared module must import without any Manager control stack.
Synthetic values only -- no models, network or real secrets.
"""
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from manager import pod_archive_check as pac
from manager.pod_client import Denied
from wdv3_server import archive_semantics as shared

REPO = Path(__file__).resolve().parents[1]
W1, W2, OTHER = "a" * 64, "c" * 64, "b" * 64


def _hash(weights):
    # Independent pin of the producer formula: sha256 of canonical JSON
    # (sort_keys, compact separators, ensure_ascii=False, no NaN).
    return hashlib.sha256(json.dumps(
        weights, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _identity(files):
    weights = {k: v for k, v in files.items() if "weight" in k}
    return {"files": files, "weights_sha256": _hash(weights)}


class ArchiveSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve, once
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None

    def test_caption_parity_and_escaping(self):
        cases = [
            ({"general": {"bow", "ribbon"}, "character": {"hero"},
              "caption": "hero, bow"}, "hero, bow, ribbon"),
            ({"general": {"pon_de_ring_(s)", "a_b"}, "character": set(),
              "caption": "pon de ring (s), a b"}, r"pon de ring \(s\), a b"),
            ({"general": {"bow"}, "character": {"hero"}, "caption": None},
             "bow, hero"),
            ({"general": {"bow"}, "character": set(), "caption": "bow, not_a_tag"},
             "bow"),
            ({"general": {"bow", "hero"}, "character": set(),
              "caption": "bow, bow, hero"}, "bow, hero"),
        ]
        for merged, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(shared.caption(merged), expected)
                self.assertEqual(pac._caption(merged), expected)

    def test_weights_identity_valid_and_hash(self):
        valid = [
            _identity({"weights": W1, "selected_tags.csv": OTHER}),
            _identity({"weights": W1, "weights.backup": W2,
                       "preprocess": OTHER}),
            # Insertion order must not matter (canonical hash).
            _identity({"selected_tags.csv": OTHER, "weights": W1}),
        ]
        for identity in valid:
            with self.subTest(identity=identity["files"]):
                shared.weights_identity(identity)
                pac.weights_identity(identity)  # delegate accepts too

    def test_weights_identity_invalid_types(self):
        bad = [
            None,
            ["not", "a", "dict"],
            "identity",
            {},                                            # no files
            {"files": {}},                                 # empty map
            {"files": [("weights", W1)]},                 # not a dict
            {"files": {1: W1, "weights": W1}},            # non-str name
            {"files": {"": W1, "weights": W1}},           # empty name
            {"files": {"weights": "zz"}},                 # non-hex value
            {"files": {"weights": "A" * 64}},             # uppercase hex
            {"files": {"selected_tags.csv": OTHER},
             "weights_sha256": _hash({"selected_tags.csv": OTHER})},  # no weights entry
            {"files": {"weights": W1},
             "weights_sha256": "0" * 64},                 # hash mismatch
            {"files": {"weights": W1}},                   # missing hash
        ]
        for identity in bad:
            with self.subTest(identity=repr(identity)[:60]):
                with self.assertRaises(ValueError):
                    shared.weights_identity(identity)
                with self.assertRaises(Denied):
                    pac.weights_identity(identity)

    def test_no_control_imports_in_fresh_process(self):
        clean = _identity({"weights": W1})
        code = (
            "import sys\n"
            "from wdv3_server.archive_semantics import caption, weights_identity\n"
            f"assert caption({{'general': {{'bow'}}, 'character': set(), "
            f"'caption': 'bow'}}) == 'bow'\n"
            f"weights_identity({clean!r})\n"
            "forbidden = {'manager.pod_client', 'manager.pod_transport', "
            "'manager.pod_archive_check', 'manager.pod_archive_parity', "
            "'torch', 'PIL', 'fastapi'}\n"
            "assert not (forbidden & set(sys.modules)), "
            "sorted(forbidden & set(sys.modules))\n"
            "print('ok')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=str(REPO),
            capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
