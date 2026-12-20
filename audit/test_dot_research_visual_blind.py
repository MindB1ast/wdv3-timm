import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manager.dot_research_sender import DotResearchSender
from manager.dot_research_visual import VisualBuffer, VisualError
from manager.dot_research_visual_broker import VisualBroker
from manager.dot_research_visual_gate import (
    analyze_form,
    generate_blind_key,
    run_blind_gate,
    score_answers,
    verify_gate_record,
)

SUBJECT = "auth0|blind-subject-0001"
GATE_CYCLE = "gate-cycle-1"
REPO = Path(__file__).resolve().parents[1]


class ReserveBindTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.buffer = VisualBuffer(Path(self.tmp.name) / "buf")

    def test_reserve_bind_ttl_from_bind(self):
        from manager.dot_research_visual import prepare_control_form

        entry = prepare_control_form(
            self.buffer, cycle_ref=GATE_CYCLE, task_id="", claim_no=1, subject=SUBJECT,
            shape="circle", color="red", position="top-left", ttl_s=60,
        )
        self.assertEqual(entry.task_id, "")
        # Unbound entry cannot be verified for any task.
        with self.assertRaises(VisualError):
            self.buffer.verify_and_load(
                entry.handle, subject=SUBJECT, cycle_ref=GATE_CYCLE, task_id="task-x",
                claim_no=1, permission_check=lambda e: True, now=1000.0,
            )
        with self.assertRaises(VisualError):
            self.buffer.bind(entry.handle, task_id="task-x", claim_no=2, now=1000.0)
        bound = self.buffer.bind(entry.handle, task_id="task-x", claim_no=1, now=1050.0)
        self.assertEqual(bound.expires_at, 1110.0)  # TTL from bind, not reserve
        self.buffer.confirm(entry.handle, entry.sha256, now=1060.0)
        raw, _e = self.buffer.verify_and_load(
            entry.handle, subject=SUBJECT, cycle_ref=GATE_CYCLE, task_id="task-x",
            claim_no=1, permission_check=lambda e: True, now=1100.0,
        )
        self.assertTrue(raw)
        with self.assertRaises(VisualError):
            self.buffer.bind(entry.handle, task_id="task-y", now=1060.0)  # already bound


class BlindKeyTest(unittest.TestCase):
    def test_two_scenes_each_framed_and_cropped(self):
        key = generate_blind_key()
        kinds = [i["kind"] for i in key["items"]]
        self.assertEqual(kinds, ["frame", "frame", "crop", "crop"])
        scenes = {(i["shape"], i["color"], i["position"]) for i in key["items"][:2]}
        self.assertEqual(len(scenes), 2)
        for crop_item in key["items"][2:]:
            self.assertEqual(crop_item["position"], "center")
            self.assertEqual((crop_item["shape"], crop_item["color"]),
                             (key["items"][crop_item["scene"]]["shape"], key["items"][crop_item["scene"]]["color"]))

    def test_analyze_form_reads_generated_shapes(self):
        from manager.dot_research_visual import prepare_control_form

        with tempfile.TemporaryDirectory() as tmp:
            buffer = VisualBuffer(Path(tmp) / "buf")
            for shape, color, pos in (("circle", "red", "top-left"), ("square", "blue", "bottom-right"), ("triangle", "green", "center")):
                entry = prepare_control_form(
                    buffer, cycle_ref=GATE_CYCLE, task_id="", claim_no=1, subject=SUBJECT,
                    shape=shape, color=color, position=pos,
                )
                raw, _e = buffer.load(entry.handle)
                got = analyze_form(raw)
                self.assertEqual((got["shape"], got["color"], got["position"]), (shape, color, pos))


class BlindGateOfflineTest(unittest.TestCase):
    """Full offline path: real stdio sender + real control store + real
    broker. No FakeStore, no fake sender_status. Simulated Dot acts only
    through broker.issue + a bridge report on the isolated temp DB."""

    def test_full_run_and_guessing_refusal(self):
        import os
        import time as _time

        try:
            import mcp  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("combined mcp+PIL venv required for the full offline driver proof")

        sender_python = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "DotBridge" / "venv-http" / "Scripts" / "python.exe"
        if not sender_python.is_file():
            sender_python = Path(sys.executable)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            buffer = VisualBuffer(root / "buf")
            db_path = root / "bridge.sqlite3"
            from dot_bridge.config import BridgeConfig
            from dot_bridge.store import BridgeStore

            store = BridgeStore(BridgeConfig(db_path=str(db_path), allow_project_materials=True))
            from manager.dot_research_visual_control_store import VisualControlStore
            from manager.dot_research_visual_broker import VisualBroker, make_real_sender_status
            from manager.dot_research_visual_gate import analyze_form

            control_store = VisualControlStore(root / "control.sqlite3")
            control_store.create_cycle(
                GATE_CYCLE, SUBJECT, "1", deadline_at=_time.time() + 3600
            )
            sender = DotResearchSender(
                db_path=db_path, target_subject=SUBJECT, sender_python=sender_python,
                repo_root=REPO, allow_project_materials=True,
            )
            broker = VisualBroker(
                buffer=buffer, store=control_store,
                sender_status=make_real_sender_status(
                    db_path=db_path, sender_python=sender_python, repo_root=REPO
                ),
                gate_loader=lambda: None, gate_key=b"test-gate-key", integration_version="1",
            )

            async def simulated_dot(refs, task_id):
                claimed = await asyncio.to_thread(store.claim, SUBJECT, task_id=task_id)
                answers = {}
                for item_id, handle in sorted(refs.items()):
                    raw, _e = await asyncio.to_thread(broker.issue, handle, SUBJECT)
                    answers[item_id] = analyze_form(raw)
                await asyncio.to_thread(
                    store.report, SUBJECT, task_id, claimed["lease_token"], json.dumps(answers)
                )

            gate_path = root / "gate.json"
            journal_path = root / "key-journal.json"
            report = asyncio.run(
                run_blind_gate(
                    buffer=buffer, sender=sender, broker=broker, subject=SUBJECT,
                    gate_cycle_ref=GATE_CYCLE, signing_key=b"test-gate-key",
                    gate_path=gate_path, key_journal_path=journal_path,
                    intent_store=control_store,
                    timeout_s=30, poll_s=0.2, dot_actor=simulated_dot,
                )
            )
            self.assertTrue(report.passed, report)
            self.assertEqual(report.correct_count, 4)
            self.assertTrue(report.journal_complete)
            self.assertEqual(len(set(report.journal_refs)), 4)
            self.assertIsNotNone(report.gate_record)
            self.assertTrue(
                verify_gate_record(report.gate_record, b"test-gate-key", subject=SUBJECT, integration_version="1")
            )
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            self.assertEqual(journal["key_digest"], report.gate_record["key_digest"])
            self.assertTrue(journal["idempotency_key"].startswith("visual-gate-"))
            self.assertNotIn(journal["key_digest"][:16], journal["idempotency_key"])

            # Previous (settled) task can no longer issue, even with a fresh
            # bound+confirmed entry for it.
            from manager.dot_research_visual import prepare_control_form

            late = prepare_control_form(
                buffer, cycle_ref=GATE_CYCLE, task_id="", claim_no=1, subject=SUBJECT,
                shape="circle", color="red", position="center",
            )
            buffer.bind(late.handle, task_id=report.task_id, claim_no=1)
            buffer.confirm(late.handle, late.sha256)
            with self.assertRaises(Exception):
                broker.issue(late.handle, SUBJECT)

            # Journal/store unavailable -> fail closed.
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(control_store.db_path) + suffix)
                if p.exists():
                    p.unlink()
            with self.assertRaises(Exception):
                broker.issue(late.handle, SUBJECT)

            # Guessing without receiving images: journal incomplete -> fail.
            async def guessing_dot(refs, task_id):
                claimed = await asyncio.to_thread(store.claim, SUBJECT, task_id=task_id)
                answers = {
                    item: {"shape": "circle", "color": "red", "position": "center"}
                    for item in refs
                }
                await asyncio.to_thread(
                    store.report, SUBJECT, task_id, claimed["lease_token"], json.dumps(answers)
                )

            control_store2 = VisualControlStore(root / "control2.sqlite3")
            control_store2.create_cycle(GATE_CYCLE, SUBJECT, "1", deadline_at=_time.time() + 3600)
            broker2 = VisualBroker(
                buffer=buffer, store=control_store2,
                sender_status=make_real_sender_status(
                    db_path=db_path, sender_python=sender_python, repo_root=REPO
                ),
                gate_loader=lambda: None, gate_key=b"test-gate-key", integration_version="1",
            )
            report2 = asyncio.run(
                run_blind_gate(
                    buffer=buffer, sender=sender, broker=broker2, subject=SUBJECT,
                    gate_cycle_ref=GATE_CYCLE, signing_key=b"test-gate-key",
                    key_journal_path=root / "key-journal2.json",
                    intent_store=control_store2,
                    timeout_s=30, poll_s=0.2, dot_actor=guessing_dot,
                )
            )
            self.assertFalse(report2.passed)
            self.assertFalse(report2.journal_complete)



if __name__ == "__main__":
    unittest.main()
