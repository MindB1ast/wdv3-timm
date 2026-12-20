"""Durable, serial optimizer dispatch. This module imports no model or image libraries."""

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
import time

from Scripts.artifact_store import atomic_write, sha256

from . import optimizer_data, optimizer_store
from .locking import locked
from .optimizer_contract import apply_changes, canonical, digest, snapshot_digest


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS optimizer_series (
        run TEXT PRIMARY KEY REFERENCES optimizer_runs(id),
        request_digest TEXT NOT NULL, worker_digest TEXT NOT NULL,
        paused INTEGER NOT NULL DEFAULT 0)""",
    """CREATE TABLE IF NOT EXISTS optimizer_queue_items (
        run TEXT NOT NULL REFERENCES optimizer_series(run), position INTEGER NOT NULL,
        changes TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
        attempt TEXT REFERENCES optimizer_attempts(id), PRIMARY KEY(run, position))""",
    """CREATE TABLE IF NOT EXISTS optimizer_dispatches (
        attempt TEXT PRIMARY KEY REFERENCES optimizer_attempts(id),
        run TEXT NOT NULL, position INTEGER NOT NULL,
        request_digest TEXT NOT NULL, seconds_limit REAL NOT NULL,
        state TEXT NOT NULL DEFAULT 'active', seconds REAL,
        FOREIGN KEY(run,position) REFERENCES optimizer_queue_items(run,position))""",
)


def _search_input(db, run):
    """The server-side handoff from the fixed split. Never fall back to caller input."""
    row = db.execute("SELECT split FROM optimizer_run_splits WHERE run=?", (run["id"],)).fetchone()
    if row is None:
        raise optimizer_data.AccessDenied("Для очереди нужен фиксированный поисковый раздел")
    split = optimizer_data.search_snapshot(db, row["split"])
    if snapshot_digest(split) != run["snapshot_digest"]:
        raise optimizer_data.AccessDenied("Поисковый снимок больше не соответствует запуску")
    access = optimizer_data.AccessContext("queue", row["split"], run["id"])
    frames = [{key: frame[key] for key in ("id", "image_sha256")} for frame in split["frames"]]
    return access, frames


class _CurrentTransaction:
    """Run the search reservation API inside the queue's existing write transaction."""

    def __init__(self, db):
        self.db = db

    @contextmanager
    def open(self, write=False):
        yield self.db


class LocalWorker:
    """Configuration chosen by the local operator; never populated by an agent request."""

    def __init__(self, python, *, dataset_root, store_path, wd_models, attempt_seconds,
                 yolo_models=None, sam_models=None, device="cpu", mode="reuse", workspace=None,
                 verify_versions=False, schedule="frame", low_memory_mode=True,
                 reserve_mib=768, tree_limit_mib=4608, poll_seconds=0.25, remote_snapshot=None):
        if (type(attempt_seconds) not in (int, float)
                or not math.isfinite(attempt_seconds) or attempt_seconds <= 0):
            raise ValueError("attempt_seconds must be finite and positive")
        if mode not in ("reuse", "reuse_only"):
            raise ValueError("Unsupported optimizer mode")
        if device not in ("cpu", "cuda"):
            raise ValueError("Unsupported local optimizer device")
        from Scripts.low_ram_mode import normalize_limits, normalize_schedule
        schedule = normalize_schedule(schedule, low_memory_mode)
        limits = normalize_limits(reserve_mib, tree_limit_mib, poll_seconds)
        if schedule == "staged_cpu" and device != "cpu":
            raise ValueError("schedule=staged_cpu requires device='cpu'")
        self.python = str(Path(python).absolute())
        self.workspace = Path(workspace or Path(__file__).resolve().parents[1]).resolve()
        self.verify_versions = verify_versions
        self.attempt_seconds = float(attempt_seconds)
        self.schedule = schedule
        self.low_memory_mode = low_memory_mode
        self.limits = limits
        self.settings = dict(
            dataset_root=str(Path(dataset_root).resolve()), store_path=str(Path(store_path).resolve()),
            wd_models={key: str(Path(path).resolve()) for key, path in wd_models.items()},
            yolo_models={key: str(Path(path).resolve()) for key, path in (yolo_models or {}).items()},
            sam_models={key: str(Path(path).resolve()) for key, path in (sam_models or {}).items()},
            device=device, mode=mode, schedule=schedule, low_memory_mode=low_memory_mode,
            reserve_mib=limits["reserve_mib"], tree_limit_mib=limits["tree_limit_mib"],
            poll_seconds=limits["poll_seconds"],
        )
        if remote_snapshot is not None:
            from Scripts.artifact_store import check_id
            if not verify_versions or mode != "reuse_only" or device != "cpu" or schedule != "frame":
                raise ValueError("Producer snapshot requires verified cpu/frame reuse_only")
            self.settings["remote_snapshot"] = check_id(remote_snapshot)

    def current_versions(self):
        command = [self.python, "-c",
                   "import sys,json; from Scripts.optimizer_versions import observed_versions;"
                   "print(json.dumps(observed_versions(json.load(sys.stdin))))"]
        try:
            result = subprocess.run(command, cwd=self.workspace, input=canonical(self.settings),
                                    text=True, capture_output=True, timeout=120, check=True)
            local = json.loads(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ValueError("Не удалось подтвердить текущие версии исполнителя") from exc
        if "remote_snapshot" in self.settings:
            from Scripts.remote_snapshot import bound_versions
            return bound_versions(local, self.settings["remote_snapshot"], self.workspace)
        return local

    def verify_snapshot(self, db, run, access):
        code = (run["versions"] or {}).get("code")
        ref = self.settings.get("remote_snapshot")
        if ref is None and not (isinstance(code, dict) and "remote_snapshot" in code):
            return
        from Scripts.artifact_store import ArtifactStore
        from Scripts.remote_snapshot import snapshot
        if (not ref or not self.verify_versions or self.settings["mode"] != "reuse_only"
                or not isinstance(code, dict) or code.get("remote_snapshot") != ref):
            raise optimizer_data.AccessDenied("Снимок производителя не привязан к запуску")
        root = self.settings["dataset_root"]
        try:
            baseline = optimizer_store.profile(db, run["profile_id"])
            if digest(baseline["profile"]) != baseline["digest"]:
                raise ValueError("profile changed")
            store = ArtifactStore(root, self.settings["store_path"])

            def read(name):
                path = store.resolve_dataset_path(name)
                if path.relative_to(store.dataset_root).as_posix() != name or path.is_relative_to(store.root):
                    raise ValueError("invalid input path")
                return path.read_bytes()

            verified = optimizer_data.verify_search_input(db, access, load_image=read)
            data = snapshot(store, ref, verify=True)
            if data["schema"] == "remote-search-stages-v1":
                raise ValueError("unverified portion")
            if data["schema"] == "verified-search-v1":
                from audit.remote_package import split_pin
                if (data["split"] != split_pin(db, access.split_id)
                        or data["frames"] != [f["image_sha256"] for f in verified["frames"]]):
                    raise ValueError("changed campaign membership")
            if (data["search"] != run["snapshot_digest"]
                    or data["vocabulary"] != verified["vocabulary_sha256"]
                    or sorted(data["frames"]) != sorted(f["image_sha256"] for f in verified["frames"])
                    or self.current_versions() != run["versions"]):
                raise ValueError("changed pins")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise optimizer_data.AccessDenied("Снимок, версии или доступ изменились") from exc

    @property
    def identity(self):
        return digest(dict(python=self.python, workspace=str(self.workspace), verify_versions=self.verify_versions,
                           settings=self.settings, seconds=self.attempt_seconds))

    def launch(self, directory):
        command = [self.python, "-m", "Scripts.optimizer_queue_worker", str(directory)]
        return subprocess.run(command, cwd=self.workspace, check=False,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True).returncode


class OptimizerQueue:
    """Server-only API. All calls take an authorized local run ID, never frame IDs."""

    def __init__(self, store, worker):
        self.store = store
        self.worker = worker
        self.catalog = store.catalog
        self.root = self.catalog.data / "optimizer-queue"
        self.root.mkdir(exist_ok=True)
        self.worker_lock = self.root / "worker.lock"
        self.coordinator_lock = self.root / "coordinator.lock"
        with self.catalog.open(True) as db:
            for statement in _SCHEMA:
                db.execute(statement)

    @staticmethod
    def _series(db, run_id):
        row = db.execute("SELECT * FROM optimizer_series WHERE run=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError("Очередь запуска не найдена")
        return row

    def enqueue(self, run_id, candidates):
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise ValueError("Нужен конечный непустой список кандидатов")
        with self.catalog.open(True) as db:
            run = optimizer_store.run(db, run_id)
            access, _ = _search_input(db, run)
            self.worker.verify_snapshot(db, run, access)
            if run["versions"] is None:
                raise ValueError("Версии входов должны быть зафиксированы в запуске")
            baseline = optimizer_store.profile(db, run["profile_id"])["profile"]
            distinct = {}
            for changes in candidates:
                requested = optimizer_data.guard_queue_payload(db, access, {"changes": changes})
                candidate = digest(apply_changes(baseline, requested))
                distinct.setdefault(candidate, requested)
                if len(distinct) > run["budget"]["max_candidates"]:
                    raise ValueError("Число кандидатов превышает бюджет запуска")
            changes = list(distinct.values())
            request_digest = digest(list(distinct))
            existing = db.execute("SELECT * FROM optimizer_series WHERE run=?", (run_id,)).fetchone()
            if existing is None:
                db.execute("INSERT INTO optimizer_series(run,request_digest,worker_digest) VALUES(?,?,?)",
                           (run_id, request_digest, self.worker.identity))
                db.executemany("INSERT INTO optimizer_queue_items(run,position,changes) VALUES(?,?,?)",
                               [(run_id, index, canonical(change)) for index, change in enumerate(changes)])
            elif (existing["request_digest"] != request_digest
                  or existing["worker_digest"] != self.worker.identity):
                raise ValueError("Серия или настройки исполнителя отличаются от зафиксированных")
        return self.status(run_id)

    def stop(self, run_id):
        with self.catalog.open(True) as db:
            self._series(db, run_id)
            db.execute("UPDATE optimizer_series SET paused=1 WHERE run=?", (run_id,))
        return self.status(run_id)

    def resume(self, run_id):
        """Allow future dispatch; actual dispatch always reconciles first."""
        with self.catalog.open(True) as db:
            row = self._series(db, run_id)
            if row["worker_digest"] != self.worker.identity:
                raise ValueError("Настройки исполнителя изменились")
            _search_input(db, optimizer_store.run(db, run_id))
            db.execute("UPDATE optimizer_series SET paused=0 WHERE run=?", (run_id,))
        return self.status(run_id)

    @staticmethod
    def _usage(db, run_id):
        count, spent, reserved = db.execute(
            """SELECT count(*),coalesce(sum(seconds),0),
                      coalesce(sum(CASE WHEN state='active' THEN seconds_limit ELSE 0 END),0)
               FROM optimizer_dispatches WHERE run=?""", (run_id,),
        ).fetchone()
        return dict(attempts=count, seconds=spent, reserved_seconds=reserved, cost=0.0)

    def status(self, run_id):
        """Progress only. Detailed worker receipts are internal artifact links."""
        with self.catalog.open() as db:
            db.execute("BEGIN")
            series = self._series(db, run_id)
            budget = optimizer_store.run(db, run_id)["budget"]
            rows = db.execute(
                """SELECT q.position,q.state,q.attempt,a.status AS attempt_status,
                          CASE WHEN d.attempt IS NOT NULL THEN a.result END AS result
                   FROM optimizer_queue_items q LEFT JOIN optimizer_attempts a ON q.attempt=a.id
                   LEFT JOIN optimizer_dispatches d ON a.id=d.attempt
                   WHERE q.run=? ORDER BY q.position""", (run_id,),
            ).fetchall()
            items = []
            for row in rows:
                result = json.loads(row["result"]) if row["result"] else None
                items.append(dict(position=row["position"], state=row["state"], attempt=row["attempt"],
                                  attempt_status=row["attempt_status"], summary=result
                                  if result and result.get("schema") == "optimizer-queue-v1" else None))
            usage = self._usage(db, run_id)
            history = [dict(row) for row in db.execute(
                """SELECT d.position,d.attempt,d.state,d.seconds,a.outcome
                   FROM optimizer_dispatches d JOIN optimizer_attempts a ON a.id=d.attempt
                   WHERE d.run=? ORDER BY d.rowid""", (run_id,))]
            next_position = next((item["position"] for item in items
                                  if item["state"] in ("pending", "running")), None)
            return dict(run=run_id, paused=bool(series["paused"]), items=items, budget=budget,
                        usage=usage, history=history, next_position=next_position,
                        complete=next_position is None)

    def _verify_remote_result(self, db, token, profile, frames, raw, *, repeat=False):
        from Scripts.artifact_store import ArtifactStore
        from Scripts.remote_snapshot import snapshot, require
        from Scripts.persistent_evidence import load_evidence
        from Scripts.inference_plan import pixel_identity
        from Scripts.workflow_api import normalized_image

        settings = self.worker.settings
        store = ArtifactStore(settings["dataset_root"], settings["store_path"])
        pins = snapshot(store, settings["remote_snapshot"])
        dispatch = db.execute("SELECT request_digest FROM optimizer_dispatches WHERE attempt=?",
                              (token,)).fetchone()
        request = json.loads((self.root / token / "request.json").read_bytes())
        receipt = json.loads(raw)
        if repeat:
            require(db.execute("SELECT 1 FROM optimizer_artifacts WHERE attempt=? AND kind=? AND sha256=?",
                               (token, "optimizer_receipt", sha256(raw))).fetchone(), "changed receipt")
        require(dispatch and digest(request) == dispatch["request_digest"] == receipt["request_digest"]
                and receipt["attempt"] == request["attempt"] == token and request["profile"] == profile
                and request["frames"] == frames and request["settings"] == settings
                and receipt["complete"] is True and not receipt.get("reason"), "invalid replay receipt")
        report = receipt["report"]
        plan = report["plan"]
        calls = report["costs"]["model_calls"]
        require(report["complete"] is True and report["run_id"] == token and not report["issues"]
                and plan["mode"] == "reuse_only" and plan["ready"] is True
                and plan["profile_digest"] == digest(profile)
                and set(report["frames"]) == {f["id"] for f in frames}
                and [p["id"] for p in plan["frames"]] == [f["id"] for f in frames]
                and {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"} <= calls.keys()
                and all(type(n) is int and n == 0 for n in calls.values()), "invalid replay report")
        sources = {d["name"] for d in profile["detectors"] if d["enabled"]}
        for frame in frames:
            name = frame["id"]
            row = report["frames"][name]
            record = store.load(row["evidence_ref"])
            evidence = load_evidence(store, row["evidence_ref"]).data()
            with normalized_image(store.resolve_dataset_path(name)) as image:
                pixels = pixel_identity(image)
            actions = row["actions"]
            require(row["complete"] is True and not row["issues"] and record["stage"] == "evidence"
                    and len(evidence["frames"]) == 1 and evidence["frames"][0]["pixel_identity"] == pixels
                    and evidence["model"]["identity"] == pins["producer"]["full"]
                    and set(evidence["frames"][0]["detectors"]) == set(row["regions"]) == sources
                    and any(a["stage"] == "wd_full" for a in actions)
                    and {a["source"] for a in actions if a["stage"] == "yolo_geometry"} == sources
                    and set(record["dependencies"]) == {a["artifact_id"] for a in actions}
                    and all(a["status"] == "reused" and a["image_id"] == pixels
                            and pins["stages"][a["computation_key"]] == a["artifact_id"]
                            and store.load(a["artifact_id"])["stage"] == a["stage"] for a in actions),
                    "invalid replay evidence")

    def _prepare(self, run_id):
        with self.catalog.open(True) as db:
            series = self._series(db, run_id)
            if series["worker_digest"] != self.worker.identity:
                raise ValueError("Настройки исполнителя изменились")
            if series["paused"]:
                return "paused", None
            item = db.execute(
                """SELECT * FROM optimizer_queue_items WHERE run=? AND state IN ('pending','running')
                   ORDER BY position LIMIT 1""", (run_id,),
            ).fetchone()
            if item is None:
                return "complete", None
            if item["state"] == "running":
                return "needs_reconciliation", None
            run = optimizer_store.run(db, run_id)
            try:
                access, frames = _search_input(db, run)
                self.worker.verify_snapshot(db, run, access)
            except (optimizer_data.AccessDenied, optimizer_data.SplitError):
                db.execute("UPDATE optimizer_series SET paused=1 WHERE run=?", (run_id,))
                return "search_input_unavailable", None
            budget, usage = run["budget"], self._usage(db, run_id)
            if usage["attempts"] >= budget["max_attempts"]:
                return "attempt_budget", None
            seconds = self.worker.attempt_seconds
            if seconds > budget["max_seconds"] - usage["seconds"] - usage["reserved_seconds"]:
                return "time_budget", None
            changes = json.loads(item["changes"])
            baseline = optimizer_store.profile(db, run["profile_id"])["profile"]
            profile = apply_changes(baseline, changes)
            reservation = optimizer_data.OptimizerData(_CurrentTransaction(db)).reserve_search_attempt(
                access, {"changes": changes})
            candidate_key = optimizer_store._run_repeat_key(
                profile, run["snapshot_digest"], run["versions"], access.split_id)
            token = optimizer_store.repeat(db, candidate_key)["attempt"]["id"]
            if reservation["requires_reconciliation"]:
                return "needs_reconciliation", None
            state = "reused" if reservation["reused"] else "running"
            if state == "reused" and "remote_snapshot" in self.worker.settings:
                try:
                    raw = (self.root / token / "receipt.json").read_bytes()
                    self._verify_remote_result(db, token, profile, frames, raw, repeat=True)
                except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
                    db.execute("UPDATE optimizer_series SET paused=1 WHERE run=?", (run_id,))
                    return "search_input_unavailable", None
            db.execute("UPDATE optimizer_queue_items SET state=?,attempt=? WHERE run=? AND position=?",
                       (state, token, run_id, item["position"]))
            if state == "reused":
                self.worker.verify_snapshot(db, run, access)
                return "reused", None
            request = dict(schema_version=1, attempt=token, profile=profile,
                           run=run_id, split_id=access.split_id, catalog=str(self.catalog.file),
                           frames=frames, settings=self.worker.settings, seconds_limit=seconds,
                           deadline=time.monotonic() + seconds)
            if self.worker.verify_versions:
                request["versions"] = run["versions"]
                if "remote_snapshot" in self.worker.settings:
                    from Scripts.remote_snapshot import local_versions
                    request["versions"] = local_versions(run["versions"])
            db.execute(
                """INSERT INTO optimizer_dispatches(attempt,run,position,request_digest,seconds_limit)
                   VALUES(?,?,?,?,?)""", (token, run_id, item["position"], digest(request), seconds),
            )
            optimizer_store.update_attempt(db, token, state="running")
            return "dispatch", request

    def _settle(self, db, row, *, abandon):
        """While holding worker.lock, commit a receipt or fence a late starter."""
        token = row["attempt"]
        directory = self.root / token
        receipt_path = directory / "receipt.json"
        if not receipt_path.is_file():
            if not abandon:
                optimizer_store.update_attempt(db, token, state="unknown", outcome="receipt_missing")
                return None
            started = directory / "started"
            if started.is_file() and os.name != "nt":
                # A SIGKILL/OOM can remove the process holding worker.lock while
                # leaving a SAM subprocess alive. Refuse dispatch until the group dies.
                group = int(started.read_text(encoding="ascii"))
                if group <= 0:
                    raise ValueError("Invalid optimizer worker process group")
                try:
                    os.killpg(group, 0)
                except ProcessLookupError:
                    pass
                except PermissionError as exc:
                    raise TimeoutError("Cannot verify optimizer worker process group") from exc
                else:
                    raise TimeoutError("Optimizer worker process group is still present")
            atomic_write(directory / "cancelled", b"")
            seconds = row["seconds_limit"] if started.is_file() else 0.0
            state, item_state = "stopped", "pending"
            summary = dict(schema="optimizer-queue-v1", complete=False, seconds=seconds,
                           cost=0.0, reason="interrupted_without_receipt")
        else:
            raw = receipt_path.read_bytes()
            receipt = json.loads(raw)
            seconds = receipt.get("seconds")
            if (receipt.get("schema_version") != 1 or receipt.get("attempt") != token
                    or receipt.get("request_digest") != row["request_digest"]
                    or type(seconds) not in (int, float) or not 0 <= seconds <= row["seconds_limit"]
                    or type(receipt.get("complete")) is not bool or receipt.get("cost") != 0):
                raise ValueError("Квитанция исполнителя не соответствует попытке")
            state = item_state = "completed" if receipt["complete"] else "failed"
            run = optimizer_store.run(db, row["run"])
            code = (run["versions"] or {}).get("code")
            remote = isinstance(code, dict) and "remote_snapshot" in code
            if remote:
                try:
                    if self._series(db, row["run"])["worker_digest"] != self.worker.identity:
                        raise optimizer_data.AccessDenied("Исполнитель изменился")
                    access, frames = _search_input(db, run)
                    self.worker.verify_snapshot(db, run, access)
                    if receipt["complete"]:
                        item = db.execute("SELECT changes FROM optimizer_queue_items WHERE run=? AND position=?",
                                          (row["run"], row["position"])).fetchone()
                        baseline = optimizer_store.profile(db, run["profile_id"])["profile"]
                        profile = apply_changes(baseline, json.loads(item["changes"]))
                        self._verify_remote_result(db, token, profile, frames, raw)
                except (optimizer_data.AccessDenied, optimizer_data.SplitError, ValueError, KeyError,
                        TypeError, OSError, AttributeError, IndexError):
                    state = item_state = "failed"
                    receipt.update(complete=False, reason="search_input_unavailable", report={})
            if receipt.get("reason") == "search_input_unavailable":
                item_state = "pending"
                db.execute("UPDATE optimizer_series SET paused=1 WHERE run=?", (row["run"],))
            report = receipt.get("report") or {}
            costs = report.get("costs", {})
            summary = dict(schema="optimizer-queue-v1", complete=receipt["complete"], seconds=seconds,
                           cost=0.0, reason=receipt.get("reason"),
                           model_calls=costs.get("model_calls", {}),
                           geometry_attempts=costs.get("geometry_attempts", {}),
                           issue_count=len(report.get("issues", [])))
            if not remote or receipt.get("reason") != "search_input_unavailable":
                optimizer_store.link_artifact(db, token, "optimizer_receipt", str(receipt_path),
                                              sha256(raw), len(raw))
        optimizer_store.update_attempt(db, token, state=state,
                                       outcome=summary["reason"] or state, result=summary)
        db.execute("UPDATE optimizer_dispatches SET state=?,seconds=? WHERE attempt=?",
                   (state, seconds, token))
        db.execute("UPDATE optimizer_queue_items SET state=? WHERE run=? AND position=?",
                   (item_state, row["run"], row["position"]))
        return summary["reason"] or state

    def _reconcile_locked(self):
        # Reconcile orphaned attempts globally before dispatching even a different run.
        with self.catalog.open(True) as db:
            rows = db.execute("SELECT * FROM optimizer_dispatches WHERE state='active'").fetchall()
            return [self._settle(db, row, abandon=True) for row in rows]

    def reconcile(self, run_id):
        self.status(run_id)
        try:
            with locked(self.coordinator_lock), locked(self.worker_lock):
                self._reconcile_locked()
        except TimeoutError:
            return dict(self.status(run_id), reason="busy")
        return dict(self.status(run_id), reason="reconciled")

    def advance(self, run_id):
        """Drain in order until done, paused, budget-blocked or an outcome is unknown."""
        try:
            with locked(self.coordinator_lock):
                with locked(self.worker_lock):
                    self._reconcile_locked()
                while True:
                    reason, request = self._prepare(run_id)
                    if reason == "reused":
                        continue
                    if reason != "dispatch":
                        break
                    directory = self.root / request["attempt"]
                    atomic_write(directory / "request.json", canonical(request).encode("utf-8"))
                    try:
                        self.worker.launch(directory)
                    except OSError:
                        # The next reconciliation verifies the journal and fences a late worker.
                        pass
                    with locked(self.worker_lock), self.catalog.open(True) as db:
                        row = db.execute("SELECT * FROM optimizer_dispatches WHERE attempt=?",
                                         (request["attempt"],)).fetchone()
                        settled = self._settle(db, row, abandon=False)
                        if settled is None:
                            reason = "needs_reconciliation"
                            break
                        if settled == "search_input_unavailable":
                            reason = settled
                            break
        except TimeoutError:
            reason = "busy"
        return dict(self.status(run_id), reason=reason)
