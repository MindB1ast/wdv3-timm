"""Restricted optimizer HTTP API and the operator/agent boundary for Manager."""

import hashlib
import hmac
from io import BytesIO
import json
import logging
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import BackgroundTasks, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from . import optimizer_catalog as cards, optimizer_data as data, optimizer_memory as memory
from . import optimizer_method as methodology
from . import optimizer_store as store
from .locking import locked
from .optimizer_contract import HEX64, apply_changes, digest, validate_cache_summary, validate_plan, validate_versions
from .optimizer_evaluation import OptimizerEvaluator
from .optimizer_queue import LocalWorker, OptimizerQueue


_BASE = "/api/optimizer"
_OPERATOR = _BASE + "/operator"
_SESSION = _OPERATOR + "/session"
_COOKIE = "wdv3_operator"
_PUBLIC_ASSETS = re.compile(r"/assets/[\w.-]+\.(?:js|css)")
_POD_ROUTE = re.compile(_BASE + r"/pod/(?:submit|status|result|cancel)/[0-9a-f]{32}")
_AGENT_ROUTES = {
    "GET": re.compile(_BASE + r"/(?:catalog|plan|runs|runs/[0-9a-f]{32}/(?:report|method|frames"
                      r"|frames/[0-9a-f]{32}/preview))"),
    "POST": re.compile(_BASE + r"/(?:runs|runs/[0-9a-f]{32}/(?:plan|memory|memory/compare"
                       r"|series/(?:enqueue|advance|stop|resume|reconcile)))"),
}
_OUTCOMES = frozenset({"completed", "failed", "stopped", "receipt_missing", "worker_failed",
                       "deadline_before_start", "interrupted_without_receipt",
                       "search_input_unavailable", "incomplete_evidence"})


class CachePlanTimeout(HTTPException):
    """Public timeout signal shared by HTTP and the in-process Dot adapter."""

    def __init__(self):
        super().__init__(504, "Превышено время проверки кэша")


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate worker field")
    return obj


def _token_digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", value):
        return ""
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _deny():
    return HTTPException(403, "Доступ к операции или запуску недоступен")


def _fields(value, required=(), optional=()):
    if (type(value) is not dict or not set(required) <= value.keys()
            or value.keys() - (set(required) | set(optional))):
        raise _deny()
    return value


def _query(request, *allowed):
    pairs = request.query_params.multi_items()
    if len(pairs) != len(dict(pairs)) or any(key not in allowed for key, _ in pairs):
        raise _deny()


def _require_hash(value):
    if not isinstance(value, str) or not HEX64.fullmatch(value):
        raise ValueError("Invalid optimizer credential digest")
    return value


class OptimizerAccess:
    """Local configuration is read from the Manager data directory, never HTTP."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.path = catalog.data / "optimizer-access.json"
        self.config = json.loads(self.path.read_bytes()) if self.path.is_file() else None
        if self.config is None:
            return
        if self.config["schema_version"] != 1 or not self.config["grants"]:
            raise ValueError("Invalid optimizer access configuration")
        self.operator = _require_hash(self.config["operator_token_sha256"])
        credentials = {self.operator}
        self.grants = {}
        self.queues = {}
        for name, grant in self.config["grants"].items():
            credential = _require_hash(grant["token_sha256"])
            if credential in credentials or not store.ID_PATTERN.fullmatch(name):
                raise ValueError("Optimizer grants require distinct credentials and valid names")
            data.AccessContext("api", grant["split_id"])
            validate_versions(grant["versions"])
            credentials.add(credential)
            self.grants[name] = grant
            if type(grant.get("pod_only", False)) is not bool:
                raise ValueError("Invalid pod_only flag")
            if grant.get("pod_only"):
                if "worker" in grant or "evaluation" in grant:
                    raise ValueError("Pod grants cannot configure local workers")
                continue
            with catalog.open() as db:
                self._local_split(db, grant["split_id"])
            worker = LocalWorker(**grant["worker"], verify_versions=True)
            self.queues[name] = OptimizerQueue(store.OptimizerStore(catalog), worker)
        search_caches = [Path(queue.worker.settings["store_path"]) for queue in self.queues.values()]
        for grant in self.grants.values():
            if "evaluation" in grant:
                cache = Path(grant["evaluation"]["store_path"]).resolve()
                if any(cache.is_relative_to(search) or search.is_relative_to(cache) for search in search_caches):
                    raise ValueError("Optimizer evaluation and search caches must be separate")
        with catalog.open(True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS optimizer_api_runs (
                run TEXT PRIMARY KEY REFERENCES optimizer_runs(id),
                grant_name TEXT NOT NULL, policy TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS optimizer_run_methods (
                run TEXT PRIMARY KEY REFERENCES optimizer_runs(id),
                method INTEGER NOT NULL REFERENCES methods(id), digest TEXT NOT NULL)""")

    def access(self, request):
        """Return operator/agent identity without falling back after a bad bearer."""
        auth = request.headers.getlist("authorization")
        if auth:
            token = auth[0][7:] if len(auth) == 1 and auth[0].startswith("Bearer ") else ""
        else:
            token = request.cookies.get(_COOKIE)
        key = _token_digest(token)
        if hmac.compare_digest(key, self.operator):
            return "operator", None
        if auth:
            for name, grant in self.grants.items():
                if hmac.compare_digest(key, grant["token_sha256"]):
                    return "agent", name
        return None, None

    def protect(self, request):
        path = request.scope["path"]
        if path in ("/", "/api/health") or _PUBLIC_ASSETS.fullmatch(path):
            return True
        if self.config is None:
            if request.headers.getlist("authorization"):
                return False
            with self.catalog.open() as db:
                # Opting out of the API cannot re-expose an already sealed dataset.
                return db.execute("SELECT 1 FROM optimizer_splits LIMIT 1").fetchone() is None
        if path == _SESSION:
            return True
        role, grant = self.access(request)
        request.state.optimizer_role = role
        request.state.optimizer_grant = grant
        if role == "operator":
            return True
        if role == "agent" and self.grants[grant].get("pod_only"):
            return request.method == "POST" and _POD_ROUTE.fullmatch(path) is not None
        allowed = _AGENT_ROUTES.get(request.method)
        return role == "agent" and allowed is not None and allowed.fullmatch(path) is not None

    @staticmethod
    def _local_split(db, split_id):
        seen = set()
        while split_id is not None:
            if split_id in seen:
                raise _deny()
            seen.add(split_id)
            row = data._split(db, split_id)
            manifest = json.loads(row["body"])
            if ("pod_preparation" in manifest or row["author"] == "pod-compute-v1"
                    or digest(manifest) != row["manifest_digest"]):
                raise _deny()
            split_id = manifest.get("parent")

    def _plan(self, db, name):
        grant = self.grants[name]
        split_id = grant["split_id"]
        if not grant.get("pod_only"):
            self._local_split(db, split_id)
        data.assert_search_open(db, split_id)
        snapshot = data.search_snapshot(db, split_id)
        profile = store.profile(db, grant["profile_id"])
        return validate_plan(dict(schema_version=1, profile=profile["profile"], snapshot=snapshot,
                                  **{field: grant[field] for field in ("hypothesis", "bounds", "metric", "budget")}))

    def _policy(self, name):
        grant = {key: value for key, value in self.grants[name].items() if key != "token_sha256"}
        return digest(grant)

    def run_access(self, db, name, run_id, surface, *, search=False):
        row = db.execute(
            """SELECT a.grant_name,a.policy,b.split FROM optimizer_api_runs a
               JOIN optimizer_run_splits b ON b.run=a.run WHERE a.run=?""", (run_id,)
        ).fetchone()
        if (row is None or row["grant_name"] not in self.grants
                or (name is not None and row["grant_name"] != name)
                or row["policy"] != self._policy(row["grant_name"])):
            raise _deny()
        name = row["grant_name"]
        if self.grants[name]["split_id"] != row["split"]:
            raise _deny()
        if not self.grants[name].get("pod_only"):
            self._local_split(db, row["split"])
        access = data.AccessContext(surface, row["split"], run_id)
        if search:
            data.assert_search_open(db, row["split"])
            data._bound_run(db, access, ("queue", "api", "memory"))
        return name, access

    def create_run(self, name):
        with self.catalog.open(True) as db:
            plan = self._plan(db, name)
            grant = self.grants[name]
            row = db.execute("SELECT run FROM optimizer_api_runs WHERE grant_name=? AND policy=?",
                             (name, self._policy(name))).fetchone()
            if row is not None:
                return row["run"]
            method_id = grant.get("method_id")
            method = None if method_id is None else methodology.read(db, method_id)
            if not plan["hypothesis"]["changes"]:
                plan["hypothesis"].pop("changes")
            run = store.create_run(db, plan, author="optimizer", split_id=grant["split_id"],
                                   versions=grant["versions"])
            db.execute("INSERT INTO optimizer_api_runs VALUES(?,?,?)",
                       (run["id"], name, self._policy(name)))
            if method is not None:
                db.execute("INSERT INTO optimizer_run_methods VALUES(?,?,?)",
                           (run["id"], method["version"], method["digest"]))
            return run["id"]

    def _agent(self, request):
        if request.state.optimizer_role != "agent":
            raise _deny()
        return request.state.optimizer_grant

    def _operator(self, request):
        if request.state.optimizer_role != "operator":
            raise _deny()

    def _candidates(self, db, name, run_id, candidates):
        _, access = self.run_access(db, name, run_id, "queue", search=True)
        run = store.run(db, run_id)
        if type(candidates) is not list or not 1 <= len(candidates) <= run["budget"]["max_candidates"]:
            raise _deny()
        return [data.guard_queue_payload(db, access, {"changes": changes}) for changes in candidates]

    def _evaluation_state(self, db, access):
        if db.execute("""SELECT 1 FROM optimizer_evaluation_finals f
            JOIN optimizer_evaluation_reports p ON p.split=f.split WHERE f.run=?""",
                      (access.run_id,)).fetchone():
            return "reported"
        if db.execute("SELECT 1 FROM optimizer_split_reveals WHERE split=?", (access.split_id,)).fetchone():
            return "closed"
        if db.execute("SELECT 1 FROM optimizer_evaluation_finals WHERE split=?", (access.split_id,)).fetchone():
            return "pinned"
        return "not_requested"

    def _report(self, name, run_id):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            name, access = self.run_access(db, name, run_id, "api")
            evaluation = self._evaluation_state(db, access)
            if evaluation != "not_requested":
                return {"run": run_id, "evaluation": evaluation}
            data._bound_run(db, access, ("api",))
            if not db.execute("SELECT 1 FROM optimizer_series WHERE run=?", (run_id,)).fetchone():
                return {"run": run_id, "series": "not_enqueued", "evaluation": evaluation}
            progress = self.queues[name].status(run_id)
            changes = {row["position"]: json.loads(row["changes"]) for row in db.execute(
                "SELECT position,changes FROM optimizer_queue_items WHERE run=?", (run_id,)
            )}
        # Explicit projection: no raw result, attempt IDs, geometry, paths or failure details.
        items = []
        for item in progress["items"]:
            summary = item["summary"] or {}
            operations = [
                {key: change[key] for key in ("op", "detector", "enabled") if key in change}
                for change in changes[item["position"]]
            ]
            items.append(dict(position=item["position"], state=item["state"],
                              attempt_status=item["attempt_status"],
                              operations=operations,
                              issue_count=summary.get("issue_count"),
                              seconds=summary.get("seconds"), cost=summary.get("cost"),
                              seconds_basis=("reserved_limit" if summary.get("reason") ==
                                             "interrupted_without_receipt" else "measured") if summary else None,
                              reason=summary.get("reason") if summary.get("reason") in _OUTCOMES else None))
        usage, budget = progress["usage"], progress["budget"]
        if progress["paused"]:
            state = "paused"
        elif progress["complete"]:
            state = "complete"
        elif any(item["attempt_status"] in ("running", "unknown") for item in items):
            state = "needs_reconciliation" if any(item["attempt_status"] == "unknown" for item in items) else "running"
        elif usage["attempts"] >= budget["max_attempts"]:
            state = "attempt_budget"
        elif self.queues[name].worker.attempt_seconds > budget["max_seconds"] - usage["seconds"]:
            state = "time_budget"
        else:
            state = "ready"
        return {key: progress[key] for key in ("run", "paused", "budget", "usage", "next_position",
                                               "complete")} | {"items": items, "evaluation": evaluation,
                                                               "series": state}

    def _advance(self, queue, run_id):
        try:
            queue.advance(run_id)
        except (ValueError, OSError, RuntimeError) as error:
            logging.warning("Optimizer dispatch deferred (%s)", type(error).__name__)

    def routes(self, app):
        if self.config is None:
            return

        from .pod_api import pod_routes
        pod_routes(app, self)

        @app.get(_SESSION, response_class=HTMLResponse)
        def login():
            return '<form method="post"><label>Ключ оператора <input name="token" type="password"></label><button>Войти</button></form>'

        @app.post(_SESSION)
        async def unlock(request: Request):
            raw = await request.body()
            if len(raw) > 512:
                raise _deny()
            values = parse_qs(raw.decode("ascii", errors="replace")).get("token", [])
            if len(values) != 1 or not hmac.compare_digest(_token_digest(values[0]), self.operator):
                raise _deny()
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(_COOKIE, values[0], httponly=True, samesite="strict")
            return response

        @app.get(_BASE + "/catalog")
        def catalog(request: Request, goal: str):
            self._agent(request)
            _query(request, "goal")
            if not 1 <= len(goal.strip()) <= 128:
                raise _deny()
            result = cards.search_catalog(goal, **self.config.get("catalog", {}))
            model_fields = ("id", "kind", "name", "title", "state", "ready", "verified", "license",
                            "version", "revision", "url", "capabilities", "detects", "limitations")
            examples = ("id", "title", "purpose", "branches", "editable", "constraints", "dependencies")
            return {
                "examples": [{key: row[key] for key in examples}
                             | {"integrity": {k: row["integrity"][k] for k in ("exists", "matches")}}
                             for row in result["examples"]],
                "models": [{key: row.get(key) for key in model_fields} for row in result["models"]],
                **{key: result[key] for key in ("route_summary", "missing_capabilities", "research")},
            }

        @app.get(_BASE + "/plan")
        def available_plan(request: Request):
            name = self._agent(request)
            _query(request)
            grant = self.grants[name]
            with self.catalog.open() as db:
                db.execute("BEGIN")
                plan = self._plan(db, name)
                view = data.safe_split_view(db, data.AccessContext("api", grant["split_id"]))
                method = None if "method_id" not in grant else methodology.read(db, grant["method_id"])
            profile = plan["profile"]
            return {"baseline": {"name": profile["name"], "wd": profile["tagger"]["model"],
                                 "full": profile["full"], "detectors": [
                                     {key: value for key, value in detector.items()
                                      if key not in ("model_path", "model_sha256")}
                                     for detector in profile["detectors"]]},
                    "targets": plan["hypothesis"]["targets"],
                    **{key: plan[key] for key in ("bounds", "metric", "budget")},
                    "search_count": len(view["frames"]), "method": method}

        @app.post(_BASE + "/runs")
        def create(request: Request, payload: dict):
            name = self._agent(request)
            _query(request)
            _fields(payload)
            return {"run": self.create_run(name)}

        @app.get(_BASE + "/runs")
        def runs(request: Request):
            name = self._agent(request)
            _query(request)
            with self.catalog.open() as db:
                return {"runs": [row["run"] for row in db.execute(
                    "SELECT run FROM optimizer_api_runs WHERE grant_name=? AND policy=?",
                    (name, self._policy(name)))]}

        @app.get(_BASE + "/runs/{run_id}/method")
        def pinned_method(request: Request, run_id: str):
            name = self._agent(request)
            _query(request)
            with self.catalog.open() as db:
                db.execute("BEGIN")
                self.run_access(db, name, run_id, "api")
                row = db.execute("SELECT method,digest FROM optimizer_run_methods WHERE run=?",
                                 (run_id,)).fetchone()
                if row is None:
                    raise _deny()
                method = methodology.read(db, row["method"])
                if method["digest"] != row["digest"]:
                    raise _deny()
                return method

        @app.get(_BASE + "/runs/{run_id}/frames")
        def frames(request: Request, run_id: str, limit: int = 48, after: str | None = None):
            name = self._agent(request)
            _query(request, "limit", "after")
            with self.catalog.open() as db:
                db.execute("BEGIN")
                _, access = self.run_access(db, name, run_id, "api", search=True)
                params = {"limit": limit} if after is None else {"limit": limit, "frame_ref": after}
                data.guard_api_params(db, access, params)
                refs = [row["ref"] for row in data.safe_split_view(db, access)["frames"]]
            start = 0 if after is None else refs.index(after) + 1
            page = refs[start:start + limit]
            return {"frames": [{"ref": ref} for ref in page],
                    "next": page[-1] if start + len(page) < len(refs) else None}

        @app.get(_BASE + "/runs/{run_id}/frames/{frame_ref}/preview")
        def preview_frame(request: Request, run_id: str, frame_ref: str):
            from PIL import Image, ImageOps

            name = self._agent(request)
            _query(request)
            # Keep the visibility check and file read on the same side of any reveal.
            with self.catalog.open(True) as db:
                _, access = self.run_access(db, name, run_id, "api", search=True)
                data.guard_api_params(db, access, {"frame_ref": frame_ref})
                frame = data.resolve_frame(db, access, frame_ref)
                root = Path(self.queues[name].worker.settings["dataset_root"])
                path = (root / frame["id"]).resolve(strict=True)
                if not path.is_relative_to(root) or path.relative_to(root).as_posix() != frame["id"]:
                    raise _deny()
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != frame["image_sha256"]:
                    raise _deny()
            with Image.open(BytesIO(raw)) as original, ImageOps.exif_transpose(original) as image:
                with image.convert("RGBA") as rgba, Image.new("RGBA", image.size, "white") as base:
                    base.alpha_composite(rgba)
                    # The composited image, not metadata or invisible RGB, is the preview.
                    with base.convert("RGB") as pixels, BytesIO() as output:
                        pixels.thumbnail((1024, 1024))
                        pixels.info.clear()
                        pixels.save(output, format="PNG")
                        return Response(output.getvalue(), media_type="image/png")

        @app.post(_BASE + "/runs/{run_id}/plan")
        def preview(request: Request, run_id: str, payload: dict):
            name = self._agent(request)
            _query(request)
            _fields(payload, required=("candidates",), optional=("check_cache",))
            if type(payload.get("check_cache", False)) is not bool:
                raise _deny()
            with self.catalog.open() as db:
                db.execute("BEGIN")
                _, access = self.run_access(db, name, run_id, "queue", search=True)
                candidates = self._candidates(db, name, run_id, payload["candidates"])
                run = store.run(db, run_id)
                baseline = store.profile(db, run["profile_id"])["profile"]
                profiles = {}
                for changes in candidates:
                    profile = apply_changes(baseline, changes)
                    profiles.setdefault(digest(profile), (profile, changes))
                snapshot = data.search_snapshot(db, access.split_id)
            sequence = list(profiles.values())
            result = {"variants": [{"position": i, "operations": [change["op"] for change in changes]}
                                   for i, (_, changes) in enumerate(sequence)],
                      "mode": self.queues[name].worker.settings["mode"], "budget": run["budget"]}
            if payload.get("check_cache"):
                result["cache"] = self._plan_in_worker(name, access, run, snapshot,
                                                      [profile for profile, _ in sequence])
            return result

        @app.post(_BASE + "/runs/{run_id}/memory")
        def memory_search(request: Request, run_id: str, payload: dict):
            name = self._agent(request)
            _query(request)
            _fields(payload, optional=("frame_ref", "limit", "tag", "detector", "source", "outcome"))
            with self.catalog.open() as db:
                db.execute("BEGIN")
                _, access = self.run_access(db, name, run_id, "memory", search=True)
                data.guard_memory_params(db, access, {k: payload[k] for k in ("frame_ref", "limit") if k in payload})
                history = []
                for uid in self.grants[name].get("history", []):
                    try:
                        _, previous = self.run_access(db, None, uid, "memory", search=True)
                    except (HTTPException, data.AccessDenied, data.SplitError):
                        continue
                    history.append(previous)
                return data.project_memory(db, access) | memory.search_trials(
                    db, access, conditions=self.grants[name]["conditions"], history=history, **payload)

        @app.get(_BASE + "/runs/{run_id}/report")
        def report(request: Request, run_id: str):
            _query(request)
            return self._report(self._agent(request), run_id)

        @app.post(_BASE + "/runs/{run_id}/memory/compare")
        def remember(request: Request, run_id: str, payload: dict):
            name = self._agent(request)
            _query(request)
            _fields(payload, required=("baseline", "candidate"))
            if any(type(payload[key]) is not int or payload[key] < 0 for key in payload):
                raise _deny()
            return self._remember(name, run_id, payload["baseline"], payload["candidate"])

        @app.post(_BASE + "/runs/{run_id}/series/{action}")
        def series(request: Request, run_id: str, action: str, payload: dict, background: BackgroundTasks):
            name = self._agent(request)
            _query(request)
            with self.catalog.open() as db:
                db.execute("BEGIN")
                self.run_access(db, name, run_id, "queue", search=True)
                if action == "enqueue":
                    _fields(payload, required=("candidates",))
                    candidates = self._candidates(db, name, run_id, payload["candidates"])
            queue = self.queues[name]
            if action == "enqueue":
                queue.enqueue(run_id, candidates)
            else:
                _fields(payload)
                if action == "advance":
                    queue.status(run_id)  # Ensure an enqueued series exists before submitting.
                    background.add_task(self._advance, queue, run_id)
                    return {"run": run_id, "submitted": True}
                if action not in ("stop", "resume", "reconcile"):
                    raise _deny()
                state = getattr(queue, action)(run_id)
                safe = self._report(name, run_id)
                if state.get("reason") in ("busy", "reconciled"):
                    safe["reason"] = state["reason"]
                return safe
            return self._report(name, run_id)

        self._evaluation_routes(app)

    def _remember(self, name, run_id, baseline, candidate):
        worker = self.queues[name].worker
        root = worker.settings["dataset_root"]
        service = memory.OptimizerMemory(self.catalog)
        with self.catalog.open(True) as db:
            _, access = self.run_access(db, name, run_id, "memory", search=True)
            attempts = dict(db.execute(
                """SELECT position,attempt FROM optimizer_queue_items
                   WHERE run=? AND state IN ('completed','reused','failed')""", (run_id,)))
            if baseline not in attempts or candidate not in attempts:
                raise _deny()
            run = store.run(db, run_id)
            wd = store.profile(db, run["profile_id"])["profile"]["tagger"]["model"]
            wd_path = Path(worker.settings["wd_models"][wd])
            wd_folder = wd_path.parent if wd_path.is_file() else wd_path
            vocab = (wd_folder / "selected_tags.csv").read_bytes()
            bindings = {}
            for frame, ref in data._eligible_frames(db, access.split_id, "search"):
                image = db.execute(
                    """SELECT i.id,i.head FROM images i JOIN roots r ON r.id=i.root
                       WHERE r.path=? AND i.path=? AND i.digest=? AND i.present AND i.head IS NOT NULL""",
                    (root, frame["id"], frame["image_sha256"]),
                ).fetchone()
                if image is not None:
                    bindings[ref] = (image["id"], image["head"])
            trial = memory.record_trial(db, access, attempts[baseline], attempts[candidate],
                                        frame_versions=bindings, vocabulary_bytes=vocab,
                                        conditions=self.grants[name]["conditions"],
                                        read_artifact=service._read_queue_receipt)
            return {"trial_ref": trial}

    def _plan_in_worker(self, name, access, run, snapshot, profiles, *, deadline_at=None):
        worker = self.queues[name].worker
        from Scripts.remote_snapshot import local_versions
        with self.catalog.open() as db:
            worker.verify_snapshot(db, run, access)
        seconds = min(25, run["budget"]["max_seconds"], worker.attempt_seconds)
        request = dict(catalog=str(self.catalog.file), run=access.run_id, split_id=access.split_id,
                       profiles=profiles, settings=worker.settings, versions=local_versions(run["versions"]),
                       frames=[{key: frame[key] for key in ("id", "image_sha256")}
                               for frame in snapshot["frames"]], seconds_limit=seconds)
        try:
            with locked(self.queues[name].coordinator_lock):
                timeout = seconds + 2
                if deadline_at is not None:
                    timeout = min(timeout, deadline_at - time.time())
                    if timeout <= 0:
                        raise CachePlanTimeout()
                result = subprocess.run([worker.python, "-m", "Scripts.optimizer_queue_worker", "--plan"],
                                        cwd=worker.workspace, input=json.dumps(request).encode(),
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        check=True, start_new_session=True,
                                        timeout=timeout)
            # Recheck after the worker's read transaction to suppress a now-stale report.
            with self.catalog.open() as db:
                db.execute("BEGIN")
                self.run_access(db, name, access.run_id, "queue", search=True)
                worker.verify_snapshot(db, run, access)
            summaries = json.loads(result.stdout, object_pairs_hook=_unique_object)
            if not isinstance(summaries, list) or len(summaries) != len(profiles):
                raise ValueError("Invalid cache plan length")
            for entry in summaries:
                validate_cache_summary(entry, worker.settings["mode"])
            return summaries
        except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as error:
            # The Windows worker watchdog exits with 124. A generic kill (e.g.
            # SIGKILL on POSIX) cannot reliably be distinguished from an OOM.
            if isinstance(error, subprocess.TimeoutExpired) or (
                    isinstance(error, subprocess.CalledProcessError) and error.returncode == 124):
                raise CachePlanTimeout() from None
            raise HTTPException(409, "Проверка кэша недоступна") from None

    def _evaluation_routes(self, app):
        @app.post(_OPERATOR + "/runs/{run_id}/final")
        def pin(request: Request, run_id: str, payload: dict):
            self._operator(request)
            _query(request)
            _fields(payload, required=("position",))
            if type(payload["position"]) is not int:
                raise _deny()
            with self.catalog.open() as db:
                name, access = self.run_access(db, None, run_id, "evaluation")
            if name not in self.queues:
                raise _deny()
            queue = self.queues[name]
            with locked(queue.coordinator_lock), locked(queue.worker_lock):
                queue._reconcile_locked()
                progress = queue.status(run_id)
                if not progress["complete"] and not progress["paused"]:
                    raise HTTPException(409, "Сначала остановите поисковую серию")
                item = next((item for item in progress["items"] if item["position"] == payload["position"]
                             and item["state"] in ("completed", "reused")), None)
                if item is None:
                    raise _deny()
                return {"profile_digest": OptimizerEvaluator(self.catalog).pin_final(access, item["attempt"])}

        @app.post(_OPERATOR + "/runs/{run_id}/evaluate")
        def evaluate(request: Request, run_id: str, payload: dict, background: BackgroundTasks):
            self._operator(request)
            _query(request)
            _fields(payload)
            with self.catalog.open() as db:
                name, access = self.run_access(db, None, run_id, "evaluation")
                if self._evaluation_state(db, access) != "pinned":
                    raise _deny()
            if "evaluation" not in self.grants[name]:
                raise HTTPException(409, "Оценочный исполнитель не настроен")
            background.add_task(self._evaluate, name, run_id, access.split_id)
            return {"submitted": True}

        @app.get(_OPERATOR + "/runs/{run_id}/evaluation")
        def evaluation(request: Request, run_id: str):
            self._operator(request)
            _query(request)
            with self.catalog.open() as db:
                _, access = self.run_access(db, None, run_id, "evaluation")
            return OptimizerEvaluator(self.catalog).report(access)

    def _evaluate(self, name, run_id, split_id):
        worker = self.queues[name].worker
        command = [worker.python, "-m", "Scripts.optimizer_evaluation_worker"]
        request = dict(catalog=str(self.catalog.file), run=run_id, split=split_id,
                       settings=worker.settings, evaluation=self.grants[name]["evaluation"])
        try:
            with locked(self.queues[name].coordinator_lock):
                subprocess.run(command, cwd=worker.workspace, input=json.dumps(request).encode(),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except (OSError, RuntimeError) as error:
            logging.warning("Optimizer evaluation not submitted (%s)", type(error).__name__)
