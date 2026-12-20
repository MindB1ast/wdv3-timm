"""Operator-only ordinary tagging. The journal owns results, never captions on disk.

Standalone Manager (no optimizer-access.json): generate a random URL-safe token
with secrets.token_urlsafe(32). Store only its lowercase SHA-256 hex digest in
<Manager data>/tag-operator.sha256, restart, and enter the token at
/api/tag-operator/session on the Manager origin. The session is tag-only and
expires on restart. With optimizer access configured use its operator login.
"""

import asyncio
import hmac
import json
import re
import secrets
import sqlite3
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from hashlib import sha256
from threading import Event, Lock, Thread
from typing import Literal
from urllib.parse import parse_qs

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from .catalog import digest as file_digest, frame, safe
from .optimizer_api import _token_digest
from .optimizer_data import AccessDenied


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: int = Field(gt=0, le=2**63 - 1)
    stamp: int = Field(ge=0, le=2**63 - 1)


JOB_ID = r"^[0-9a-f]{32}$"


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=JOB_ID)
    mode: Literal["local", "remote"]
    device: Literal["cpu", "cuda"]
    items: list[Item] = Field(min_length=1, max_length=10000)
    profile: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")


class TagRejected(Exception):
    """Engine verified that nothing was dispatched or execution definitively failed."""


PAUSE_STATES = {
    "low_ram": "paused_memory",
    "memory": "paused_memory",
    "cuda_unavailable": "paused_cuda",
}


class TagPaused(Exception):
    """Engine verified a resource stop, including shutdown of the executor."""

    def __init__(self, code: str):
        if type(code) is not str or code not in PAUSE_STATES:
            raise ValueError("Неизвестная причина паузы")
        self.code = code
        super().__init__(code)


DETAIL = {
    "running": "Идёт тегирование",
    "cancelling": "Запрошена отмена. Ожидается подтверждение.",
    "cancelled": "Отмена подтверждена",
    "completed": "Тегирование завершено",
    "failed": "Задание отклонено или завершилось ошибкой",
    "paused_memory": "Недостаточно памяти. Отмените задание перед новым запуском.",
    "paused_cuda": "CUDA недоступна. Отмените задание перед новым запуском.",
    "unknown": "Исход неизвестен. До сверки с исполнителем новые запуски заблокированы.",
}
TERMINAL = {"completed", "cancelled", "failed"}


def standalone_session(app, catalog):
    """Keep the ordinary login separate from all optimizer privileges."""
    try:
        key = (catalog.data / "tag-operator.sha256").read_text("ascii").strip()
    except FileNotFoundError:
        return None, None
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Неверный формат tag-operator.sha256")
    session = secrets.token_urlsafe(32)
    path = "/api/tag-operator/session"

    @app.get(path, response_class=HTMLResponse)
    def login():
        return ('<form method="post"><label>Ключ оператора тегирования '
                '<input type="password" name="token" autocomplete="off"></label>'
                '<button>Войти</button></form>')

    @app.post(path)
    async def unlock(request: Request):
        raw = await request.body()
        if len(raw) > 512:
            raise AccessDenied("Требуется вход оператора")
        values = parse_qs(raw.decode("ascii", "replace")).get("token", [])
        if len(values) != 1 or not hmac.compare_digest(_token_digest(values[0]), key):
            raise AccessDenied("Требуется вход оператора")
        response = RedirectResponse("/", status_code=303)
        response.set_cookie("wdv3_tag_operator", session, path="/api/tag-jobs",
                            httponly=True, samesite="strict")
        return response

    return session, key


def check_inputs(db, items):
    seen = set()
    rows = []
    blocked = set()
    # Ordinary tagging has no grant for any split partition, including search.
    for digest, pixel in db.execute(
        """SELECT image_sha256, json_extract(frame_body,'$.pixel_sha256')
           FROM optimizer_split_frames"""
    ):
        blocked.add(("image", digest))
        if not isinstance(pixel, str) or not re.fullmatch("[0-9a-f]{64}", pixel):
            raise AccessDenied("Нет проверенной идентичности защищённого кадра")
        blocked.add(("pixel", pixel))
    for item in items:
        if item.id in seen:
            raise ValueError("Кадр указан дважды")
        seen.add(item.id)
        row = frame(db, item.id)
        if row["present"] != 1 or row["problem"] != "" or row["stamp"] != item.stamp:
            raise ValueError("Кадр недоступен или изменился. Обновите выборку.")
        rows.append(row)
        if not blocked:
            continue
        if ("image", row["digest"]) in blocked:
            raise AccessDenied("Кадр закрыт")
        pixel = db.execute("SELECT pixel FROM optimizer_verified_pixels WHERE image=?",
                           (row["digest"],)).fetchone()
        if (not pixel or not re.fullmatch("[0-9a-f]{64}", pixel[0])
                or ("pixel", pixel[0]) in blocked):
            raise AccessDenied("Кадр закрыт")
    return rows


def binding(authority, rows):
    """Pin the operator and original catalog occurrences without recording paths."""
    inputs = [[r[k] for k in ("id", "stamp", "head", "digest", "root", "folder", "path", "ro")]
              for r in rows]
    return sha256(json.dumps([authority, inputs]).encode()).hexdigest()


def check_results(results, expected):
    if (not isinstance(results, list) or len(results) != len(expected)
            or any(type(r) is not dict or set(r) != {"id", "caption"}
                   or type(r["id"]) is not int or not isinstance(r["caption"], str)
                   for r in results)
            or {r["id"] for r in results} != expected):
        raise ValueError("Не подтверждено полное покрытие")


def view(row):
    job = Start.model_validate_json(row["request"])
    if job.id != row["id"]:
        raise ValueError("Нарушена привязка задания")
    state = row["state"]
    return dict(job.model_dump(exclude={"items"}), total=len(job.items), completed=row["completed"], state=state,
                detail=DETAIL[state], terminal=state in TERMINAL, results=[])


def lookup(db, uid):
    row = db.execute("SELECT * FROM tag_jobs WHERE id=?", (uid,)).fetchone()
    if row is None:
        raise HTTPException(404, "Задание не найдено")
    return view(row)


class TagJobs:
    def __init__(self, catalog):
        self.catalog = catalog
        self.lock = Lock()
        self.worker = None
        self.stop = Event()
        self.closed = False
        with catalog.open(True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS tag_jobs(
                id TEXT PRIMARY KEY, request TEXT NOT NULL, state TEXT NOT NULL,
                completed INTEGER NOT NULL DEFAULT 0, results TEXT NOT NULL DEFAULT '[]')""")
            db.execute("CREATE TABLE IF NOT EXISTS tag_job_tombstones(id TEXT PRIMARY KEY)")
            db.execute("""CREATE TABLE IF NOT EXISTS tag_job_bindings(
                id TEXT PRIMARY KEY REFERENCES tag_jobs(id), fingerprint TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS tag_job_pauses(
                id TEXT PRIMARY KEY REFERENCES tag_jobs(id), code TEXT NOT NULL)""")
            # Never redispatch after a Manager restart, even for a pending cancellation.
            db.execute("UPDATE tag_jobs SET state='unknown' WHERE state IN ('running','cancelling')")

    def profiles(self):
        try:
            from .tag_execution import profiles

            return [{"id": p["id"], "name": p["name"]} for p in profiles(self.catalog)]
        except Exception:
            # Keep history readable even if the engine configuration is unavailable.
            return []

    def start(self, query: Start):
        uid = query.id
        job = query.model_dump(mode="json")
        with self.lock:
            with self.catalog.open(True) as db:
                existing = db.execute("SELECT * FROM tag_jobs WHERE id=?", (uid,)).fetchone()
                if existing:
                    if json.loads(existing["request"]) != job:
                        raise HTTPException(409, "Идентификатор уже связан с другим запросом")
                    return view(existing)
                if db.execute("SELECT 1 FROM tag_job_tombstones WHERE id=?", (uid,)).fetchone():
                    raise HTTPException(409, "После сверки требуется новый идентификатор")
                if self.closed:
                    raise HTTPException(409, "Manager завершает работу")
                current = db.execute("SELECT state FROM tag_jobs ORDER BY rowid DESC LIMIT 1").fetchone()
                if current and current["state"] not in TERMINAL:
                    raise HTTPException(409, DETAIL[current["state"]])
                if query.mode == "remote" and query.device != "cuda":
                    raise HTTPException(409, "Удалённый запуск требует CUDA")
                if query.profile not in {p["id"] for p in self.profiles()}:
                    raise HTTPException(409, "Профиль недоступен")
                try:
                    rows = check_inputs(db, query.items)
                except AccessDenied:
                    raise
                except ValueError:
                    raise HTTPException(409, "Проверьте выборку и версии кадров") from None
                db.execute("INSERT INTO tag_jobs(id,request,state) VALUES(?,?,'running')",
                           (uid, json.dumps(job)))
                db.execute("INSERT INTO tag_job_bindings VALUES(?,?)",
                           (uid, binding(self.authority, rows)))
                initial = lookup(db, uid)
            try:
                self.stop = Event()
                self.worker = Thread(target=self.run, args=(job, self.stop), daemon=True)
                self.worker.start()
            except RuntimeError:
                self.worker = None
                self.finish(uid, "failed")
                with self.catalog.open() as db:
                    return lookup(db, uid)
            return initial

    def finish(self, uid, state, results=None):
        with self.catalog.open(True) as db:
            db.execute(
                """UPDATE tag_jobs SET state=?, results=?, completed=coalesce(?,completed)
                   WHERE id=? AND state IN ('running','cancelling')""",
                (state, json.dumps(results or []), len(results) if results is not None else None, uid),
            )

    def run(self, job, stop):
        uid = job["id"]
        expected = {item["id"] for item in job["items"]}

        def progress(count):
            if type(count) is not int or not 0 <= count <= len(expected):
                raise ValueError("Некорректный прогресс")
            with self.catalog.open(True) as db:
                db.execute("""UPDATE tag_jobs SET completed=max(completed,?)
                    WHERE id=? AND state IN ('running','cancelling')""", (count, uid))

        try:
            from .tag_execution import execute

            if stop.is_set():
                raise CancelledError
            results = execute(self.catalog, job, progress, stop.is_set)
            check_results(results, expected)
        except CancelledError:
            self.finish(uid, "cancelled")
        except TagPaused as pause:
            # A late resource report must never replace an uncertain outcome.
            with self.catalog.open(True) as db:
                changed = db.execute(
                    """UPDATE tag_jobs
                       SET state=CASE WHEN state='cancelling' THEN 'cancelled' ELSE ? END
                       WHERE id=? AND state IN ('running','cancelling')""",
                    (PAUSE_STATES[pause.code], uid),
                ).rowcount
                if changed:
                    db.execute("INSERT INTO tag_job_pauses(id,code) VALUES(?,?)", (uid, pause.code))
        except TagRejected:
            self.finish(uid, "failed")
        except Exception:
            # Neither a transport error nor the cancellation request proves a stop.
            self.finish(uid, "unknown")
        else:
            self.finish(uid, "completed", results)

    def reconcile(self, uid: str):
        # Serialize the absence decision with registration, including across connections.
        try:
            with self.catalog.open(True) as db:
                row = db.execute("SELECT * FROM tag_jobs WHERE id=?", (uid,)).fetchone()
                if row is None:
                    db.execute("INSERT INTO tag_job_tombstones(id) VALUES(?) ON CONFLICT(id) DO NOTHING",
                               (uid,))
                    return {"absent": True, "id": uid}
                if row["state"] != "unknown":
                    return view(row)
            return self.resolve_unknown(uid, row["request"])
        except sqlite3.Error:
            raise HTTPException(503, "Не удалось сверить журнал заданий") from None

    def resolve_unknown(self, uid, request):
        # No catalog transaction while the adapter talks to the original executor.
        job = json.loads(request)
        expected = {item["id"] for item in job["items"]}
        try:
            from .tag_execution import reconcile

            outcome = reconcile(self.catalog, job)
            if isinstance(outcome, list):
                check_results(outcome, expected)
                state, results = "completed", outcome
            elif type(outcome) is str and outcome in ("failed", "cancelled"):
                state, results = outcome, None
            else:
                state, results = "unknown", None
        except TagPaused as pause:
            # Only explicit reconciliation can prove a resource stop after loss of contact.
            with self.catalog.open(True) as db:
                changed = db.execute(
                    "UPDATE tag_jobs SET state=? WHERE id=? AND state='unknown' AND request=?",
                    (PAUSE_STATES[pause.code], uid, request),
                ).rowcount
                if changed:
                    db.execute("INSERT INTO tag_job_pauses(id,code) VALUES(?,?)", (uid, pause.code))
                return lookup(db, uid)
        except Exception:
            state, results = "unknown", None
        with self.catalog.open(True) as db:
            if state != "unknown":
                db.execute(
                    """UPDATE tag_jobs SET state=?, results=?, completed=coalesce(?,completed)
                       WHERE id=? AND state='unknown' AND request=?""",
                    (state, json.dumps(results or []), len(results) if results else None, uid, request),
                )
            return lookup(db, uid)

    def cancel(self, uid: str):
        with self.lock, self.catalog.open(True) as db:
            if db.execute("UPDATE tag_jobs SET state='cancelling' WHERE id=? AND state='running'",
                          (uid,)).rowcount:
                self.stop.set()
            else:
                # The engine has already confirmed a stop. Retain its evidence and progress.
                db.execute("""UPDATE tag_jobs SET state='cancelled'
                              WHERE id=? AND state IN ('paused_memory','paused_cuda')""", (uid,))
            return lookup(db, uid)

    @asynccontextmanager
    async def lifespan(self, app):
        try:
            yield
        finally:
            with self.lock:
                self.closed = True
                self.stop.set()
                worker = self.worker
            if worker:
                await asyncio.to_thread(worker.join, 5)
                if worker.is_alive():
                    with self.catalog.open(True) as db:
                        db.execute("UPDATE tag_jobs SET state='unknown' WHERE state IN ('running','cancelling')")

    def authority_current(self):
        config = self.catalog.data / "optimizer-access.json"
        try:
            if self.authority[0] == "optimizer":
                current = json.loads(config.read_bytes())["operator_token_sha256"]
            else:
                if config.exists():
                    return False
                current = (self.catalog.data / "tag-operator.sha256").read_text("ascii").strip()
            return current == self.authority[1]
        except (OSError, ValueError, TypeError, KeyError):
            return False

    def publish(self, job):
        """Only release a complete, currently authorized batch. Never hash files under a write lock."""
        if job["state"] != "completed":
            return job
        query = None
        try:
            with self.catalog.open() as db:
                row = db.execute("""SELECT j.request,j.results,b.fingerprint FROM tag_jobs j
                    LEFT JOIN tag_job_bindings b ON b.id=j.id WHERE j.id=? AND j.state='completed'""",
                                 (job["id"],)).fetchone()
                if row is None:
                    raise AccessDenied()
                query = Start.model_validate_json(row["request"])
                rows = check_inputs(db, query.items)
                if query.id != job["id"] or binding(self.authority, rows) != row["fingerprint"]:
                    raise AccessDenied()
                for source in rows:
                    path = safe(source["folder"], source["path"])
                    if not path.is_file() or file_digest(path) != source["digest"]:
                        raise AccessDenied()
                # A seal, rescan or edit may have committed during disk I/O.
                db.execute("BEGIN")
                if (binding(self.authority, check_inputs(db, query.items)) != row["fingerprint"]
                        or not self.authority_current()):
                    raise AccessDenied()
                for source in rows:
                    if not db.execute("SELECT 1 FROM versions WHERE id=? AND image=?",
                                      (source["head"], source["id"])).fetchone():
                        raise AccessDenied()
                results = json.loads(row["results"])
                check_results(results, {item.id for item in query.items})
        except (ValueError, OSError, sqlite3.Error, RuntimeError):
            if query is None:
                raise HTTPException(503, "Не удалось сверить журнал заданий") from None
            # Keep completed/total and the UI's one-row-per-input contract, never stored text.
            return dict(job, detail="Подписи недоступны", results=[
                {"id": item.id, "caption": "Подпись недоступна"} for item in query.items
            ])
        return dict(job, results=results)

    def routes(self, app, *, optimizer):
        standalone = optimizer.config is None
        session = None
        if standalone:
            session, key = standalone_session(app, self.catalog)
            self.authority = ("standalone", key)
        else:
            self.authority = ("optimizer", optimizer.operator)

        def operator(request: Request):
            if not self.authority_current():
                raise AccessDenied("Требуется повторный вход оператора")
            if getattr(request.state, "optimizer_role", None) == "operator":
                return
            cookie = request.cookies.get("wdv3_tag_operator", "")
            if not (session and cookie.isascii() and hmac.compare_digest(cookie, session)):
                raise AccessDenied("Требуется вход оператора")

        router = APIRouter(prefix="/api/tag-jobs", dependencies=[Depends(operator)])

        @router.get("")
        def status():
            with self.catalog.open() as db:
                row = db.execute("SELECT * FROM tag_jobs ORDER BY rowid DESC LIMIT 1").fetchone()
            return {"profiles": self.profiles(), "current": self.publish(view(row)) if row else None}

        @router.get("/{uid}")
        def get(uid: str):
            with self.catalog.open() as db:
                job = lookup(db, uid)
            return self.publish(job)

        @router.post("")
        def start(query: Start):
            return self.publish(self.start(query))

        @router.post("/{uid}/reconcile")
        def reconcile(uid: str = Path(pattern=JOB_ID)):
            job = self.reconcile(uid)
            return job if job.get("absent") else self.publish(job)

        @router.post("/{uid}/cancel")
        def cancel(uid: str):
            return self.publish(self.cancel(uid))

        app.include_router(router)
