"""Operator-only primary profile history and trusted export reconciliation."""

import argparse
import getpass
import json
import subprocess
from hashlib import sha256
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from Scripts.optimizer_export import compare_export, portable_profile, read_export

from . import optimizer_data as data, optimizer_memory as memory, optimizer_store as store
from .optimizer_contract import HEX64, METRIC_POLICY_VERSION, ContractError, canonical, digest, profile_digest
from .optimizer_evaluation import EVALUATOR_VERSION


class ActivationError(ContractError):
    """The candidate is not ready to become the primary profile."""


def _current(db):
    return db.execute("SELECT * FROM optimizer_profile_history ORDER BY id DESC LIMIT 1").fetchone()


def _basis(db, expected_revision):
    row = _current(db)
    if row is None or row["id"] != expected_revision:
        raise ActivationError("Основной профиль изменился. Обновите просмотр.")
    profile = store.profile(db, row["profile"])
    if profile["digest"] != row["profile_digest"] or profile_digest(profile["profile"]) != row["profile_digest"]:
        raise ActivationError("Версия основного профиля повреждена")
    return row, profile


def _previous(profile):
    return {"version_id": profile["id"], "digest": profile["digest"]}


def _history_entry(db, profile, operation, *, author, previous=None, restored=None, parity=None):
    row = db.execute(
        """INSERT INTO optimizer_profile_history(profile,profile_digest,operation,previous,restored,parity,author)
        VALUES(?,?,?,?,?,?,?) RETURNING *""",
        (profile["id"], profile["digest"], operation, previous, restored, parity, author),
    ).fetchone()
    return dict(row)


def _read_local(root, name):
    root = Path(root).resolve(strict=True)
    target = (root / name).resolve(strict=True)
    if not target.is_relative_to(root) or target.relative_to(root).as_posix() != name:
        raise ActivationError("Вход проверки недоступен")
    return target.read_bytes()


def _worker_versions(worker):
    # Use the same interpreter and working tree as the configured queue worker.
    command = [worker.python, "-c",
               "import sys,json; from Scripts.optimizer_versions import observed_versions;"
               "print(json.dumps(observed_versions(json.load(sys.stdin))))"]
    try:
        result = subprocess.run(command, cwd=worker.workspace, input=canonical(worker.settings),
                                text=True, capture_output=True, timeout=120, check=True)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ActivationError("Не удалось подтвердить текущие версии исполнителя") from None


def _evaluation_report(db, access, final_digest, closed_count):
    row = db.execute("SELECT body FROM optimizer_evaluation_reports WHERE split=?", (access.split_id,)).fetchone()
    if row is None or not db.execute(
        """SELECT 1 FROM optimizer_split_reveals WHERE split=? AND source='evaluation'""", (access.split_id,)
    ).fetchone():
        raise ActivationError("Независимая оценка ещё не завершена")
    result = json.loads(row["body"])
    if (result.get("final") != final_digest or result.get("evaluator") != EVALUATOR_VERSION
            or result.get("metric_policy") != METRIC_POLICY_VERSION):
        raise ActivationError("Независимая оценка относится к другому финалу или политике")
    if result.get("status") != "evaluated" or result.get("eligible") is not True or result.get("reasons"):
        raise ActivationError("Независимая оценка не разрешает принятие")
    scores = result.get("scores", {})
    if set(scores) != {"full", "regional_base", "candidate"} or any(
        scores[branch].get("expected") != closed_count or scores[branch].get("processed") != closed_count
        or scores[branch].get("coverage") != 1 or scores[branch].get("missing_ids") != []
        for branch in scores
    ):
        raise ActivationError("Независимая проверка выполнена не полностью")
    return result


class OptimizerActivation:
    """The access provider is Manager's trusted local optimizer configuration."""

    def __init__(self, catalog, access_provider):
        self.catalog = catalog
        self.access_provider = access_provider

    def _final(self, db, run_id):
        grant, access = self.access_provider.run_access(db, None, run_id, "evaluation")
        run = data._bound_run(db, access, ("evaluation",))
        pin = db.execute(
            "SELECT * FROM optimizer_evaluation_finals WHERE split=? AND run=?",
            (access.split_id, run_id),
        ).fetchone()
        if pin is None:
            raise ActivationError("Финальный кандидат не зафиксирован")
        frozen = json.loads(pin["body"])
        split = data._split(db, access.split_id)
        baseline = store.profile(db, run["profile_id"])
        candidate = frozen["profiles"]["candidate"]
        hashed = profile_digest(candidate)
        if (digest(frozen) != pin["digest"] or frozen["run"] != run_id or frozen["attempt"] != pin["attempt"]
                or frozen["versions"] != run["versions"] or frozen["plan"] != run["plan_digest"]
                or frozen["metric"] != run["metric"] or frozen["search_snapshot"] != run["snapshot_digest"]
                or frozen["closed_snapshot"] != split["closed_snapshot"] or frozen["manifest"] != split["manifest_digest"]
                or frozen["evaluator"] != EVALUATOR_VERSION
                or profile_digest(frozen["profiles"]["regional_base"]) != baseline["digest"]):
            raise ActivationError("Зафиксированные входы финала изменились")
        if hashed == baseline["digest"]:
            raise ActivationError("Финальный профиль совпадает с исходным")
        return grant, access, run, pin, baseline, candidate, hashed

    def initialize(self, expected, profile_id, *, author):
        with self.catalog.open(True) as db:
            if expected != 0 or _current(db) is not None:
                raise ActivationError("Основной профиль уже выбран")
            choices = {grant["profile_id"] for grant in self.access_provider.grants.values()}
            if profile_id not in choices:
                raise ActivationError("Выберите основание из локальной конфигурации")
            baseline = store.profile(db, profile_id)
            if profile_digest(baseline["profile"]) != baseline["digest"]:
                raise ActivationError("Версия основания повреждена")
            return _history_entry(db, baseline, "initialize", author=author)

    def rollback(self, expected_revision, *, author):
        with self.catalog.open(True) as db:
            current, _ = _basis(db, expected_revision)
            effective = current if current["restored"] is None else db.execute(
                "SELECT * FROM optimizer_profile_history WHERE id=?", (current["restored"],)
            ).fetchone()
            prior = db.execute("SELECT * FROM optimizer_profile_history WHERE id=?", (effective["previous"],)).fetchone()
            if prior is None:
                raise ActivationError("Нет предыдущего основного профиля")
            if prior["restored"] is not None:
                prior = db.execute("SELECT * FROM optimizer_profile_history WHERE id=?", (prior["restored"],)).fetchone()
            restored = store.profile(db, prior["profile"])
            if profile_digest(restored["profile"]) != prior["profile_digest"]:
                raise ActivationError("Версия для отката повреждена")
            return _history_entry(db, restored, "rollback", author=author, previous=current["id"], restored=prior["id"])

    def export_inputs(self, run_id, expected_revision):
        """Trusted CLI input to the existing export producer, without closed inputs."""
        with self.catalog.open() as db:
            db.execute("BEGIN")
            _, active = _basis(db, expected_revision)
            _, access, _, pin, baseline, candidate, _ = self._final(db, run_id)
            if active["id"] != baseline["id"]:
                raise ActivationError("Основание кандидата не является основным профилем")
            frames = data.search_snapshot(db, access.split_id)["frames"]
            return {"profile": candidate, "previous": _previous(baseline), "revision": expected_revision,
                    "attempt": pin["attempt"], "frames": [
                        {key: item[key] for key in ("id", "image_sha256")} for item in frames
                    ]}

    @staticmethod
    def _manifest(directory, checksum, candidate, baseline):
        if not HEX64.fullmatch(checksum):
            raise ActivationError("Нужен SHA-256 манифеста, сохранённый при экспорте")
        try:
            manifest = read_export(directory, manifest_sha256=checksum)
        except (OSError, ValueError, KeyError, TypeError):
            raise ActivationError("Файлы экспорта не соответствуют зафиксированному манифесту") from None
        portable, _ = portable_profile(candidate)
        if (manifest["profile_digest"] != profile_digest(candidate)
                or manifest["portable_digest"] != profile_digest(portable)
                or manifest["previous"] != _previous(baseline)):
            raise ActivationError("Экспорт относится к другому кандидату или основанию")
        return manifest

    def register_export(self, run_id, expected_revision, directory, manifest_sha256):
        """Called only by a trusted local operator, before verifying the replay."""
        directory = Path(directory).resolve(strict=True)
        with self.catalog.open(True) as db:
            current, active = _basis(db, expected_revision)
            _, _, _, pin, baseline, candidate, hashed = self._final(db, run_id)
            if active["id"] != baseline["id"]:
                raise ActivationError("Основание кандидата не является основным профилем")
            self._manifest(directory, manifest_sha256, candidate, baseline)
            return db.execute(
                """INSERT INTO optimizer_parity_exports(run,basis,final_digest,profile_digest,directory,manifest_sha256)
                VALUES(?,?,?,?,?,?) RETURNING id""",
                (run_id, current["id"], pin["digest"], hashed, str(directory), manifest_sha256),
            ).fetchone()[0]

    @staticmethod
    def _latest_export(db, run_id):
        return db.execute(
            "SELECT * FROM optimizer_parity_exports WHERE run=? ORDER BY id DESC LIMIT 1", (run_id,)
        ).fetchone()

    @staticmethod
    def _latest_check(db, export):
        return db.execute(
            "SELECT * FROM optimizer_parity_checks WHERE export=? ORDER BY id DESC LIMIT 1", (export,)
        ).fetchone()

    def _comparison(self, db, registered, current, final, report_path):
        _, access, run, pin, baseline, candidate, hashed = final
        if (registered["basis"] != current["id"] or baseline["id"] != current["profile"]
                or registered["final_digest"] != pin["digest"] or registered["profile_digest"] != hashed):
            raise ActivationError("Экспортная сверка привязана к прежнему основанию или финалу")
        manifest = self._manifest(registered["directory"], registered["manifest_sha256"], candidate, baseline)
        frames = {row["id"]: row for row in data.search_snapshot(db, access.split_id)["frames"]}
        read_receipt = memory.OptimizerMemory(self.catalog)._read_queue_receipt
        attempt, meta, predictions = memory._worker_result(db, run, pin["attempt"], frames, read_receipt)
        if (attempt["status"] != "completed" or meta["profile_digest"] != hashed
                or json.loads(meta["versions"]) != run["versions"] or predictions.keys() != frames.keys()):
            raise ActivationError("Нужна полная квитанция Python для того же финала")
        receipt_hash = next(row["sha256"] for row in store.artifacts(db, pin["attempt"])
                            if row["kind"] == "optimizer_receipt")
        result = compare_export(
            registered["directory"],
            {"complete": True, "plan": {"profile_digest": hashed}, "frames": predictions},
            report_path, manifest_sha256=registered["manifest_sha256"],
        )
        if result.get("matched") is True and (
            result.get("profile_digest") != hashed or result.get("previous") != _previous(baseline)
            or result.get("files") != manifest["files"] or result.get("frames") != len(frames)
            or not HEX64.fullmatch(result.get("report_sha256", ""))
        ):
            raise ActivationError("Результат сверки не связан с зарегистрированным экспортом")
        return result, receipt_hash

    def record_check(self, export_id, report_path):
        """Persist the server's own compare_export result, never a client verdict."""
        report_path = Path(report_path).resolve(strict=True)
        with self.catalog.open(True) as db:
            registered = db.execute("SELECT * FROM optimizer_parity_exports WHERE id=?", (export_id,)).fetchone()
            if registered is None or self._latest_export(db, registered["run"])["id"] != export_id:
                raise ActivationError("Экспорт больше не актуален")
            current, _ = _basis(db, registered["basis"])
            result, receipt_sha = self._comparison(db, registered, current, self._final(db, registered["run"]), report_path)
            check = db.execute(
                """INSERT INTO optimizer_parity_checks(export,report_path,result,receipt_sha256)
                VALUES(?,?,?,?) RETURNING id""",
                (export_id, str(report_path), canonical(result), receipt_sha),
            ).fetchone()[0]
            return {"check": check, "matched": result["matched"], "issues": result["issues"]}

    def _verify_sources(self, db, final):
        grant, access, run, _, _, _, _ = final
        worker = self.access_provider.queues[grant].worker
        config = self.access_provider.grants[grant].get("evaluation")
        if not config:
            raise ActivationError("Нужна действующая конфигурация независимой оценки")
        closed = data._frames(db, access.split_id, "closed")
        search = data._frames(db, access.split_id, "search")
        snapshot = data.search_snapshot(db, access.split_id)
        if sha256(Path(config["vocabulary"]).read_bytes()).hexdigest() != snapshot["vocabulary_sha256"]:
            raise ActivationError("Словарь изменился после проверки")
        for item, _ in (*closed, *search):
            name = item["id"]
            if sha256(_read_local(worker.settings["dataset_root"], name)).hexdigest() != item["image_sha256"]:
                raise ActivationError("Изображения изменились после проверки")
            if item["label_sha256"] is not None:
                label_path = config.get("label_files", {}).get(name, Path(name).with_suffix(".txt").as_posix())
                if sha256(_read_local(config["labels_root"], label_path)).hexdigest() != item["label_sha256"]:
                    raise ActivationError("Разметка изменилась после проверки")
        if _worker_versions(worker) != run["versions"]:
            raise ActivationError("Версии моделей, кода или правил изменились")

    @staticmethod
    def _eligible(db, final):
        _, access, _, pin, _, _, _ = final
        samples = data._unique_pixels([frame for frame, _ in data._frames(db, access.split_id, "closed")])
        _evaluation_report(db, access, pin["digest"], len(samples))

    def accept(self, run_id, expected_revision, expected_check, *, author):
        with self.catalog.open(True) as db:
            current, _ = _basis(db, expected_revision)
            final = self._final(db, run_id)
            self._eligible(db, final)
            registered = self._latest_export(db, run_id)
            check = None if registered is None else self._latest_check(db, registered["id"])
            if check is None or check["id"] != expected_check:
                raise ActivationError("Сверка отсутствует или обновилась. Откройте кандидата снова.")
            if json.loads(check["result"]).get("matched") is not True:
                raise ActivationError("Python и ComfyUI не совпали")
            result, receipt_sha = self._comparison(db, registered, current, final, check["report_path"])
            if result.get("matched") is not True or canonical(result) != check["result"] or receipt_sha != check["receipt_sha256"]:
                raise ActivationError("Артефакты сверки изменились после её фиксации")
            self._verify_sources(db, final)
            candidate = store.save_profile(db, final[5], parent=current["profile"], author=author)
            return _history_entry(db, candidate, "accept", previous=current["id"], parity=check["id"], author=author)

    def state(self):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            current = _current(db)
            history = [dict(row) for row in db.execute(
                """SELECT h.*, p.name, p.version FROM optimizer_profile_history h
                JOIN optimizer_profiles p ON p.id=h.profile ORDER BY h.id DESC"""
            )]
            choices = []
            if current is None:
                for profile_id in sorted({grant["profile_id"] for grant in self.access_provider.grants.values()}):
                    row = store.profile(db, profile_id)
                    choices.append({key: row[key] for key in ("id", "name", "version", "digest")})
            runs = []
            for (run_id,) in db.execute("SELECT run FROM optimizer_evaluation_finals ORDER BY rowid DESC"):
                try:
                    self.access_provider.run_access(db, None, run_id, "evaluation")
                except HTTPException:
                    continue
                runs.append(run_id)
            return {"revision": 0 if current is None else current["id"], "history": history, "baselines": choices,
                    "active_profile": None if current is None else store.profile(db, current["profile"])["profile"],
                    "rollback": bool(current and history and db.execute(
                        "SELECT previous FROM optimizer_profile_history WHERE id=?",
                        (current["restored"] or current["id"],)
                    ).fetchone()["previous"]), "runs": runs}

    def view(self, run_id):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            final = self._final(db, run_id)
            baseline, profile, hashed = final[4:]
            current = _current(db)
            registered = self._latest_export(db, run_id)
            check = None if registered is None else self._latest_check(db, registered["id"])
            parity = None if check is None else json.loads(check["result"])
            reasons = []
            if current is None or current["profile"] != baseline["id"]:
                reasons.append("Основание кандидата не является основным профилем")
            elif registered is not None and current["id"] != registered["basis"]:
                reasons.append("Сверка относится к прежней ревизии основного профиля")
            try:
                self._eligible(db, final)
            except ActivationError as exc:
                reasons.append(str(exc))
            if parity is None:
                reasons.append("Сверка Python / ComfyUI не зафиксирована")
            elif parity["matched"] is not True:
                reasons.append("Python и ComfyUI не совпали")
            return {"run": run_id, "profile": profile, "digest": hashed, "previous": _previous(baseline),
                    "revision": 0 if current is None else current["id"], "check": None if check is None else check["id"],
                    "comparison": None if parity is None else {
                        "matched": parity["matched"], "frames": parity.get("frames"),
                        "issues": len(parity["issues"]),
                    }, "reasons": reasons, "can_accept": not reasons}


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_revision: int = Field(ge=0)


class Initialize(Revision):
    profile: int = Field(gt=0)


class Accept(Revision):
    check: int = Field(gt=0)


def optimizer_activation_routes(app, cat, optimizer):
    activation = OptimizerActivation(cat, optimizer)

    def operator(request: Request):
        if getattr(request.state, "optimizer_role", None) != "operator":
            raise HTTPException(403, "Требуется вход оператора")

    router = APIRouter(prefix="/api/optimizer-review/activation", dependencies=[Depends(operator)])

    @router.get("")
    def state():
        return activation.state()

    @router.get("/candidates/{run_id}")
    def candidate(run_id: str):
        return activation.view(run_id)

    @router.post("/initialize")
    def initialize(body: Initialize):
        return activation.initialize(body.expected_revision, body.profile, author=getpass.getuser())

    @router.post("/candidates/{run_id}/accept")
    def accept(run_id: str, body: Accept):
        return activation.accept(run_id, body.expected_revision, body.check, author=getpass.getuser())

    @router.post("/rollback")
    def rollback(body: Revision):
        return activation.rollback(body.expected_revision, author=getpass.getuser())

    app.include_router(router)


def main(argv=None):
    """The filesystem reconciliation path is deliberately a local operator command."""
    from .catalog import Catalog
    from .optimizer_api import OptimizerAccess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inputs", "register"):
        command = commands.add_parser(name)
        command.add_argument("run")
        command.add_argument("revision", type=int)
        if name == "register":
            command.add_argument("directory", type=Path)
            command.add_argument("manifest_sha256")
    command = commands.add_parser("compare")
    command.add_argument("export", type=int)
    command.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    # An operator command does not migrate or create a missing catalog.
    if not (args.data / "catalog.sqlite3").is_file():
        parser.error("Manager catalog does not exist")
    try:
        catalog = Catalog(args.data)
        access = OptimizerAccess(catalog)
        if access.config is None:
            raise ActivationError("Сначала настройте операторский доступ Manager")
        activation = OptimizerActivation(catalog, access)
        if args.command == "inputs":
            value = activation.export_inputs(args.run, args.revision)
        elif args.command == "register":
            value = {"export": activation.register_export(args.run, args.revision, args.directory, args.manifest_sha256)}
        else:
            value = activation.record_check(args.export, args.report)
    except (ValueError, OSError, HTTPException) as exc:
        parser.exit(1, f"{getattr(exc, 'detail', str(exc))}\n")
    print(json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    main()
