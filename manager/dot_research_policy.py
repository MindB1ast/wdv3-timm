"""Operator policy for the Dot optimizer research loop (task 1.1).

Disabled by default. Validation binds a proposed cycle to the *actual*
Manager state: the optimizer grant (split, versions, baseline profile),
the sealed search split (still open, snapshot pin matches), and the
absence of busy/repeated runs. No credentials are read here beyond the
already-loaded grant table passed in by the caller.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace

from . import optimizer_data as data
from .optimizer_contract import HEX64, canonical, digest, validate_versions
from .optimizer_store import ID_PATTERN, run as store_run

_RECIPIENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9|_.:-]{2,255}$")

# Pilot ceilings from design.md decision 3: Manager-side limits may only
# shrink the budget, never exceed these.
MAX_TURNS = 6
MAX_SERIES = 2
MAX_VARIANTS = 6
MAX_TOTAL_SECONDS = 1800.0
MAX_COMPUTE_SECONDS = 180.0
MAX_PAYLOAD_PER_TURN = 64 * 1024
MAX_PAYLOAD_TOTAL = 768 * 1024
MIN_RESERVE_MIB = 768
MAX_TREE_PRIVATE_MIB = 4608


class PolicyError(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ResearchLimits:
    max_dot_turns: int
    max_series: int
    max_variants: int
    max_total_seconds: float
    max_compute_seconds: float
    max_model_calls: int
    max_payload_bytes_per_turn: int
    max_payload_bytes_total: int
    reserve_mib: int = MIN_RESERVE_MIB
    tree_private_mib: int = MAX_TREE_PRIVATE_MIB
    workers: int = 1

    @classmethod
    def pilot(cls) -> "ResearchLimits":
        return cls(
            max_dot_turns=6, max_series=2, max_variants=6,
            max_total_seconds=1800.0, max_compute_seconds=180.0,
            max_model_calls=0, max_payload_bytes_per_turn=64 * 1024,
            max_payload_bytes_total=768 * 1024,
        )

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class SearchPermission:
    """One pre-issued right to exactly one series (one run)."""

    permission_id: str
    grant_name: str
    split_id: str
    run_id: str
    snapshot_digest: str
    versions_digest: str
    mode: str = "reuse_only"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class ResearchPolicy:
    """Operator-fixed research authorisation. Disabled unless enabled."""

    enabled: bool = False
    goal: str = ""
    recipient: str = ""
    split_id: str = ""
    grant_name: str = ""
    baseline_profile_id: str = ""
    baseline_digest: str = ""
    snapshot_digest: str = ""
    versions: dict = field(default_factory=dict)
    metric_digest: str = ""
    bounds_digest: str = ""
    methodology_digest: str = ""
    deadline_at: float = 0.0
    limits: ResearchLimits | None = None
    permissions: tuple[SearchPermission, ...] = ()

    @property
    def versions_digest(self) -> str:
        return digest(validate_versions(self.versions)) if self.versions else ""

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "goal": self.goal,
            "recipient": self.recipient,
            "split_id": self.split_id,
            "grant_name": self.grant_name,
            "baseline_profile_id": self.baseline_profile_id,
            "baseline_digest": self.baseline_digest,
            "snapshot_digest": self.snapshot_digest,
            "versions": self.versions,
            "versions_digest": self.versions_digest,
            "metric_digest": self.metric_digest,
            "bounds_digest": self.bounds_digest,
            "methodology_digest": self.methodology_digest,
            "deadline_at": self.deadline_at,
            "limits": None if self.limits is None else self.limits.to_dict(),
            "permissions": [p.to_dict() for p in self.permissions],
        }


def policy_digest(policy: ResearchPolicy) -> str:
    return digest(policy.to_dict())


def _fail(reason: str, message: str):
    raise PolicyError(reason, message)


def _finite_positive(value, name: str) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        _fail("invalid_limits", f"{name}: требуется конечное положительное число")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        _fail("invalid_limits", f"{name}: требуется конечное положительное число")
    return value


def _validate_limits(limits: ResearchLimits | None) -> ResearchLimits:
    if limits is None:
        _fail("invalid_limits", "не заданы конечные лимиты исследования")
    values = {}
    for name in ("max_dot_turns", "max_series", "max_variants", "max_model_calls",
                 "max_payload_bytes_per_turn", "max_payload_bytes_total",
                 "reserve_mib", "tree_private_mib", "workers"):
        raw = getattr(limits, name)
        if type(raw) is not int:
            _fail("invalid_limits", f"{name}: требуется целое конечное значение")
        if name != "max_model_calls" and raw < 1:
            _fail("invalid_limits", f"{name}: требуется положительное целое значение")
        values[name] = raw
    for name in ("max_total_seconds", "max_compute_seconds"):
        values[name] = _finite_positive(getattr(limits, name), name)
    if values["workers"] != 1:
        _fail("invalid_limits", "workers: допускается ровно один тяжёлый исполнитель")
    if values["max_model_calls"] != 0:
        _fail("invalid_limits", "max_model_calls: пилот только reuse_only, вызовы моделей запрещены")
    if values["max_dot_turns"] > MAX_TURNS or values["max_series"] > MAX_SERIES:
        _fail("invalid_limits", "превышены предельные значения пилота для обращений/серий")
    if values["max_variants"] > MAX_VARIANTS:
        _fail("invalid_limits", "превышено предельное число вариантов пилота")
    if values["max_total_seconds"] > MAX_TOTAL_SECONDS:
        _fail("invalid_limits", "превышен предельный бюджет времени пилота")
    if values["max_compute_seconds"] > MAX_COMPUTE_SECONDS:
        _fail("invalid_limits", "превышен предельный вычислительный бюджет пилота")
    if values["max_compute_seconds"] > values["max_total_seconds"]:
        _fail("invalid_limits", "вычислительный бюджет больше общего")
    if values["max_payload_bytes_per_turn"] > MAX_PAYLOAD_PER_TURN:
        _fail("invalid_limits", "превышен лимит полезных данных на обращение")
    if values["max_payload_bytes_total"] > MAX_PAYLOAD_TOTAL:
        _fail("invalid_limits", "превышен суммарный лимит полезных данных")
    if values["max_payload_bytes_total"] < values["max_payload_bytes_per_turn"]:
        _fail("invalid_limits", "суммарный лимит меньше лимита одного обращения")
    if values["reserve_mib"] < MIN_RESERVE_MIB:
        _fail("invalid_limits", "резерв памяти ниже минимального резерва пилота")
    if values["tree_private_mib"] > MAX_TREE_PRIVATE_MIB:
        _fail("invalid_limits", "превышен лимит private-дерева пилота")
    if values["max_series"] > values["max_dot_turns"]:
        _fail("invalid_limits", "серий больше, чем обращений Dot")
    return replace(limits, **{k: values[k] for k in values})


def _validate_real_run(db, access, policy: ResearchPolicy, perm: SearchPermission,
                       versions_digest: str) -> None:
    """Bind one permission to a REAL run created via OptimizerAccess.create_run.

    The run must pass the same run_access check the API enforces (current
    grant policy, split binding, snapshot), use a reuse_only worker, match
    baseline/bounds/metric/methodology pins, and have no series or attempts.
    Invented run IDs fail here.
    """
    grants = getattr(access, "grants", None) or {}
    grant = grants.get(perm.grant_name)
    if grant is None:
        _fail("unknown_grant", "грант оптимизатора не найден")
    if grant.get("split_id") != policy.split_id:
        _fail("pin_mismatch", "split_id гранта не совпадает с политикой")
    if grant.get("profile_id") not in (None, policy.baseline_profile_id):
        _fail("pin_mismatch", "базовый профиль не совпадает с грантом")
    try:
        grant_versions = validate_versions(grant["versions"])
    except Exception:
        _fail("unknown_grant", "версии гранта не прошли проверку")
    if digest(grant_versions) != versions_digest:
        _fail("pin_mismatch", "пины версий не совпадают с грантом")
    queue = (getattr(access, "queues", None) or {}).get(perm.grant_name)
    worker_mode = getattr(getattr(queue, "worker", None), "mode", None)
    if worker_mode is None and queue is not None:
        worker_mode = queue.worker.settings.get("mode")
    if worker_mode != "reuse_only":
        _fail("invalid_permissions", "реальный режим исполнителя гранта не reuse_only")
    # Revoked/changed grant policy vs never-bound run distinction.
    api_row = db.execute(
        "SELECT policy FROM optimizer_api_runs WHERE run=?", (perm.run_id,)
    ).fetchone()
    if api_row is not None and api_row[0] != access._policy(perm.grant_name):
        _fail("revoked_policy", "политика гранта изменилась после создания запуска")
    try:
        access.run_access(db, perm.grant_name, perm.run_id, "queue", search=True)
    except Exception:
        _fail("run_not_bound", "запуск не создан через OptimizerAccess.create_run или недоступен гранту")
    run = store_run(db, perm.run_id)
    if str(run["profile_id"]) != str(policy.baseline_profile_id):
        _fail("pin_mismatch", "профиль запуска не совпадает с baseline политики")
    if run["snapshot_digest"] != policy.snapshot_digest:
        _fail("pin_mismatch", "снимок запуска не совпадает с пином политики")
    if digest(run["versions"]) != versions_digest:
        _fail("pin_mismatch", "версии запуска не совпадают с пином политики")
    if digest(run["bounds"]) != policy.bounds_digest:
        _fail("pin_mismatch", "bounds запуска не совпадают с пином политики")
    if digest(run["metric"]) != policy.metric_digest:
        _fail("pin_mismatch", "metric запуска не совпадает с пином политики")
    tables = {r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    method_row = None
    if "optimizer_run_methods" in tables:
        method_row = db.execute(
            "SELECT digest FROM optimizer_run_methods WHERE run=?", (perm.run_id,)
        ).fetchone()
    if grant.get("method_id") is not None:
        if method_row is None or method_row[0] != policy.methodology_digest:
            _fail("pin_mismatch", "методика запуска не совпадает с пином политики")
    elif policy.methodology_digest or method_row is not None:
        _fail("pin_mismatch", "методика не заявлена грантом, но пин задан")
    if "optimizer_series" in tables and db.execute(
        "SELECT 1 FROM optimizer_series WHERE run=?", (perm.run_id,)
    ).fetchone():
        _fail("run_busy", "серия запуска уже существует")
    if "optimizer_run_attempts" in tables and db.execute(
        "SELECT 1 FROM optimizer_run_attempts WHERE run=?", (perm.run_id,)
    ).fetchone():
        _fail("run_busy", "попытки запуска уже существуют")
    if "dot_research_permissions" in tables and db.execute(
        "SELECT 1 FROM dot_research_permissions WHERE run_id=?", (perm.run_id,)
    ).fetchone():
        _fail("run_busy", "запуск уже выдан другому циклу исследования")


def validate_policy(policy: ResearchPolicy, db, access=None,
                    *, now: float | None = None, require_enabled: bool = True) -> ResearchPolicy:
    """Validate structure and bind to actual Manager state (same DB handle).

    ``access`` is the trusted OptimizerAccess (loaded from
    optimizer-access.json by the operator side); absence of this trusted
    source is a hard failure. Returns a normalised copy.
    """
    now = time.time() if now is None else float(now)
    if type(policy.enabled) is not bool:
        _fail("invalid_policy", "enabled должен быть строго bool")
    if require_enabled and not policy.enabled:
        _fail("disabled", "интеграция исследования отключена")
    if access is None or getattr(access, "config", None) is None:
        _fail("untrusted_grants", "нет доверенного источника грантов (OptimizerAccess не загружен)")
    goal = policy.goal
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 2000 or "\x00" in goal:
        _fail("invalid_goal", "цель исследования обязательна и ограничена по длине")
    if not isinstance(policy.recipient, str) or not _RECIPIENT.fullmatch(policy.recipient):
        _fail("invalid_recipient", "адресат Dot задан неверно")
    for name, value in (("split_id", policy.split_id), ("grant_name", policy.grant_name)):
        if value == "" and name == "grant_name":
            continue  # top-level grant is optional; each permission carries its own
        if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
            _fail("invalid_policy", f"{name}: недопустимый идентификатор")
    # Manager profile ids are integer row ids (grant profile_id likewise).
    bp = policy.baseline_profile_id
    if not ((type(bp) is int and bp >= 1)
            or (isinstance(bp, str) and ID_PATTERN.fullmatch(bp))):
        _fail("invalid_policy", "baseline_profile_id: недопустимый идентификатор")
    for name, value in (("baseline_digest", policy.baseline_digest),
                        ("snapshot_digest", policy.snapshot_digest),
                        ("metric_digest", policy.metric_digest),
                        ("bounds_digest", policy.bounds_digest)):
        if not isinstance(value, str) or not HEX64.fullmatch(value):
            _fail("invalid_pin", f"{name}: требуется sha256-пин")
    if policy.methodology_digest not in ("", None) and not (
        isinstance(policy.methodology_digest, str) and HEX64.fullmatch(policy.methodology_digest)
    ):
        _fail("invalid_pin", "methodology_digest: требуется sha256-пин или пусто")
    if type(policy.deadline_at) not in (int, float) or not math.isfinite(float(policy.deadline_at)):
        _fail("invalid_limits", "требуется конечный срок исследования")
    if float(policy.deadline_at) <= now:
        _fail("invalid_limits", "срок исследования уже истёк")
    try:
        versions = validate_versions(policy.versions)
    except Exception:
        _fail("invalid_pin", "версии входов не прошли проверку контракта")
    limits = _validate_limits(policy.limits)
    if float(policy.deadline_at) - now > limits.max_total_seconds:
        _fail("invalid_limits", "эффективный срок превышает max_total_seconds")

    # --- split must exist, be open (search), snapshot pin must match ---
    if not db.execute("SELECT 1 FROM optimizer_splits WHERE id=?", (policy.split_id,)).fetchone():
        _fail("unknown_split", "поисковый раздел не найден")
    try:
        data.assert_search_open(db, policy.split_id)
        actual_snapshot = data.search_snapshot(db, policy.split_id)
    except data.AccessDenied:
        _fail("closed_data", "поисковый раздел закрыт финальной проверкой")
    except Exception:
        _fail("unknown_split", "поисковый снимок недоступен")
    from .optimizer_contract import snapshot_digest

    if snapshot_digest(actual_snapshot) != policy.snapshot_digest:
        _fail("pin_mismatch", "пин снимка не совпадает с фактическим поисковым снимком")

    # --- baseline profile must exist with the pinned digest ---
    row = db.execute(
        "SELECT digest FROM optimizer_profiles WHERE id=?", (policy.baseline_profile_id,)
    ).fetchone()
    if row is None or row[0] != policy.baseline_digest:
        _fail("pin_mismatch", "базовый профиль не найден или пин профиля не совпадает")

    # --- separate search permissions: unique, consistent, free ---
    permissions = list(policy.permissions or ())
    if not permissions:
        _fail("invalid_permissions", "нужен конечный список поисковых разрешений")
    if len(permissions) > limits.max_series:
        _fail("invalid_permissions", "разрешений больше, чем лимит серий")
    seen_ids: set[str] = set()
    seen_runs: set[str] = set()
    seen_grants: set[str] = set()
    versions_digest = digest(versions)
    for perm in permissions:
        if not ID_PATTERN.fullmatch(perm.permission_id or ""):
            _fail("invalid_permissions", "permission_id: недопустимый идентификатор")
        if perm.permission_id in seen_ids:
            _fail("duplicate_id", "повтор permission_id в списке разрешений")
        seen_ids.add(perm.permission_id)
        if not ID_PATTERN.fullmatch(perm.run_id or ""):
            _fail("invalid_permissions", "run_id: недопустимый идентификатор")
        if perm.run_id in seen_runs:
            _fail("duplicate_id", "повтор run_id в списке разрешений")
        seen_runs.add(perm.run_id)
        if not ID_PATTERN.fullmatch(perm.grant_name or ""):
            _fail("invalid_permissions", "grant_name: недопустимый идентификатор")
        if perm.grant_name in seen_grants:
            _fail("duplicate_id", "один грант не может дать два разрешения (один run на грант)")
        seen_grants.add(perm.grant_name)
        if perm.mode != "reuse_only":
            _fail("invalid_permissions", "пилот допустим только в режиме reuse_only")
        if (perm.split_id != policy.split_id
                or perm.snapshot_digest != policy.snapshot_digest
                or perm.versions_digest != versions_digest):
            _fail("pin_mismatch", "разрешение не совпадает с пинами политики")
        _validate_real_run(db, access, policy, perm, versions_digest)
    if policy.grant_name and policy.grant_name not in seen_grants:
        _fail("pin_mismatch", "верхнеуровневый грант не входит в список разрешений")

    return replace(policy, goal=goal.strip(), versions=versions, limits=limits,
                   permissions=tuple(permissions))
