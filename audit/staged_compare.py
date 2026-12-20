# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.29.0"]
# ///
"""Слепое сравнение итога пилота add-staged-tagging-pilot с внешним эталоном.

Отдельный оценщик задач 4.1–4.2. Порядок работы фиксирован:

1. Предусловие, только чтение Manager API: у каждого кадра изолированного
   Manager есть финальный черновик — событие журнала kind=primary_tag с
   outcome=success и evidence Direct; текущие head/stamp совпадают с
   основаниями, записанными audit/staged_measure.py (полное измерение,
   передача детекторной базы), и манифестом выборки tag.
2. Единственная запись: идемпотентное событие доступа к эталону ДО чтения
   внешнего файла. Идентификатор события детерминирован по номерам финальных
   версий, повторный запуск с теми же финалами запись не дублирует.
3. Далее только чтение: версии по журналу и истории (полный кадр и передача
   базы — задачи staged-pilot-full/handoff, объединение — по checked-версии
   Direct, исправления и финал — по цепочке истории и контрольной точке),
   внешний reference.json, локальный selected_tags.csv.

Эталоны — три независимых набора general тегов из reference.json; ни один
не является предсказанием Manager и с версиями Manager не сверяется:

* current — полный актуальный набор general Danbooru, основной эталон;
* normalized — первоначальная подпись пользователя после алиасов;
* new — последующие добавления сообщества (current минус normalized).

Алиасы (renamed) объединяются со всех кадров и применяются к каждому кадру
ко всем сравниваемым наборам. character и rating исключаются из метрики по
локальному selected_tags.csv; теги вне словаря Huge не отбрасываются. Для
каждого этапа (full, detector, merge, corrected, final) выводятся отдельно
три покрытия по пересечению предсказаний с этими тремя эталонами, суммы по
вхождениям на кадрах, extra (отдельные находки, не ошибки) и дельты по
current относительно предыдущего этапа.

Вход --reference — список объектов:

    {"filename": "01.png", "post": 959816, "original": [...],
     "normalized": [...], "current": [...], "new": [...],
     "renamed": {"старое имя": "новое имя"}}

Запуск на изолированном Manager пилота (пример порта 18769):

    .venv-manager/Scripts/python.exe -B audit/staged_compare.py --port 18769
        --reference <путь>/reference.json
        --selected-tags <локальный selected_tags.csv профиля huge>
        --manager-db <каталог данных Manager>/catalog.sqlite3
        --detectors <путь>/staged-detectors.json
        --report <путь>/staged-pilot-compare.md
        --json <путь>/staged-pilot-compare.json

Отчёты: Markdown по-русски (матрица этапы x эталоны, дельты по current,
extra без статуса ошибки, отнесение пропусков к этапам, источники, явные
ограничения) и JSON с дополнительными данными по кадрам. Коды выхода:
0 — выполнено; 2 — конфликт основания, ничего не записано; 3 — диагноз
(Manager, эталон, словарь); 4 — Manager недоступен. Модели, ключи и сеть не
используются; черновики, рабочие версии, TXT, журнал (кроме единственного
события доступа) и reference.json не изменяются.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Scripts.tag_names import canonical_tag  # noqa: E402

SCRIPT_VERSION = "3"
ACCESS_TASK = "staged-pilot-compare"
ACCESS_EVENT = "staged-pilot-compare-access"
QUESTION_ACCESS = (
    "Доступ оценщика к внешнему эталону reference.json после фиксации "
    "всех четырёх финальных черновиков слепого пилота"
)
EPSILON = 1e-8
STAGE_ORDER = ("full", "detector", "merge", "corrected", "final")
STAGE_TITLES = {
    "full": "полный кадр",
    "detector": "детекторы и вырезки",
    "merge": "объединение",
    "corrected": "исправления",
    "final": "финал",
}
ETALON_ORDER = ("current", "normalized", "new")
ETALON_TITLES = {
    "current": "актуальный набор general Danbooru (основной эталон)",
    "normalized": "первоначальная подпись пользователя после алиасов",
    "new": "добавления сообщества после подписи (current минус normalized)",
}
RETRY_DIRECT = "direct-714db426f56f4799b45de5ca39224d8c"
WRONG_DIRECT = "direct-7e515c6847d54656a178bbc76ad1d2ea"


class Stop(Exception):
    code = 3

    def __init__(self, message):
        super().__init__(message)
        self.message = message


class Conflict(Stop):
    code = 2


class Diagnose(Stop):
    code = 3


class Unreachable(Stop):
    code = 4


def log(message):
    print(message, file=sys.stderr, flush=True)


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=1), flush=True)


class Manager:
    """Тонкий HTTP-клиент изолированного Manager, как у staged_measure."""

    def __init__(self, port, timeout=60.0, transport=None):
        self.origin = f"http://127.0.0.1:{port}"
        self.http = httpx.Client(
            base_url=self.origin + "/api/",
            headers={"Origin": self.origin},
            trust_env=False,
            timeout=timeout,
            transport=transport,
        )

    def call(self, method, path, params=None, body=None):
        try:
            response = self.http.request(method, path, params=params, json=body)
        except httpx.HTTPError as error:
            raise Unreachable(
                f"Manager недоступен на {self.origin}: {error}. "
                "Запустите изолированный Manager (python -m manager --port ...)."
            ) from error
        if response.status_code == 404:
            raise Diagnose("Маршрут отсутствует: обновите Manager из проекта")
        if not response.is_success:
            detail = ""
            try:
                detail = response.json().get("detail", "")
            except ValueError:
                pass
            raise Diagnose(
                f"Manager отклонил {method} {path}: {detail or response.text[:200]}"
            )
        return response.json()

    def get(self, path, **params):
        return self.call("GET", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path, body):
        return self.call("POST", path, body=body)

    def close(self):
        self.http.close()


def key(tag):
    return canonical_tag(tag).casefold()


def plural(count, one, few, many):
    """Число с русской формой существительного: 1 тег, 2 тега, 5 тегов."""
    if count % 10 == 1 and count % 100 != 11:
        return f"{count} {one}"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return f"{count} {few}"
    return f"{count} {many}"


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def write_file(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def pick_int(evidence, prefix):
    for item in evidence or []:
        if item.startswith(prefix):
            try:
                return int(item[len(prefix):])
            except ValueError:
                return None
    return None


def pick_float(evidence, prefix):
    for item in evidence or []:
        if item.startswith(prefix):
            try:
                return float(item[len(prefix):])
            except ValueError:
                return None
    return None


def pick_text(evidence, prefix):
    for item in evidence or []:
        if item.startswith(prefix):
            return item[len(prefix):]
    return None


def parse_basis(evidence):
    for item in evidence or []:
        if item.startswith("basis:head="):
            head, _, stamp = item[len("basis:head="):].partition(",stamp=")
            try:
                return (int(head), int(stamp))
            except ValueError:
                return None
    return None


def collect_attempts(api, **filters):
    """Все попытки журнала по фильтру, с учётом размера страницы 24."""
    items, page = [], 1
    while True:
        data = api.get("attempts", page=page, **filters)
        batch = data["items"]
        items.extend(batch)
        if len(batch) < 24 or len(items) >= data["count"]:
            return items
        page += 1


def latest_attempt(api, **filters):
    items = collect_attempts(api, **filters)
    return items[0] if items else None


def attempt_view(item):
    return {
        "event": item.get("event"),
        "task": item.get("task"),
        "kind": item.get("kind"),
        "run": item.get("run"),
        "image": item.get("image"),
        "version": item.get("version"),
        "outcome": item.get("outcome"),
        "result": item.get("result", ""),
        "subject": item.get("subject"),
        "region": item.get("region"),
        "actions": item.get("actions") or [],
        "duration_ms": item.get("duration_ms"),
        "evidence": item.get("evidence") or [],
        "created": item.get("created"),
        "agent": item.get("agent"),
        "agent_version": item.get("agent_version"),
    }


def selection_basis(api, run, image):
    """head/stamp кадра из манифеста выборки run (событие selection-run)."""
    items = collect_attempts(api, event=f"selection-{run}")
    if not items:
        return None
    for action in items[0].get("actions") or []:
        try:
            entry = json.loads(action)
        except (TypeError, ValueError):
            continue
        if entry.get("image") == image:
            return (entry.get("head"), entry.get("stamp"))
    return None


def merge_without_additions(api, image, version, run, direct, manager_db):
    """Равенство с базой допустимо только при записи 3.4 до Direct."""
    if not manager_db:
        return None
    try:
        with closing(sqlite3.connect(manager_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            started = db.execute("SELECT created FROM runs WHERE id = ?", (direct["run"],)).fetchone()
    except sqlite3.Error as error:
        raise Diagnose(f"кадр {image}: не удалось сверить начало Direct: {error}") from error
    if not started:
        return None
    for item in collect_attempts(api, event=f"stage-3-4-{image}"):
        if (
            run
            and item.get("image") == image
            and item.get("version") == version
            and item.get("run") == run
            and item.get("kind") == "stage_checkpoint"
            and item.get("subject") == "stage-3-4"
            and item.get("outcome") == "success"
            and item.get("created") and direct.get("created")
            and item["created"] < started[0] <= direct["created"]
            and "новых принятых добавлений нет" in item.get("result", "").casefold()
        ):
            return {"event": item["event"], "created": item["created"], "direct_started": started[0]}
    return None


def pilot_corrections(api, image, checked, chain, versions, run, direct, corrections):
    """Сверка двух отклонений фактического прогона по истории и журналу."""
    if image == 1 and (checked, chain[0]) == (29, 41):
        error = latest_attempt(api, event="protocol-direct-v29-mismatch") or {}
        wrong = latest_attempt(api, event=WRONG_DIRECT) or {}
        if (
            corrections != [31, 32, 40]
            or direct["event"] != RETRY_DIRECT
            or (error.get("image"), error.get("run"), error.get("version"))
            != (image, run, 32)
            or error.get("kind") != "protocol_error"
            or error.get("outcome") != "success"
            or not {f"{WRONG_DIRECT}:version=22", f"{RETRY_DIRECT}:version=29:observation=119"}
            <= set(error.get("evidence") or [])
            or (wrong.get("kind"), wrong.get("image"), wrong.get("version"))
            != ("direct", image, 22)
        ):
            raise Diagnose("кадр 1: не подтверждена история разрешённого повтора Direct")
        return [40], {
            "excluded_versions": [31, 32], "protocol_event": error["event"],
            "wrong_direct": wrong["event"],
        }
    if image == 3 and (checked, chain[0]) == (26, 39):
        item = latest_attempt(api, event="stage-3-5-3") or {}
        sibling = versions.get(36, {})
        if (
            corrections or versions[39]["parent"] != checked
            or sibling.get("parent") != checked or sibling.get("scope") != ""
            or (item.get("image"), item.get("run"), item.get("version"))
            != (image, run, checked)
            or item.get("kind") != "stage_checkpoint"
            or item.get("subject") != "stage-3-5"
            or item.get("outcome") != "success"
            or direct["event"] not in (item.get("evidence") or [])
            or "propose_caption:3:36" not in (item.get("actions") or [])
        ):
            raise Diagnose("кадр 3: не подтверждён черновик исправлений 36")
        provenance = api.get("provenance/3", version=36)
        facts = [fact for fact in provenance["facts"] if fact["version"] == 36 and not fact["scope"]]
        if len(facts) != 1 or facts[0]["run"] is not None:
            raise Diagnose("кадр 3: происхождение черновика 36 отличается от записи пилота")
        return [36], {"sibling_correction": 36, "checkpoint": item["event"], "fact": facts[0]["id"]}
    return corrections, {}


def gate_frame(api, image, manager_db=None):
    """Предусловие оценщика по одному кадру, только чтение."""
    data = api.get(f"history/{image}")
    row = data["image"]
    versions = {v["id"]: v for v in data["versions"]}
    if not row["present"]:
        raise Diagnose(f"кадр {image} отсутствует в индексе; обновите скан корня")
    if row["ro"]:
        raise Diagnose(f"кадр {image} подключён только для чтения")
    full = latest_attempt(api, task=f"staged-pilot-full-{image}")
    if not full or full.get("outcome") != "success":
        raise Diagnose(
            f"кадр {image}: нет успешной контрольной точки полного измерения "
            "staged-pilot-full (задача 3.1)"
        )
    hand = latest_attempt(api, task=f"staged-pilot-handoff-{image}")
    if not hand or hand.get("outcome") != "success":
        raise Diagnose(
            f"кадр {image}: нет успешной контрольной точки передачи базы "
            "staged-pilot-handoff (задача 3.2)"
        )
    candidates = []
    for item in collect_attempts(api, kind="primary_tag", image=image, outcome="success"):
        evidence = item.get("evidence") or []
        final_v = pick_int(evidence, "version:")
        checked = pick_int(evidence, "checked:")
        refs = [e for e in evidence if not e.startswith(("version:", "checked:"))]
        if final_v is None or final_v != item.get("version") or checked is None or not refs:
            continue
        direct = None
        for ref in refs:
            found = collect_attempts(api, event=ref)
            if not found:
                continue
            report = found[0]
            if (
                report.get("kind") == "direct"
                and report.get("image") == image
                and report.get("version") == checked
                and not report.get("trial")
                and report.get("outcome") == "success"
            ):
                direct = report
                break
        if direct is not None:
            candidates.append((item, final_v, checked, direct))
    if not candidates:
        raise Diagnose(
            f"кадр {image}: нет success primary_tag с evidence Direct — "
            "финальный черновик не зафиксирован проверкой"
        )
    if len(candidates) > 1:
        raise Diagnose(
            f"кадр {image}: несколько финальных контрольных точек с Direct "
            f"({len(candidates)}); разрешите ветку вручную"
        )
    checkpoint, final_v, checked, direct = candidates[0]
    run = checkpoint.get("run")
    current = (row["head"], row["stamp"])
    bases = {
        "full": parse_basis(full.get("evidence")),
        "handoff": parse_basis(hand.get("evidence")),
        "selection": selection_basis(api, run, image),
    }
    for name, basis in bases.items():
        if basis is not None and basis != current:
            raise Conflict(
                f"кадр {image}: основание {name} зафиксировано как head={basis[0]},"
                f"stamp={basis[1]}, текущее head={current[0]},stamp={current[1]}; "
                "автоматическая запись не выполнялась"
            )
    head_ok = all(basis is not None for basis in bases.values())
    if not head_ok:
        raise Diagnose(f"кадр {image}: не все основания head/stamp зафиксированы")
    chain, cur = [], final_v
    while cur is not None and cur in versions:
        chain.append(cur)
        cur = versions[cur]["parent"]
    hand_v = hand.get("version")
    if checked not in chain[1:]:
        raise Diagnose(
            f"кадр {image}: проверенная Direct версия {checked} не входит в "
            f"цепочку финального черновика {final_v}"
        )
    if hand_v is None or hand_v not in chain:
        raise Diagnose(
            f"кадр {image}: версия передачи базы {hand_v} не входит в цепочку "
            f"финального черновика {final_v}"
        )
    unchanged_merge = (
        merge_without_additions(api, image, checked, run, direct, manager_db)
        if hand_v == checked and hand.get("run") == run
        else None
    )
    if chain.index(hand_v) <= chain.index(checked) and not unchanged_merge:
        raise Diagnose(
            f"кадр {image}: объединение {checked} построено не на детекторной "
            f"ветке {hand_v} или нет подтверждённой точки 3.4 до начала Direct "
            "(для сверки времени нужен --manager-db)"
        )
    final_row = versions.get(final_v)
    if final_row is None or final_row["scope"]:
        raise Diagnose(
            f"кадр {image}: финальная версия {final_v} отсутствует или не "
            "является корневым черновиком"
        )
    if final_v == row["head"]:
        raise Diagnose(
            f"кадр {image}: финальный черновик {final_v} совпадает с рабочей "
            "версией — черновик был активирован"
        )
    corrections = list(reversed(chain[1:chain.index(checked)]))
    corrections, lineage = pilot_corrections(
        api, image, checked, chain, versions, run, direct, corrections
    )
    log(
        f"кадр {image} ({row['path']}): финал {final_v}, Direct "
        f"{direct.get('event')}, head {row['head']} неизменен"
    )
    return {
        "image": image,
        "path": row["path"],
        "head": row["head"],
        "stamp": row["stamp"],
        "has_txt": row["base"] is not None,
        "version_snapshot": [(v["id"], v["kind"], v["parent"]) for v in data["versions"]],
        "head_ok": head_ok,
        "head_basis": {name: (list(basis) if basis else None) for name, basis in bases.items()},
        "full": attempt_view(full),
        "handoff": attempt_view(hand),
        "checkpoint": attempt_view(checkpoint),
        "direct": {
            "event": direct.get("event"),
            "run": direct.get("run"),
            "model": direct.get("agent_version"),
            "outcome": direct.get("outcome"),
            "findings": len(direct.get("findings") or []),
            "created": direct.get("created"),
        },
        "full_version": full.get("version"),
        "handoff_version": hand_v,
        "merge": checked,
        "unchanged_merge": unchanged_merge,
        "corrections": corrections,
        "lineage": lineage,
        "final": final_v,
    }


def access_event_id(finals):
    basis = ",".join(f"{image}={version}" for image, version in sorted(finals.items()))
    digest = sha256_bytes(basis.encode("utf8"))[:12]
    return f"{ACCESS_EVENT}-{digest}"


def ensure_access(api, run, finals, frames_total, heads_ok):
    """Единственная запись оценщика: событие доступа до чтения эталона."""
    event = access_event_id(finals)
    if collect_attempts(api, event=event):
        log(f"событие доступа уже зафиксировано: {event}; запись не повторяется")
        return {"event": event, "posted": False}
    basis = ",".join(f"{image}={version}" for image, version in sorted(finals.items()))
    body = {
        "event": event,
        "task": ACCESS_TASK,
        "kind": "staged_compare",
        "question": QUESTION_ACCESS,
        "subject": "reference-access",
        "run": run,
        "agent": "staged_compare",
        "agent_version": SCRIPT_VERSION,
        "actions": ["gate:success-primary-tag-with-direct", "read:reference.json"],
        "evidence": [
            f"finals:{basis}",
            f"head:unchanged:{heads_ok}/{frames_total}",
            "reference:external",
        ],
        "outcome": "success",
        "result": (
            "Финальные черновики проверены; оценщик регистрирует доступ перед "
            "чтением reference.json"
        ),
    }
    api.post("attempts", body)
    log(f"записано событие доступа до чтения эталона: {event}")
    return {"event": event, "posted": True}


def validate_reference(objects):
    if not isinstance(objects, list) or not objects:
        raise Diagnose("reference.json: ожидается непустой список объектов")
    seen = set()
    for n, obj in enumerate(objects, 1):
        if not isinstance(obj, dict):
            raise Diagnose(f"reference.json, объект {n}: ожидается словарь")
        for field in ("filename", "post", "original", "normalized", "current", "new", "renamed"):
            if field not in obj:
                raise Diagnose(f"reference.json, объект {n}: нет поля {field}")
        if not isinstance(obj["filename"], str) or not obj["filename"].strip():
            raise Diagnose(f"reference.json, объект {n}: filename не строка")
        if not isinstance(obj["post"], int) or isinstance(obj["post"], bool):
            raise Diagnose(f"reference.json, объект {n}: post не целое число")
        for field in ("original", "normalized", "current", "new"):
            value = obj[field]
            if not isinstance(value, list) or not all(
                isinstance(tag, str) and tag.strip() for tag in value
            ):
                raise Diagnose(f"reference.json, объект {n}: {field} — не список тегов")
        renamed = obj["renamed"]
        if not isinstance(renamed, dict) or not all(
            isinstance(old, str) and isinstance(new, str) and old.strip() and new.strip()
            for old, new in renamed.items()
        ):
            raise Diagnose(f"reference.json, объект {n}: renamed не словарь старое->новое")
        if obj["filename"].casefold() in seen:
            raise Diagnose(f"reference.json, объект {n}: повтор filename {obj['filename']}")
        seen.add(obj["filename"].casefold())


def read_reference(path):
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise Diagnose(f"reference.json не читается: {error}") from error
    sha = sha256_bytes(raw)
    try:
        objects = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise Diagnose(f"reference.json не разбирается: {error}") from error
    validate_reference(objects)
    return objects, sha


def parse_selected_tags(path):
    """Категории словаря теггера: 0 general, 4 character, 9 rating."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError as error:
        raise Diagnose(f"selected_tags.csv не читается: {error}") from error
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or not {"name", "category"} <= set(reader.fieldnames):
        raise Diagnose("selected_tags.csv: нужны столбцы name и category")
    vocab = {"general": set(), "character": set(), "rating": set(), "other": set()}
    rows = 0
    for row in reader:
        name = (row.get("name") or "").strip()
        category = (row.get("category") or "").strip()
        if not name:
            continue
        rows += 1
        if category == "0":
            vocab["general"].add(key(name))
        elif category == "4":
            vocab["character"].add(key(name))
        elif category == "9":
            vocab["rating"].add(key(name))
        else:
            vocab["other"].add(key(name))
    if not rows:
        raise Diagnose("selected_tags.csv пуст")
    return vocab


def global_renames(objects):
    """Алиасы объединяются со всех кадров и действуют для любого кадра."""
    renames = {}
    for n, obj in enumerate(objects, 1):
        for old, new in (obj.get("renamed") or {}).items():
            old_key, new_key = key(old), key(new)
            if old_key == new_key:
                continue
            known = renames.setdefault(old_key, new_key)
            if known != new_key:
                raise Diagnose(
                    f"reference.json, объект {n}: алиас {old} -> {new} конфликтует "
                    f"с ранее объявленным {old} -> {known}"
                )
    return renames


class TagSet:
    """Канонические ключи набора тегов; character/rating исключены,
    алиасы применены, теги вне словаря сохраняются."""

    def __init__(self, raw_tags, vocab, renames):
        self.keys = set()
        self.display = {}
        self.excluded_character = []
        self.excluded_rating = []
        self.renamed = []
        self.unclassified = []
        for raw in raw_tags or []:
            name = str(raw).strip()
            if not name:
                continue
            old = key(name)
            new = renames.get(old, old)
            if new != old:
                self.renamed.append((name, new))
            if new in vocab["character"]:
                self.excluded_character.append(name)
                continue
            if new in vocab["rating"]:
                self.excluded_rating.append(name)
                continue
            if new not in vocab["general"]:
                self.unclassified.append(name)
            if new not in self.keys:
                self.keys.add(new)
                self.display[new] = name


def set_view(tagset):
    return {
        "count": len(tagset.keys),
        "keys": sorted(tagset.keys),
        "excluded_character": tagset.excluded_character,
        "excluded_rating": tagset.excluded_rating,
        "renamed": tagset.renamed,
        "unclassified": tagset.unclassified,
    }


def coverage_against(etalons, tagset):
    """Покрытие одного набора предсказаний по каждому из трёх эталонов."""
    result = {}
    for name in ETALON_ORDER:
        etalon = etalons[name]
        covered = etalon.keys & tagset.keys
        extra = tagset.keys - etalon.keys
        result[name] = {
            "covered": sorted(covered),
            "covered_count": len(covered),
            "missed": sorted(etalon.keys - tagset.keys),
            "missed_count": len(etalon.keys - tagset.keys),
            "extra": sorted(extra),
            "extra_count": len(extra),
            "coverage": round(len(covered) / (len(etalon.keys) + EPSILON), 4),
        }
    return result


def recorded_windows(items, regions):
    """Различимые дополнительные вырезки в записях, не число вызовов."""
    detector_boxes = {tuple(region["bbox"]) for region in regions.values()}
    windows = {}
    for item in items:
        for action in item["actions"]:
            match = re.fullmatch(r"view_frame:(?:\d+:)?(?:bbox:)?(\d+,\d+,\d+,\d+)", action)
            if match:
                box = tuple(map(int, match[1].split(",")))
                if box in detector_boxes:
                    continue
                label = match[1]
            else:
                match = re.fullmatch(r"view_frame:(crop-[a-z]+):\d+", action)
                if not match:
                    continue
                label = match[1]
            events = windows.setdefault(label, [])
            if item["event"] not in events:
                events.append(item["event"])
    return windows


def read_frame(api, entry, ref, vocab, renames):
    image = entry["image"]
    states = {
        "full": api.get(f"version/{image}", id=entry["full_version"]),
        "handoff": api.get(f"version/{image}", id=entry["handoff_version"]),
        "merge": api.get(f"version/{image}", id=entry["merge"]),
        "final": api.get(f"version/{image}", id=entry["final"]),
    }
    corr_states = [api.get(f"version/{image}", id=vid) for vid in entry["corrections"]]
    full_set = TagSet(states["full"].get("tags") or [], vocab, renames)
    hand_set = TagSet(states["handoff"].get("tags") or [], vocab, renames)
    regions = states["handoff"].get("regions") or {}
    region_sets = {k: TagSet(r.get("tags") or [], vocab, renames) for k, r in regions.items()}
    regions_set = TagSet(
        [tag for r in regions.values() for tag in (r.get("tags") or [])], vocab, renames
    )
    merge_set = TagSet(states["merge"].get("tags") or [], vocab, renames)
    corrected = TagSet(corr_states[-1].get("tags") or [], vocab, renames) if corr_states else merge_set
    final_set = TagSet(states["final"].get("tags") or [], vocab, renames)
    if entry["lineage"].get("sibling_correction"):
        if set(corr_states[-1]["tags"]) != set(states["final"]["tags"]):
            raise Diagnose(f"кадр {image}: набор исправлений 36 отличается от финала 39")
    etalons = {
        "current": TagSet(ref["current"], vocab, renames),
        "normalized": TagSet(ref["normalized"], vocab, renames),
        "new": TagSet(ref["new"], vocab, renames),
    }
    stage_sets = {
        "full": full_set,
        "detector": hand_set,
        "merge": merge_set,
        "corrected": corrected,
        "final": final_set,
    }
    stage_metrics = {stage: coverage_against(etalons, stage_sets[stage]) for stage in STAGE_ORDER}
    current_keys = etalons["current"].keys
    deltas_current, previous = {}, None
    for stage in STAGE_ORDER:
        covered = stage_sets[stage].keys & current_keys
        if previous is not None:
            deltas_current[stage] = {
                "added": sorted(covered - previous),
                "removed": sorted(previous - covered),
            }
        previous = covered
    full_covered = stage_sets["full"].keys & current_keys
    final_covered = stage_sets["final"].keys & current_keys
    net_current = {
        "added": sorted(final_covered - full_covered),
        "removed": sorted(full_covered - final_covered),
    }
    gains = []
    for tag in net_current["added"]:
        source = next(
            (
                STAGE_TITLES[stage]
                for stage in ("detector", "merge", "corrected", "final")
                if tag in stage_sets[stage].keys
            ),
            "не определён",
        )
        gains.append({"tag": tag, "source": source})
    miss_details = []
    for tag in stage_metrics["final"]["current"]["missed"]:
        found = [STAGE_TITLES[stage] for stage in STAGE_ORDER if tag in stage_sets[stage].keys]
        miss_details.append(
            {
                "tag": tag, "found_in": found, "category": found[-1] if found else "нигде",
                "regions": [name for name, tagset in region_sets.items() if tag in tagset.keys],
            }
        )
    miss_map = {detail["tag"]: detail for detail in miss_details}
    losses = [
        {"tag": tag, "found_in": miss_map[tag]["found_in"]} for tag in net_current["removed"]
    ]
    consistency = {
        "journal_counts_match": {
            "full_tags": pick_int(entry["full"]["evidence"], "tags:")
            == len(states["full"].get("tags") or []),
            "handoff_root_tags": pick_int(entry["handoff"]["evidence"], "root-tags:")
            == len(states["handoff"].get("tags") or []),
            "handoff_regions": pick_int(entry["handoff"]["evidence"], "regions:")
            == len(regions),
        },
    }
    items = collect_attempts(api, image=image)
    by_kind = {}
    for item in items:
        kind = item.get("kind") or "?"
        slot = by_kind.setdefault(kind, {"count": 0, "duration_ms": 0, "events": []})
        slot["count"] += 1
        if item.get("duration_ms"):
            slot["duration_ms"] += item["duration_ms"]
        if len(slot["events"]) < 8:
            slot["events"].append(item.get("event"))
    direct_items = [i for i in items if i.get("kind") == "direct" and not i.get("trial")]
    agent_items = [i for i in items if i.get("run") == entry["checkpoint"]["run"]]
    observations = [
        attempt_view(i) for i in agent_items
        if i.get("kind") in {"observation", "visual_observation"} and i.get("outcome") == "success"
    ]
    research = [
        attempt_view(i) for i in agent_items
        if i.get("kind") in {"research", "term_research", "tag_discovery"}
    ]
    checkpoints = [
        attempt_view(i) for i in agent_items
        if i.get("kind") in {"checkpoint", "stage_checkpoint", "protocol_error", "direct_check"}
    ]
    costs = {
        "by_kind": by_kind,
        "direct": {
            "count": len(direct_items),
            "findings": sum(len(i.get("findings") or []) for i in direct_items),
            "attempts": [attempt_view(i) for i in direct_items],
        },
        "observations": observations,
        "research": research,
        "checkpoints": checkpoints,
        "recorded_windows": recorded_windows(observations + checkpoints, regions),
        "declared_windows": {
            i["event"]: match[1] for i in checkpoints
            if (match := re.search(r"\bокна\s+(\d+\s*/\s*\d+)", i["result"]))
        },
        "durations_ms": {
            "full": entry["full"]["duration_ms"],
            "handoff": entry["handoff"]["duration_ms"],
        },
    }
    display = {}
    ordered = (
        final_set, corrected, merge_set, regions_set, hand_set, full_set,
        etalons["new"], etalons["normalized"], etalons["current"],
    )
    for tagset in ordered:
        display.update(tagset.display)
    renamed_applied = sorted({pair for tagset in ordered for pair in tagset.renamed})
    full_evidence = entry["full"]["evidence"]
    hand_evidence = entry["handoff"]["evidence"]
    return {
        "image": image,
        "filename": ref["filename"],
        "post": ref["post"],
        "path": entry["path"],
        "versions": {
            "head": entry["head"],
            "full": entry["full_version"],
            "handoff": entry["handoff_version"],
            "merge": entry["merge"],
            "corrections": entry["corrections"],
            "final": entry["final"],
        },
        "journal": {
            "full_event": entry["full"]["event"],
            "handoff_event": entry["handoff"]["event"],
            "checkpoint_event": entry["checkpoint"]["event"],
            "direct_event": entry["direct"]["event"],
            "run_tag": entry["checkpoint"]["run"],
            "run_direct": entry["direct"]["run"],
            "unchanged_merge": entry["unchanged_merge"],
        },
        "lineage": entry["lineage"],
        "measurement": {
            "profile": pick_text(full_evidence, "profile:"),
            "general": pick_float(full_evidence, "general:"),
            "character": pick_float(full_evidence, "character:"),
            "job": pick_text(full_evidence, "job:"),
            "imports": [e for e in hand_evidence if e.startswith("import:")],
            "root_tags_source": pick_text(hand_evidence, "root-tags-source:"),
            "detector_sources": pick_text(hand_evidence, "detector-sources:"),
            "no_detector_regions": any(
                e.startswith("limitation:no-detector-regions") for e in hand_evidence
            ),
        },
        "reference_original": ref["original"],
        "corrected_has_drafts": bool(entry["corrections"]),
        "display": display,
        "renamed_applied": renamed_applied,
        "sets": {
            "etalons": {name: set_view(etalons[name]) for name in ETALON_ORDER},
            "stages": {stage: set_view(stage_sets[stage]) for stage in STAGE_ORDER},
        },
        "stage_metrics": stage_metrics,
        "deltas_current": deltas_current,
        "tag_deltas": {
            stage: {
                "added": sorted(stage_sets[stage].keys - stage_sets[previous_stage].keys),
                "removed": sorted(stage_sets[previous_stage].keys - stage_sets[stage].keys),
            }
            for previous_stage, stage in zip(STAGE_ORDER, STAGE_ORDER[1:])
        },
        "net_current": net_current,
        "gains": gains,
        "losses": losses,
        "miss_details": miss_details,
        "detector": {
            "root_added": sorted(hand_set.keys - full_set.keys),
            "root_dropped": sorted(full_set.keys - hand_set.keys),
            "regions_total": len(regions),
            "regions_with_tags": sum(1 for s in region_sets.values() if s.keys),
            "region_only": sorted(regions_set.keys - hand_set.keys),
        },
        "consistency": consistency,
        "costs": costs,
    }


def aggregate(frames):
    etalon_totals = {name: 0 for name in ETALON_ORDER}
    stage_totals = {
        stage: {name: {"covered": 0, "extra": 0} for name in ETALON_ORDER}
        for stage in STAGE_ORDER
    }
    deltas = {stage: {"added": 0, "removed": 0} for stage in STAGE_ORDER[1:]}
    net = {"added": 0, "removed": 0}
    per_tag = {name: {} for name in ("gains", "losses", "final_missed_current", "extra_final_current")}
    categories = {}
    for frame in frames:
        for name in ETALON_ORDER:
            etalon_totals[name] += frame["sets"]["etalons"][name]["count"]
        for stage in STAGE_ORDER:
            for name in ETALON_ORDER:
                cell = frame["stage_metrics"][stage][name]
                stage_totals[stage][name]["covered"] += cell["covered_count"]
                stage_totals[stage][name]["extra"] += cell["extra_count"]
        for stage, delta in frame["deltas_current"].items():
            deltas[stage]["added"] += len(delta["added"])
            deltas[stage]["removed"] += len(delta["removed"])
        net["added"] += len(frame["net_current"]["added"])
        net["removed"] += len(frame["net_current"]["removed"])
        grouped = (
            ("gains", [g["tag"] for g in frame["gains"]]),
            ("losses", [l["tag"] for l in frame["losses"]]),
            ("final_missed_current", frame["stage_metrics"]["final"]["current"]["missed"]),
            ("extra_final_current", frame["stage_metrics"]["final"]["current"]["extra"]),
        )
        for name, tags in grouped:
            for tag in tags:
                per_tag[name].setdefault(tag, []).append(frame["image"])
        for detail in frame["miss_details"]:
            categories[detail["category"]] = categories.get(detail["category"], 0) + 1
    for stage in STAGE_ORDER:
        for name in ETALON_ORDER:
            cell = stage_totals[stage][name]
            cell["coverage"] = round(
                cell["covered"] / (etalon_totals[name] + EPSILON), 4
            )
    return {
        "frames_compared": len(frames),
        "etalons": etalon_totals,
        "stages": stage_totals,
        "deltas_current": deltas,
        "net_final_vs_full": net,
        "per_tag": {
            name: {tag: sorted(images) for tag, images in sorted(tags.items())}
            for name, tags in per_tag.items()
        },
        "miss_categories": dict(sorted(categories.items())),
    }


def integrity_check(api, entries, reference_path, ref_sha, attempts_before, posted, finals):
    frames_ok = []
    for image, entry in sorted(entries.items()):
        data = api.get(f"history/{image}")
        row = data["image"]
        snapshot = [(v["id"], v["kind"], v["parent"]) for v in data["versions"]]
        frames_ok.append(
            (row["head"], row["stamp"]) == (entry["head"], entry["stamp"])
            and snapshot == entry["version_snapshot"]
        )
    journal_after = collect_attempts(api)
    access = access_event_id(finals)
    comparison = [item for item in journal_after if not posted or item["event"] != access]
    return {
        "frames_unchanged": all(frames_ok),
        "journal_unchanged": comparison == attempts_before,
        "journal_before": len(attempts_before),
        "journal_after": len(journal_after),
        "reference_unchanged": sha256_file(reference_path) == ref_sha,
        "access_event_unique": sum(item["event"] == access for item in journal_after) == 1,
    }


def detector_costs(path, api, entries):
    """Сверить замеры графа с идентификаторами штатного импорта."""
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        if data["status"] != "complete" or data["route"]["manager"] != api.origin:
            raise ValueError("измерение не завершено или относится к другому Manager")
        costs = {}
        for frame in data["frames"]:
            image = frame["image"]
            entry = entries[image]
            runs = frame["runs"]
            if (
                image in costs or frame["frame"] != Path(entry["path"]).name
                or {f"import:{r['manager_version']}" for r in runs}
                != {e for e in entry["handoff"]["evidence"] if e.startswith("import:")}
                or any(r["state"] != "imported" for r in runs)
            ):
                raise ValueError(f"кадр {image}: запуски не совпадают с импортом из журнала")
            costs[image] = [
                {key: run[key] for key in ("detector", "manager_version", "duration_s", "prompt_id", "regions")}
                for run in runs
            ]
        if costs.keys() != entries.keys():
            raise ValueError("отсутствуют замеры по части кадров")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Diagnose(f"{path}: {error}") from error
    return costs, {"path": str(path), "sha256": sha256_bytes(raw), "route": data["route_signature"]}


def build_limitations(report):
    items = [
        "Статус исследовательский: сравнение выполнено на четырёх кадрах; статистической значимости нет, отчёт не заявляет общих выводов о схеме и не активирует методики.",
        "Три эталона взяты из reference.json: current — полный актуальный набор general Danbooru (основной), normalized — первоначальная подпись пользователя после алиасов, new — последующие добавления сообщества (current минус normalized). Ни одно из этих полей не является предсказанием Manager и с версиями Manager не сверяется.",
        "Алиасы (renamed) объединены со всех кадров reference.json и применены к каждому кадру ко всем сравниваемым наборам.",
        "character и rating исключены из метрики по локальному selected_tags.csv; теги вне словаря Huge не отбрасываются: эталонные и предсказанные остаются в метрике и перечислены в данных по кадрам.",
        "Эталон не исчерпывающий и подпись не обязана покрывать всё: теги вне эталона перечислены отдельными находками и не считаются ошибками; FP не вычисляется (пилотное отклонение от общего правила спецификации regional-tag-optimization).",
        "Метрика построена на версиях Manager (полный кадр и передача базы — по журналу staged_measure, детекторный этап — корневые теги детекторной ветки, объединение — по checked-версии Direct, исправления и финал — по истории и контрольным точкам с указанными отклонениями). Разница веток включает весь маршрут обработки и не изолирует влияние YOLO.",
        "Машинные замеры времени отделены от заявлений агентов. Действия в журнале — записи исполнителей, без независимой телеметрии вызовов просмотра; повторные упоминания не доказывают новые вызовы.",
        "Оценщик выполнил единственную запись — идемпотентное событие доступа до чтения эталона, — дальше выполнялось только чтение; черновики, рабочие версии, TXT и reference.json не изменялись.",
        "Доли покрытия считаются с эпсилоном 1e-8 в знаменателе; фиксация значения эпсилона остаётся за отдельным change и этим отчётом не утверждается.",
    ]
    empty_new = [
        f["filename"] for f in report["frames"] if f["sets"]["etalons"]["new"]["count"] == 0
    ]
    if empty_new:
        items.append(
            "Пустой третий эталон new (добавлений сообщества нет) у кадров: "
            + ", ".join(empty_new)
            + "; покрытие по нему равно нулю по определению."
        )
    return items


def build_markdown(report):
    lines = []
    add = lines.append
    frames = report["frames"]
    totals = report["totals"]
    gate = report["gate"]

    def names(frame, keys):
        return ", ".join(frame["display"].get(k, k) for k in keys) or "—"

    def delta_cell(frame, stage):
        if stage not in frame["deltas_current"]:
            return "—"
        delta = frame["deltas_current"][stage]
        if not delta["added"] and not delta["removed"]:
            return "—"
        parts = []
        if delta["added"]:
            parts.append(f"+{names(frame, delta['added'])}")
        if delta["removed"]:
            parts.append(f"−{names(frame, delta['removed'])}")
        return " / ".join(parts)

    def tag_frames(name):
        parts = []
        for tag, images in totals["per_tag"][name].items():
            frame = next(f for f in frames if f["image"] in images)
            parts.append(f"{names(frame, [tag])} ({', '.join(map(str, images))})")
        return "; ".join(parts) or "нет"

    add("# Слепое сравнение пилота add-staged-tagging-pilot (задачи 4.1–4.2)")
    add("")
    add(
        f"Сформировано {report['generated']} · {report['script']} · "
        f"Manager {report['manager']['origin']}."
    )
    add(
        "Статус исследовательский: четыре кадра не дают статистической значимости; "
        "общих выводов о схеме отчёт не делает, методики и профили не активирует."
    )
    add("")
    add("## Предусловия и доступ к эталону")
    add("")
    total_frames = len(gate)
    heads = sum(1 for v in gate.values() if v["head_ok"])
    add(
        f"- Финальные черновики: {total_frames} из {total_frames} кадров закрыты событием "
        "success primary_tag с evidence Direct ("
        + ", ".join(str(v["checkpoint"]) for v in gate.values())
        + "); финальные версии не активированы."
    )
    add(
        f"- Неизменность head: {heads}/{total_frames} — текущие head/stamp совпадают с "
        "основаниями журнала staged_measure (полное измерение, передача базы) и "
        "манифеста выборки."
    )
    access = report["access"]
    if access["posted"]:
        add(
            f"- Событие доступа `{access['event']}` записано в журнал ДО чтения "
            "reference.json; после события выполнялось только чтение."
        )
    else:
        add(
            f"- Событие доступа `{access['event']}` уже было зафиксировано "
            "(идемпотентность); новая запись не выполнялась, далее только чтение."
        )
    integrity = report["integrity"]
    add(
        "- Контроль после сравнения: версии кадров и head "
        + ("не изменены" if integrity["frames_unchanged"] else "ИЗМЕНЕНЫ")
        + "; журнал "
        + (
            "не изменён кроме единственного события доступа"
            if integrity["journal_unchanged"]
            else "ИЗМЕНЁН сверх события доступа"
        )
        + "; reference.json "
        + ("не изменён" if integrity["reference_unchanged"] else "ИЗМЕНЁН при сравнении")
        + "."
    )
    with_txt = [name for name, v in gate.items() if v["has_txt"]]
    add(
        "- TXT/рабочие версии: активаций нет; TXT "
        + ("отсутствует у всех кадров" if not with_txt else "есть у кадров: " + ", ".join(with_txt))
        + "."
    )
    add("")
    add("## Источники")
    add("")
    src = report["sources"]
    add(
        f"- Эталон `{src['reference']['path']}` — "
        + plural(src["reference"]["objects"], "объект", "объекта", "объектов")
        + f", sha256 `{src['reference']['sha256']}`."
    )
    add(
        "- Три эталона general (не предсказания Manager): current — "
        + ETALON_TITLES["current"] + "; normalized — " + ETALON_TITLES["normalized"]
        + "; new — " + ETALON_TITLES["new"] + "."
    )
    add(
        "- Поле original сохранено в данных JSON без изменений; в метрике участвуют "
        "current, normalized и new."
    )
    st = src["selected_tags"]
    add(
        f"- Словарь категорий `{st['path']}` — sha256 `{st['sha256']}`, имён: "
        f"general {st['general']}, character {st['character']}, rating {st['rating']}; "
        "теги вне словаря не отбрасываются."
    )
    renamed_all = [f"{old} → {new}" for old, new in src["aliases"].items()]
    add(
        "- Алиасы объединены со всех кадров и применены к каждому кадру: "
        + (", ".join(renamed_all) if renamed_all else "нет")
        + "."
    )
    if renamed_all and not any(f["renamed_applied"] for f in frames):
        add("  Старых имён в сравниваемых наборах не оказалось.")
    if frames:
        measure = frames[0]["measurement"]
        add(
            f"- Измерения полного кадра из журнала: профиль {measure['profile'] or '—'}, "
            f"пороги general {measure['general']} / character {measure['character']}."
        )
    add("")
    add(
        "| Кадр | post | head | полный кадр | передача базы | объединение | "
        "исправления | финал | Direct |"
    )
    add("|---|---|---|---|---|---|---|---|---|")
    for f in frames:
        v = f["versions"]
        add(
            f"| {f['filename']} (id {f['image']}) | {f['post']} | {v['head']} | {v['full']} | "
            f"{v['handoff']} | {v['merge']} | "
            + (", ".join(map(str, v["corrections"])) if v["corrections"] else "—")
            + f" | {v['final']} | {f['journal']['direct_event']} |"
        )
    add("")
    for f in frames:
        image, lineage = f["image"], f["lineage"]
        unchanged_merge = f["journal"]["unchanged_merge"]
        if unchanged_merge:
            add(
                f"- Кадр {image}: объединение переиспользовало №{f['versions']['merge']}; "
                f"`{unchanged_merge['event']}` ({unchanged_merge['created']} UTC) фиксирует отсутствие "
                f"принятых добавлений до запуска Direct ({unchanged_merge['direct_started']} UTC, "
                "сверено по записи run в каталоге Manager)."
            )
        if lineage.get("excluded_versions"):
            add(
                f"- Кадр {image}: фактическая история 29 → 31 → 32 → 40 → 41; "
                f"для оценки 29 → 40 → 41. №31/32 исключены по `{lineage['protocol_event']}`: "
                f"первый Direct `{lineage['wrong_direct']}` был по №22, "
                "пользователь разрешил один повтор по №29. Оба прохода учтены в затратах."
            )
        if lineage.get("sibling_correction"):
            add(
                f"- Кадр {image}: №36 (`{lineage['checkpoint']}`) и финал №39 — отдельные "
                f"дочерние версии №26. У №36 нет run (факт {lineage['fact']}), поэтому "
                "цепочка происхождения неполна. Корневые наборы №36 и №39 совпадают; "
                "изменения состава от №26 отнесены к исправлениям Direct, "
                "изменений состава при нормализации нет."
            )
    add("")
    add("## Покрытие трёх эталонов по этапам (вхождения на кадрах)")
    add("")
    add(
        "Строки — этапы ветки пилота (предсказания Manager), столбцы — эталоны. "
        "extra — предсказания вне эталона, отдельные находки, не ошибки. "
        "Δ по current — изменение покрытия основного эталона относительно "
        "предыдущего этапа. Доли считаются как covered/(total+1e-8)."
    )
    for f in frames:
        etalons = f["sets"]["etalons"]
        add("")
        add(
            f"### {f['filename']} (post {f['post']}) — эталоны: current "
            f"{etalons['current']['count']}, normalized {etalons['normalized']['count']}, "
            f"new {etalons['new']['count']}"
        )
        add("")
        add("| Этап | current | normalized | new | extra (current) | Δ по current |")
        add("|---|---|---|---|---|---|")
        for stage in STAGE_ORDER:
            m = f["stage_metrics"][stage]
            add(
                f"| {STAGE_TITLES[stage]} | {m['current']['covered_count']} "
                f"({m['current']['coverage']}) | {m['normalized']['covered_count']} "
                f"({m['normalized']['coverage']}) | {m['new']['covered_count']} "
                f"({m['new']['coverage']}) | {names(f, m['current']['extra'])} | "
                f"{delta_cell(f, stage)} |"
            )
        if not f["corrected_has_drafts"]:
            add("")
            add(
                "- Исправления Direct: отдельный черновик не создавался (принятых "
                "замечаний нет) — этап равен объединению."
            )
    add("")
    add("### Итого по вхождениям на кадрах")
    add("")
    add("| Этап | current | normalized | new | extra (current) | Δ по current |")
    add("|---|---|---|---|---|---|")
    for stage in STAGE_ORDER:
        cells = totals["stages"][stage]
        delta = (
            totals["deltas_current"].get(stage)
            if stage != "full"
            else None
        )
        delta_text = (
            "—"
            if delta is None
            else f"+{delta['added']} / −{delta['removed']}"
        )
        add(
            f"| {STAGE_TITLES[stage]} | {cells['current']['covered']} "
            f"({cells['current']['coverage']}) | {cells['normalized']['covered']} "
            f"({cells['normalized']['coverage']}) | {cells['new']['covered']} "
            f"({cells['new']['coverage']}) | {cells['current']['extra']} | {delta_text} |"
        )
    add(
        f"| **Эталоны (вхождений)** | **{totals['etalons']['current']}** | "
        f"**{totals['etalons']['normalized']}** | **{totals['etalons']['new']}** | | |"
    )
    net = totals["net_final_vs_full"]
    add("")
    add(
        "Итог финала относительно полного кадра по current: +"
        + plural(net["added"], "вхождение", "вхождения", "вхождений")
        + " / −"
        + plural(net["removed"], "вхождение", "вхождения", "вхождений")
        + "."
    )
    extra_line = "; ".join(
        f"{STAGE_TITLES[stage]} — current {totals['stages'][stage]['current']['extra']}, "
        f"normalized {totals['stages'][stage]['normalized']['extra']}, "
        f"new {totals['stages'][stage]['new']['extra']}"
        for stage in STAGE_ORDER
    )
    add("")
    add(f"- extra по этапам (вхождения): {extra_line}. Полные списки — в JSON.")
    add("")
    add("## Приращения и потери по current (финал относительно полного кадра)")
    add("")
    gains = [
        f"{names(f, [g['tag']])} (кадр {f['image']} · источник: {g['source']})"
        for f in frames
        for g in f["gains"]
    ]
    add(
        "- Приращения — "
        + plural(net["added"], "вхождение", "вхождения", "вхождений")
        + ": " + ("; ".join(gains) or "нет") + "."
    )
    losses = [
        f"{names(f, [l['tag']])} (кадр {f['image']} · был в: "
        + (", ".join(l["found_in"]) if l["found_in"] else "—")
        + ")"
        for f in frames
        for l in f["losses"]
    ]
    add(
        "- Потери — "
        + plural(net["removed"], "вхождение", "вхождения", "вхождений")
        + ": " + ("; ".join(losses) or "нет") + "."
    )
    add("")
    add("## Пропуски эталона current в финале и их отнесение к этапам")
    add("")
    add("| Тег | Кадр | Найден в | Вывод |")
    add("|---|---|---|---|")
    for frame in frames:
        for detail in frame["miss_details"]:
            found = detail["found_in"]
            sources = found + (["детекторные вырезки"] if detail["regions"] else [])
            verdict = "не дошёл до финального корня" if sources else "нет в сравниваемых наборах"
            add(
                f"| {names(frame, [detail['tag']])} | {frame['image']} | "
                f"{', '.join(sources) or '—'} | {verdict} |"
            )
    add("")
    add("## Теги вне эталонов (находки, не ошибки)")
    add("")
    add(f"- В current по финалу: {tag_frames('extra_final_current')}.")
    for name in ("normalized", "new"):
        parts = []
        for f in frames:
            extra = f["stage_metrics"]["final"][name]["extra"]
            if extra:
                parts.append(f"{f['filename']}: {names(f, extra)}")
        add(f"- В {name} по финалу: " + ("; ".join(parts) or "нет") + ".")
    add("")
    add("## Полный кадр и детекторная ветка (раздельно)")
    for f in frames:
        add("")
        add(f"### {f['filename']} (post {f['post']})")
        cur = f["sets"]["stages"]["full"]
        note = ""
        if cur["excluded_character"]:
            note += "; исключены character: " + ", ".join(cur["excluded_character"])
        if cur["excluded_rating"]:
            note += "; исключены rating: " + ", ".join(cur["excluded_rating"])
        if cur["unclassified"]:
            note += "; вне словаря Huge (сохранены): " + ", ".join(cur["unclassified"])
        add(
            "- Полный кадр: "
            + plural(cur["count"], "тег", "тега", "тегов") + " в метрике" + note + "."
        )
        det = f["detector"]
        if f["measurement"]["no_detector_regions"]:
            add(
                "- Детекторная ветка: детекций нет (ограничение зафиксировано журналом), "
                "корень равен версии полного кадра."
            )
        else:
            root_parts = []
            if det["root_added"]:
                root_parts.append(f"+{names(f, det['root_added'])}")
            if det["root_dropped"]:
                root_parts.append(f"−{names(f, det['root_dropped'])}")
            add(
                "- Детекторная ветка: корень "
                + plural(
                    f["sets"]["stages"]["detector"]["count"], "тег", "тега", "тегов"
                )
                + f", регионов {det['regions_total']} (с тегами {det['regions_with_tags']})"
                + ("; относительно полного кадра " + " / ".join(root_parts) if root_parts
                   else "; состав корня совпадает с полным кадром")
                + f"; только в вырезках: {names(f, det['region_only'])}."
            )
    add("")
    add("## Агентные этапы по журналу и составу версий")
    add("")
    for f in frames:
        c = f["costs"]
        observations = ", ".join(
            f"`{i['event']}` ({i['subject']}; {i['region'] or 'корень'})"
            for i in reversed(c["observations"])
        )
        add(f"- {f['filename']}, осмотр: {observations or 'записей нет'}. Сам осмотр не сохраняет новый набор тегов.")
        for stage in ("merge", "corrected", "final"):
            delta = f["tag_deltas"][stage]
            changes = [
                f"{symbol}{names(f, delta[key])}"
                for key, symbol in (("added", "+"), ("removed", "−"))
                if delta[key]
            ]
            add(f"  - {STAGE_TITLES[stage]}: " + ("; ".join(changes) or "состав не изменился") + ".")
        sources = ", ".join(f"`{i['event']}`" for i in c["research"])
        if sources:
            add(f"  - Записи исследований терминов: {sources}.")
    add("")
    add("## Затраты и времена")
    add("")
    add(
        "| Кадр | Direct (записи) | замечания всех Direct | наблюдения (записи) | "
        "исследования (записи) | разные вырезки в записях | полный кадр, с | person / face, с | передача, с |"
    )
    add("|---|---|---|---|---|---|---|---|---|")
    for f in frames:
        c = f["costs"]
        d = c["direct"]
        runs = " / ".join(
            f"{r['detector']} {r['duration_s']:.1f}" for r in c["detector_runs"]
        ) or "—"
        times = [
            "—" if c["durations_ms"][key] is None else f"{c['durations_ms'][key] / 1000:.1f}"
            for key in ("full", "handoff")
        ]
        add(
            f"| {f['filename']} | {d['count']} | {d['findings']} | "
            f"{len(c['observations'])} | {len(c['research'])} | {len(c['recorded_windows'])} | "
            f"{times[0]} | {runs} | {times[1]} |"
        )
    add("")
    add(
        "Полный кадр и передача базы — машинные `duration_ms` из `staged_measure`; "
        "person/face — длительности полных прогонов графа, включая тегирование, "
        "а не изолированное время YOLO. Счётчики Direct — отдельные записи `direct`. "
        "Число вырезок — различимые координаты или именованные окна в действиях журнала "
        "осмотра и проверки, за вычетом базовых регионов. Это не счётчик вызовов MCP."
    )
    if report["sources"]["detectors"]:
        detector = report["sources"]["detectors"]
        add(f"Источник замеров графа: `{detector['path']}`, SHA-256 `{detector['sha256']}`; "
            "версии импорта сверены с журналом.")
    add("")
    add("Заявления агентов об окнах (отдельно от вырезок, различимых в записях):")
    for f in frames:
        declarations = f["costs"]["declared_windows"]
        if declarations:
            add(f"- {f['filename']}: " + "; ".join(
                f"`{event}` — {count}" for event, count in reversed(list(declarations.items()))
            ) + ".")
    add(
        "Записанные агентами `duration_ms` (включая нули и пересекающиеся отчёты этапов) "
        "сохранены с источниками в JSON как заявления. Проверяемого суммарного времени "
        "агентной ветки и Direct нет; разница дат событий не является временем выполнения."
    )
    add("")
    add("## Явные ограничения")
    add("")
    for n, item in enumerate(report["limitations"], 1):
        add(f"{n}. {item}")
    add("")
    return "\n".join(lines)


def compare(api, args):
    frames_rows, page = [], 1
    while True:
        data = api.get("images", page=page)
        frames_rows += data["items"]
        if len(data["items"]) < 48 or len(frames_rows) >= data["count"]:
            break
        page += 1
    if len(frames_rows) != 4:
        raise Diagnose(f"в Manager кадров {len(frames_rows)}; для доступа к эталону нужны ровно 4")
    by_name = {}
    for row in frames_rows:
        by_name.setdefault(Path(row["path"]).name.casefold(), []).append(row)
    entries = {row["id"]: gate_frame(api, row["id"], args.manager_db) for row in frames_rows}
    if set(by_name) != {f"{index:02}.png" for index in range(1, 5)}:
        raise Diagnose("для доступа к эталону нужны кадры 01.png–04.png")
    measured, detectors = (
        detector_costs(args.detectors, api, entries) if args.detectors else ({}, None)
    )
    attempts_before = collect_attempts(api)
    finals = {image: entry["final"] for image, entry in entries.items()}
    heads_ok = sum(1 for entry in entries.values() if entry["head_ok"])
    first = min(entries)
    access = ensure_access(
        api, entries[first]["full"]["run"], finals, len(entries), heads_ok
    )
    objects, ref_sha = read_reference(args.reference)
    vocab = parse_selected_tags(args.selected_tags)
    renames = global_renames(objects)
    if renames:
        log("алиасы объединены со всех кадров: " + ", ".join(f"{k} -> {v}" for k, v in sorted(renames.items())))
    refs = {}
    for n, obj in enumerate(objects, 1):
        matches = by_name.get(Path(obj["filename"]).name.casefold()) or []
        if len(matches) != 1:
            raise Diagnose(
                f"объект {n} ({obj['filename']}): кадров с таким именем {len(matches)}"
            )
        refs[matches[0]["id"]] = obj
    missing = [
        entry["path"] for entry in entries.values() if entry["image"] not in refs
    ]
    if missing:
        raise Diagnose(f"в эталоне нет кадров: {', '.join(missing)}")
    frames = []
    for image, entry in sorted(entries.items()):
        obj = refs.get(image)
        if obj is None:
            continue
        frame = read_frame(api, entry, obj, vocab, renames)
        frame["costs"]["detector_runs"] = measured.get(image, [])
        frames.append(frame)
    totals = aggregate(frames)
    integrity = integrity_check(
        api, entries, args.reference, ref_sha, attempts_before, access["posted"], finals
    )
    if not all(integrity[key] for key in (
        "frames_unchanged", "journal_unchanged", "reference_unchanged", "access_event_unique",
    )):
        raise Conflict(f"сверка неизменности после чтения не пройдена: {integrity}")
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "manager": {"origin": api.origin, "port": args.port},
        "script": f"staged_compare v{SCRIPT_VERSION}",
        "access": access | {"task": ACCESS_TASK},
        "sources": {
            "reference": {
                "path": str(args.reference),
                "sha256": ref_sha,
                "objects": len(objects),
            },
            "selected_tags": {
                "path": str(args.selected_tags),
                "sha256": sha256_file(args.selected_tags),
                "general": len(vocab["general"]),
                "character": len(vocab["character"]),
                "rating": len(vocab["rating"]),
            },
            "aliases": {old: new for old, new in sorted(renames.items())},
            "detectors": detectors,
        },
        "gate": {
            str(image): {
                "final": e["final"],
                "merge": e["merge"],
                "corrections": e["corrections"],
                "head": e["head"],
                "head_ok": e["head_ok"],
                "head_basis": e["head_basis"],
                "has_txt": e["has_txt"],
                "checkpoint": e["checkpoint"]["event"],
                "direct": e["direct"]["event"],
            }
            for image, e in sorted(entries.items())
        },
        "frames": frames,
        "totals": totals,
        "integrity": integrity,
    }
    report["limitations"] = build_limitations(report)
    write_file(args.report, build_markdown(report))
    write_file(args.json, json.dumps(report, ensure_ascii=False, indent=1))
    log(f"отчёт: {args.report}; данные по кадрам: {args.json}")
    emit(
        {
            "command": "compare",
            "status": "done",
            "access": access,
            "frames_compared": totals["frames_compared"],
            "totals": totals,
            "integrity": integrity,
            "outputs": {"report": str(args.report), "json": str(args.json)},
        }
    )
    return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=int(os.getenv("WDV3_MANAGER_PORT", "8765")))
    parser.add_argument("--reference", type=Path, required=True, help="внешний reference.json")
    parser.add_argument(
        "--selected-tags", type=Path, required=True, help="локальный selected_tags.csv"
    )
    parser.add_argument("--report", type=Path, default=Path("staged-pilot-compare.md"))
    parser.add_argument("--json", type=Path, default=Path("staged-pilot-compare.json"))
    parser.add_argument("--detectors", type=Path, help="машинный отчёт staged-detectors.json")
    parser.add_argument("--manager-db", type=Path, help="каталог SQLite Manager для сверки начала Direct (только чтение)")
    return parser.parse_args(argv)


def main(argv=None, transport=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    for path in (args.reference, args.selected_tags):
        if not path.is_file():
            print(f"файл не найден: {path}", file=sys.stderr)
            return 3
    inputs = {
        path.resolve()
        for path in (args.reference, args.selected_tags, args.detectors, args.manager_db) if path
    }
    outputs = {args.report.resolve(), args.json.resolve()}
    if len(outputs) != 2 or inputs & outputs:
        print("выходные файлы должны различаться и не заменять входные", file=sys.stderr)
        return 3
    api = Manager(args.port, transport=transport)
    try:
        return compare(api, args)
    except Stop as stop:
        print(stop.message, file=sys.stderr)
        return stop.code
    finally:
        api.close()


if __name__ == "__main__":
    sys.exit(main())
