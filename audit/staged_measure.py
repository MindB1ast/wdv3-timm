# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.29.0"]
# ///
"""Пилотные команды change add-staged-tagging-pilot для изолированного WDV3 Manager.

Клиент поверх существующих маршрутов Manager/MCP (stdio-адаптер wdv3_mcp.py вызывает
те же маршруты). Production API не изменяется, новый оркестратор не вводится: каждая
команда — отдельный короткий процесс, все результаты живут в Manager (версии, журнал,
job-файлы), файл состояния — только кэш идентификаторов run.

Предусловия (готовят другие задачи change): Manager запущен на изолированном порту,
кадры Blind зарегистрированы как перезаписываемый корень (POST /api/roots ro=false),
соответствие кадров зафиксировано журналом хешей (2.2), пилотная ревизия методики
стадии tag назначена (2.4), профиль huge готов (1.1, GET /api/region-wd отдаёт
{model, ready, missing}; готовность проверяется по ready, отсутствие файлов —
по missing без сетевой загрузки).

Команды оператора на изолированном Manager (пример порта 18769):

  1. Полное кадровое измерение, один отдельный run на все кадры (задача 3.1):
       python audit/staged_measure.py --port 18769 full --images 1,2,3,4
     Область всего кадра -> региональный WD (profile huge, general 0.35,
     character по умолчанию) -> неактивный черновик результата и контрольная
     точка журнала с моделью, порогами, job id и основанием. История job хранит
     полный repo id профиля (animetimm/convnextv2_huge.dbv4-full); переиспользование
     сверяет и его, и пороги — подмена профиля или порогов не допускается.
     Повторный запуск переиспользует сохранённый результат без пересчёта; после
     обрыва в любой точке тот же запуск продолжается с места обрыва без дублей
     черновиков, job и записей журнала.

  2. Передача детекторной базы после штатного импорта (задача 3.2), отдельный
     run tag на каждый агентный кадр, guard требует parent=head:
       python audit/staged_measure.py --port 18769 handoff --image 1 \
           --import-versions 12,15
     У графа один слот, поэтому детекторы импортируются отдельно (person и face):
     передача учитывает ОБА импорта одновременно. Исходные области и теги каждого
     импорта копируются в начальный черновик ветки от head (propose_regions от
     head, затем propose_caption корневых тегов); совпадающие ключи регионов не
     теряются. Корневые теги: если у ОБЕИХ версий ноль регионов — берутся из
     версии полного кадра 3.1 независимо от merged; если детекции есть —
     детерминированный дедуп merged только тех детекторов, у которых есть
     регионы (пустой merged у всех с регионами — снова версия полного кадра).
     Источники и ID обеих версий фиксируются в журнале передачи. Активации нет,
     ручное рисование областей не используется. Без --import-versions берутся
     все версии kind=WDV3 кадра; версия полного кадра — из журнала full
     (явный флаг --full-version M).

  3. Контрольная точка возобновления и конфликты (задача 4.3):
       python audit/staged_measure.py --port 18769 status --images 1,2,3,4
     Отчёт показывает первую незавершённую стадию по кадру и конфликты
     основания. Изменившееся основание останавливает запись с кодом 2 без
     автоматических записей.

Каждая команда печатает человекочитаемый прогресс в stderr и один JSON-объект
результата в stdout. Коды выхода: 0 — выполнено или переиспользовано; 2 — конфликт
основания (ничего не записано); 3 — диагноз Manager/воркера (повторить после
устранения); 4 — Manager недоступен. Служебные данные (эталон, токены, веса,
чужие датасеты) не читаются: клиент обращается только к API Manager.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic, perf_counter, sleep

import httpx

SCRIPT_VERSION = "1"
QUESTION_FULL = (
    "Полное кадровое измерение пилота: область всего кадра региональным WD "
    "профилем huge с порогами ревизии методики"
)
QUESTION_HANDOFF = (
    "Передача детекторной базы штатного импорта в начальный черновик ветки tag "
    "с происхождением полного кадра"
)
DEFAULT_INSTRUCTION = (
    "Пилот staged-pilot (add-staged-tagging-pilot): поэтапная ветка на детекторной "
    "базе. Полное измерение уже сохранено отдельной версией; эталон и reference.json "
    "недоступны. Порог general 0.35, character — текущее умолчание. Лимиты на кадр: "
    "до 4 дополнительных окон просмотра, до 2 исследований терминов без режима posts, "
    "1 Direct."
)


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
    """Тонкий HTTP-клиент изолированного Manager, как у stdio-адаптера wdv3_mcp."""

    def __init__(self, port, timeout=60.0):
        self.origin = f"http://127.0.0.1:{port}"
        self.http = httpx.Client(
            base_url=self.origin + "/api/",
            headers={"Origin": self.origin},
            trust_env=False,
            timeout=timeout,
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
            raise Diagnose(f"Manager отклонил {method} {path}: {detail or response.text[:200]}")
        return response.json()

    def get(self, path, **params):
        return self.call("GET", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path, body):
        return self.call("POST", path, body=body)

    def close(self):
        self.http.close()


def load_state(path):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log(f"файл состояния {path} не читается; идентификаторы будут восстановлены из Manager")
        return {}


def store_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(path)


def profile_info(profiles, key):
    """GET region-wd отдаёт {model, ready, missing}; допустима старая булева форма."""
    info = profiles.get(key)
    if isinstance(info, dict):
        return info
    return {"model": key, "ready": bool(info), "missing": []}


def stored_profile(info, key):
    """История job хранит полный repo id, если он есть, иначе ключ профиля."""
    name = info["model"]
    return name if "/" in name else key


def frame_row(api, image):
    return api.get(f"history/{image}")["image"]


def ensure_writable(row):
    if not row["present"]:
        raise Diagnose(f"кадр {row['id']} отсутствует в индексе; обновите скан корня")
    if row["ro"]:
        raise Diagnose(
            f"датасет кадра {row['id']} подключён только для чтения; "
            "перерегистрируйте корень без ro для черновиков пилота"
        )


def journal_lookup(api, task):
    data = api.get("attempts", task=task)
    return data["items"][0] if data["count"] else None


def marker_versions(api, image, marker):
    """Неактивные черновики с маркером в причине; Manager хранит причины в состоянии версии."""
    hits = []
    for row in api.get(f"history/{image}")["versions"]:
        state = api.get(f"version/{image}", id=row["id"])
        if marker in (state.get("agent_reason") or ""):
            hits.append(dict(row, state=state))
    return hits


def run_from_version(api, image, version):
    try:
        report = api.get(f"provenance/{image}", version=version)
    except Diagnose:
        return None
    for fact in report.get("facts", []):
        if fact.get("run"):
            return fact["run"]
    return None


def recover_measure_run(api, image, state):
    for marker in (f"staged-pilot:full:{image}:region", f"staged-pilot:full:{image}:caption"):
        hits = marker_versions(api, image, marker)
        if hits:
            run = run_from_version(api, image, hits[0]["id"])
            if run:
                return run
    return state.get("full_run") or None


def recover_handoff_run(api, image, state):
    data = api.get("attempts", image=image, kind="primary_selection")
    for item in data["items"]:
        if "staged-pilot" in (item.get("question") or ""):
            return item["run"]
    for marker in (f"staged-pilot:handoff:{image}:regions", f"staged-pilot:handoff:{image}:caption"):
        hits = marker_versions(api, image, marker)
        if hits:
            run = run_from_version(api, image, hits[0]["id"])
            if run:
                return run
    return (state.get("handoff_runs") or {}).get(str(image))


def resolve_images(api, args):
    if args.all:
        found = []
        for root in api.get("roots")["roots"]:
            page = 1
            while True:
                data = api.get("images", root=root["id"], page=page)
                found += [row["id"] for row in data["items"]]
                if len(data["items"]) < 48 or len(found) >= data["count"]:
                    break
                page += 1
        if not found:
            raise Diagnose("в изолированном Manager нет кадров")
        return sorted(set(found))
    ids = []
    for token in (args.images or "").split(","):
        token = token.strip()
        if token:
            ids.append(int(token))
    if not ids:
        raise Diagnose("укажите --images 1,2,3,4 или --all")
    return ids


def full_frame_region_key(api, image, version, row):
    regions = api.get(f"version/{image}", id=version).get("regions", {})
    full = [
        key
        for key, region in regions.items()
        if region.get("bbox") == [0, 0, row["width"], row["height"]]
    ]
    if len(full) != 1:
        raise Diagnose(f"кадр {image}: в черновике {version} нет ровно одной области всего кадра")
    return full[0]


def wd_full_frame_job(api, image, args, version, stamp, key, expected):
    rules = {
        "region_gen_threshold": args.general,
        "region_char_threshold": args.character,
    }
    rows = api.get(f"region-wd/{image}", version=version)
    mine = [row for row in rows if row["key"] == key and row["profile"] == expected]
    for row in mine:
        if row["state"] == "ready" and not row["stale"]:
            data = api.get(f"region-wd/{image}/{row['id']}")
            if data.get("rules") != rules:
                raise Diagnose(
                    f"кадр {image}: готовый job {row['id']} записан с порогами "
                    f"{data.get('rules')}, ожидались {rules}"
                )
            log(f"кадр {image}: переиспользован готовый WD job {row['id']}")
            return row["id"], list(data["tags"][0]), (data.get("model") or {}).get("weights_sha256", "")
    running = next((row for row in mine if row["state"] == "running"), None)
    if running:
        job = running["id"]
        log(f"кадр {image}: ожидание уже идущего WD job {job}")
    else:
        for row in mine:
            if row["state"] in ("error", "timeout", "interrupted"):
                log(
                    f"кадр {image}: предыдущий WD job {row['id']} остановлен "
                    f"({row['state']}: {row.get('reason') or ''}); результат не создан, отправляю повтор"
                )
        job = api.post(
            f"region-wd/{image}",
            {
                "version": version,
                "stamp": stamp,
                "profile": args.profile,
                "items": [{"key": key, "padding": 0}],
                "general": args.general,
                "character": args.character,
            },
        )["id"]
        log(f"кадр {image}: отправлен WD job {job} (профиль {args.profile} = {expected})")
    deadline = monotonic() + args.wait
    while True:
        data = api.get(f"region-wd/{image}/{job}")
        state = data["state"]
        if state == "ready":
            if data.get("rules") != rules:
                raise Diagnose(f"кадр {image}: job {job} записан с порогами {data.get('rules')}")
            return job, list(data["tags"][0]), (data.get("model") or {}).get("weights_sha256", "")
        if state in ("error", "timeout"):
            raise Diagnose(
                f"кадр {image}: WD job {job} остановлен ({state}: {data.get('reason', '')}); "
                "устраните причину и повторите запуск — задание будет отправлено заново"
            )
        if state == "interrupted":
            raise Diagnose(
                f"кадр {image}: WD job {job} прерван перезапуском Manager; "
                "повторите запуск — задание будет отправлено заново"
            )
        if monotonic() > deadline:
            raise Diagnose(
                f"кадр {image}: WD job {job} не завершился за {args.wait}s; "
                "задание продолжает идти, повторите запуск позже для переиспользования"
            )
        sleep(args.poll)


def parents_first(regions):
    order, placed, pending = [], set(), list(regions)
    while pending:
        rest, moved = [], False
        for key in pending:
            parent = regions[key].get("parent_key")
            if not parent or parent in placed:
                order.append(key)
                placed.add(key)
                moved = True
            else:
                rest.append(key)
        if not moved:
            raise Diagnose("цикл владельцев в импортированных регионах")
        pending = rest
    return order


def region_name(region, key):
    uid = region.get("region_uid") or region.get("region_id") or key[:8]
    source = region.get("source") or "region"
    return f"{source}-{uid}"[:160]


def propose_imported_regions(api, image, parent, stamp, run, regions, marker, ids, head):
    order = parents_first(regions)
    alias = {key: f"a{n}" for n, key in enumerate(order, 1)}
    plan = []
    for key in order:
        region = regions[key]
        operation = {
            "alias": alias[key],
            "name": region_name(region, key),
            "bbox": list(region["bbox"]),
        }
        if region.get("tags"):
            operation["text"] = ", ".join(region["tags"])
        plan.append(operation)
    key_map = {}
    draft = parent
    for start in range(0, len(plan), 100):
        chunk = plan[start : start + 100]
        operations = []
        for offset, operation in enumerate(chunk):
            parent_key = regions[order[start + offset]].get("parent_key")
            if parent_key:
                operation["owner"] = key_map.get(parent_key) or alias[parent_key]
            operations.append(operation)
        response = api.post(
            f"regions/{image}",
            {
                "parent": draft,
                "stamp": stamp,
                "run": run,
                "reason": (
                    f"{marker} передача фактических областей штатного импорта в ветку "
                    f"от head; {ids}; основание head={head},stamp={stamp}"
                ),
                "operations": operations,
            },
        )
        for offset, operation in enumerate(operations):
            key_map[order[start + offset]] = response["aliases"][operation["alias"]]
        draft = response["draft"]
    return draft


def propose_caption_draft(api, image, parent, stamp, run, text, marker, ids, head, source):
    return api.post(
        f"proposals/{image}",
        {
            "parent": parent,
            "stamp": stamp,
            "run": run,
            "scope": "",
            "text": text,
            "reason": (
                f"{marker} передача корневых тегов ({source}) в начальный черновик "
                f"ветки от head; {ids}; основание head={head},stamp={stamp}"
            ),
        },
    )


def resolve_import_versions(api, image, requested):
    """Штатные импорты детекторов: явный список ID,ID или все версии kind=WDV3 кадра."""
    kinds = {row["id"]: row["kind"] for row in api.get(f"history/{image}")["versions"]}
    ids = []
    for token in (requested or "").split(","):
        token = token.strip()
        if not token:
            continue
        vid = int(token)
        if kinds.get(vid) != "WDV3":
            raise Diagnose(
                f"кадр {image}: версия {vid} не является штатным импортом (kind WDV3)"
            )
        if vid not in ids:
            ids.append(vid)
    if requested and not ids:
        raise Diagnose(f"кадр {image}: укажите ID импортов через запятую: --import-versions 9,12")
    if not ids:
        ids = sorted(vid for vid, kind in kinds.items() if kind == "WDV3")
        if not ids:
            raise Diagnose(
                f"кадр {image}: нет версий штатного импорта (kind WDV3); "
                "выполните детекторный этап 3.2"
            )
        log(f"кадр {image}: импорты детекторов определены автоматически: {ids}")
    return ids


def merge_imports(api, image, versions):
    """Области и теги всех импортов одновременно; совпадение ключей не теряет данные."""
    imports = [(vid, api.get(f"version/{image}", id=vid)) for vid in versions]
    regions = {}
    for vid, state in imports:
        for key, region in (state.get("regions") or {}).items():
            if key in regions and regions[key] != region:
                raise Diagnose(
                    f"кадр {image}: ключ региона {key} совпадает в импортах с разным "
                    "содержимым; разрешите конфликт вручную"
                )
            regions[key] = region
    return imports, regions


def dedup_tags(chains):
    """Детерминированный дедуп: порядок обхода фиксирован, ключ casefold, первое вхождение остаётся."""
    result, seen = [], set()
    for chain in chains:
        for tag in chain:
            key = tag.casefold()
            if key not in seen:
                seen.add(key)
                result.append(tag)
    return result


def parent_version(api, image, version):
    for row in api.get(f"history/{image}")["versions"]:
        if row["id"] == version:
            return row["parent"]
    raise Diagnose(f"кадр {image}: версия {version} не найдена")


def measure_frame(api, image, args, state, expected):
    task = f"staged-pilot-full-{image}"
    saved = journal_lookup(api, task)
    if saved:
        log(f"кадр {image}: полное измерение уже в журнале ({saved.get('result', '')}); пересчёт пропущен")
        return {
            "image": image,
            "status": "reuse",
            "run": saved["run"],
            "version": saved["version"],
            "result": saved.get("result", ""),
        }
    row = frame_row(api, image)
    ensure_writable(row)
    head, stamp = row["head"], row["stamp"]
    if not row["width"] or not row["height"]:
        raise Diagnose(f"кадр {image}: размер кадра неизвестен, проверьте индекс")
    started = perf_counter()
    run = recover_measure_run(api, image, state)
    if run:
        log(f"кадр {image}: возобновление прогона полного кадра {run}")
    else:
        run = api.post("runs", {"stage": "tag", "parameters": {"threshold": args.general}})["run"]
        state["full_run"] = run
        store_state(args.state, state)
        log(f"кадр {image}: отдельный run полного кадра {run}")
    region_marker = f"staged-pilot:full:{image}:region"
    hits = marker_versions(api, image, region_marker)
    if hits:
        hit = hits[0]
        if hit["parent"] != head:
            raise Conflict(
                f"кадр {image}: черновик области полного кадра построен на версии {hit['parent']}, "
                f"текущее основание head={head}, stamp={stamp}; автоматическая запись не выполнялась"
            )
        region_draft = hit["id"]
        log(f"кадр {image}: переиспользован черновик области {region_draft}")
    else:
        response = api.post(
            f"regions/{image}",
            {
                "parent": head,
                "stamp": stamp,
                "run": run,
                "reason": (
                    f"{region_marker} область всего кадра для измерения WD {args.profile}; "
                    f"основание head={head},stamp={stamp}"
                ),
                "operations": [
                    {
                        "alias": "full",
                        "name": "full-frame",
                        "bbox": [0, 0, row["width"], row["height"]],
                    }
                ],
            },
        )
        region_draft = response["draft"]
        log(f"кадр {image}: черновик области всего кадра {region_draft}")
    key = full_frame_region_key(api, image, region_draft, row)
    job, tags, weights = wd_full_frame_job(api, image, args, region_draft, stamp, key, expected)
    text = ", ".join(tags)
    if not text:
        raise Diagnose(
            f"кадр {image}: WD не дал тегов выше порогов {args.general}/{args.character}; "
            "проверьте пороги или зафиксируйте ограничение вручную"
        )
    caption_marker = f"staged-pilot:full:{image}:caption"
    hits = marker_versions(api, image, caption_marker)
    if hits:
        hit = hits[0]
        if hit["parent"] != region_draft:
            raise Conflict(
                f"кадр {image}: черновик полного кадра построен на {hit['parent']}, "
                f"а область — {region_draft}; проверьте ветку"
            )
        caption_draft = hit["id"]
        log(f"кадр {image}: переиспользован черновик результата {caption_draft}")
    else:
        caption_draft = api.post(
            f"proposals/{image}",
            {
                "parent": region_draft,
                "stamp": stamp,
                "run": run,
                "scope": "",
                "text": text,
                "reason": (
                    f"{caption_marker} полное кадровое измерение WD {args.profile}, "
                    f"general={args.general}, character={args.character}; job {job}; "
                    f"основание head={head},stamp={stamp}"
                ),
            },
        )
        log(f"кадр {image}: черновик результата полного кадра {caption_draft}")
    body = {
        "event": task,
        "task": task,
        "kind": "staged_measure",
        "question": QUESTION_FULL,
        "subject": "full-frame",
        "image": image,
        "version": caption_draft,
        "run": run,
        "agent": "staged_measure",
        "agent_version": SCRIPT_VERSION,
        "actions": [
            f"propose_regions:{region_draft}",
            f"region-wd:{args.profile}:{job}",
            f"propose_caption:{caption_draft}",
        ],
        "evidence": [
            f"job:{job}",
            f"profile:{args.profile}",
            f"weights:{(weights or 'unknown')[:16]}",
            f"general:{args.general}",
            f"character:{args.character}",
            f"basis:head={head},stamp={stamp}",
            f"tags:{len(tags)}",
        ],
        "outcome": "success",
        "result": f"полный кадр: {len(tags)} тегов; версия {caption_draft}; job {job}",
        "duration_ms": int((perf_counter() - started) * 1000),
    }
    try:
        api.post("attempts", body)
    except Diagnose as error:
        raise Diagnose(
            f"кадр {image}: журнал отклонил контрольную точку полного измерения "
            f"({error.message}); артефакты не дублированы, разрешите конфликт вручную"
        ) from None
    return {
        "image": image,
        "status": "done",
        "run": run,
        "head": head,
        "stamp": stamp,
        "region_draft": region_draft,
        "caption_draft": caption_draft,
        "job": job,
        "profile": args.profile,
        "general": args.general,
        "character": args.character,
        "tags": tags,
        "weights": (weights or "")[:16],
        "elapsed_s": round(perf_counter() - started, 1),
    }


def handoff_frame(api, args, state):
    image = args.image
    task = f"staged-pilot-handoff-{image}"
    saved = journal_lookup(api, task)
    if saved:
        log(f"кадр {image}: передача базы уже в журнале ({saved.get('result', '')})")
        return {
            "image": image,
            "status": "reuse",
            "run": saved["run"],
            "version": saved["version"],
            "result": saved.get("result", ""),
        }
    row = frame_row(api, image)
    ensure_writable(row)
    started = perf_counter()
    run = recover_handoff_run(api, image, state)
    if run:
        log(f"кадр {image}: возобновление run tag {run}")
        state.setdefault("handoff_runs", {})[str(image)] = run
        store_state(args.state, state)
    else:
        run = api.post("runs", {"stage": "tag", "parameters": {"threshold": 0.35}})["run"]
        state.setdefault("handoff_runs", {})[str(image)] = run
        store_state(args.state, state)
        log(f"кадр {image}: отдельный run tag {run}")
    try:
        progress = api.get(f"tag/progress/{run}")
    except Diagnose as error:
        if "Задание не найдено" not in error.message:
            raise
        progress = api.post(
            "tag/selection",
            {
                "run": run,
                "root": row["root"],
                "instruction": args.instruction,
                "mode": "new",
                "image": image,
                "images": [],
                "path": "",
                "all_frames": False,
                "limit": None,
                "missing_txt": False,
            },
        )
        log(f"кадр {image}: выборка стадии tag закреплена (mode=new)")
    nxt = progress.get("next")
    if not nxt:
        raise Diagnose(
            f"кадр {image}: прогон tag закрыт, но журнал передачи отсутствует; разберите вручную"
        )
    if nxt["conflict"]:
        raise Conflict(f"кадр {image}: {nxt['conflict']}; автоматическая запись не выполнялась")
    head, stamp, tip = nxt["head"], nxt["stamp"], nxt["version"]
    import_ids = resolve_import_versions(api, image, args.import_versions)
    imports, regions = merge_imports(api, image, import_ids)
    saved_full = journal_lookup(api, f"staged-pilot-full-{image}")
    full_version = args.full_version or (saved_full["version"] if saved_full else None)
    if full_version is None:
        raise Diagnose(f"кадр {image}: нет сохранённого полного измерения; сначала выполните full")
    merged_chains = [
        (vid, state.get("tags") or [])
        for vid, state in imports
        if state.get("regions") and state.get("tags")
    ]
    if not regions or not merged_chains:
        # Спека 3.2: ноль регионов у обоих — ветка равна полному кадру независимо
        # от merged; если регионы есть, но merged этих детекторов пусты — тоже full.
        root_tags = api.get(f"version/{image}", id=full_version).get("tags") or []
        if not root_tags:
            raise Diagnose(
                f"кадр {image}: версия полного кадра {full_version} без тегов; "
                "проверьте измерение 3.1"
            )
        tag_source = f"full:{full_version}"
        source_note = (
            "версия полного кадра (детекций нет)"
            if not regions
            else "версия полного кадра (merged детекторов с регионами пусты)"
        )
    else:
        # Детекции есть: детерминированный дедуп merged только детекторов с регионами.
        root_tags = dedup_tags(tags for _, tags in merged_chains)
        tag_source = ",".join(f"import:{vid}" for vid, _ in merged_chains)
        source_note = f"merged детекторов с регионами ({tag_source})"
    if not regions:
        log(f"кадр {image}: детекций нет; корневые теги из {tag_source}")
    ids = " ".join([f"import:{vid}" for vid in import_ids] + [f"full:{full_version}"])
    region_marker = f"staged-pilot:handoff:{image}:regions"
    caption_marker = f"staged-pilot:handoff:{image}:caption"
    region_draft = None
    if tip == head:
        if regions:
            region_draft = propose_imported_regions(
                api, image, head, stamp, run, regions, region_marker, ids, head
            )
            log(f"кадр {image}: области детекторов переданы в черновик {region_draft}")
        caption_draft = propose_caption_draft(
            api, image, region_draft or head, stamp, run, ", ".join(root_tags),
            caption_marker, ids, head, source_note,
        )
        log(f"кадр {image}: корневые теги ({source_note}) переданы в черновик {caption_draft}")
    else:
        reason = api.get(f"version/{image}", id=tip).get("agent_reason") or ""
        if caption_marker in reason:
            caption_draft = tip
            region_draft = parent_version(api, image, tip)
            log(f"кадр {image}: переиспользованы черновики передачи {region_draft} -> {caption_draft}")
        elif region_marker in reason:
            region_draft = tip
            caption_draft = propose_caption_draft(
                api, image, region_draft, stamp, run, ", ".join(root_tags),
                caption_marker, ids, head, source_note,
            )
            log(f"кадр {image}: переиспользован черновик областей {region_draft}")
        else:
            raise Diagnose(
                f"кадр {image}: ветка уже содержит чужой черновик {tip} "
                f"({reason[:120]}); передача базы не выполнялась"
            )
    sources = sorted(
        {region.get("source") for region in regions.values() if region.get("source")}
    )
    actions = [f"import:{vid}" for vid in import_ids]
    evidence = [f"import:{vid}" for vid in import_ids] + [
        f"full:{full_version}",
        f"caption-draft:{caption_draft}",
        f"basis:head={head},stamp={stamp}",
        f"regions:{len(regions)}",
        f"root-tags:{len(root_tags)}",
        f"root-tags-source:{tag_source}",
        f"detector-sources:{','.join(sources) if sources else 'none'}",
    ]
    if region_draft:
        actions.append(f"propose_regions:{region_draft}")
        evidence.append(f"regions-draft:{region_draft}")
    else:
        evidence.append("limitation:no-detector-regions")
    actions.append(f"propose_caption:{caption_draft}")
    body = {
        "event": task,
        "task": task,
        "kind": "staged_handoff",
        "question": QUESTION_HANDOFF,
        "subject": "detector-base",
        "image": image,
        "version": caption_draft,
        "run": run,
        "agent": "staged_measure",
        "agent_version": SCRIPT_VERSION,
        "actions": actions,
        "evidence": evidence,
        "outcome": "success",
        "result": (
            f"детекторная база передана из импортов {','.join(map(str, import_ids))}: "
            f"{len(regions)} областей, {len(root_tags)} корневых тегов из {tag_source}"
            + ("" if regions else "; без детекций")
            + f"; черновик {caption_draft}"
        ),
        "duration_ms": int((perf_counter() - started) * 1000),
    }
    try:
        api.post("attempts", body)
    except Diagnose as error:
        raise Diagnose(
            f"кадр {image}: журнал отклонил контрольную точку передачи "
            f"({error.message}); артефакты не дублированы, разрешите конфликт вручную"
        ) from None
    progress = api.get(f"tag/progress/{run}")
    return {
        "image": image,
        "status": "done",
        "run": run,
        "head": head,
        "stamp": stamp,
        "regions_draft": region_draft,
        "caption_draft": caption_draft,
        "import_versions": import_ids,
        "full_version": full_version,
        "regions": len(regions),
        "root_tags": root_tags,
        "root_tags_source": tag_source,
        "next": progress["next"],
    }


def command_full(api, args, state):
    profiles = api.get("region-wd")
    if profiles.get(args.profile) is None:
        raise Diagnose(
            f"профиль WD '{args.profile}' отсутствует в Manager (GET /api/region-wd)"
        )
    info = profile_info(profiles, args.profile)
    if not info["ready"]:
        absent = ", ".join(info["missing"]) or "нет сведений о файлах"
        raise Diagnose(
            f"профиль WD '{args.profile}' ({info['model']}) не готов: отсутствуют {absent}; "
            "сетевая загрузка не выполняется — дополните локальный комплект"
        )
    expected = stored_profile(info, args.profile)
    frames, code = [], 0
    for image in resolve_images(api, args):
        try:
            frames.append(measure_frame(api, image, args, state, expected))
        except Stop as stop:
            print(stop.message, file=sys.stderr)
            frames.append(
                {"image": image, "status": "stop", "code": stop.code, "message": stop.message}
            )
            code = max(code, stop.code)
    emit(
        {
            "command": "full",
            "profile": args.profile,
            "general": args.general,
            "character": args.character,
            "frames": frames,
        }
    )
    return code


def command_handoff(api, args, state):
    try:
        result = handoff_frame(api, args, state)
    except Stop as stop:
        print(stop.message, file=sys.stderr)
        emit({"image": args.image, "status": "stop", "code": stop.code, "message": stop.message})
        return stop.code
    emit(result)
    return 0


def command_status(api, args, state):
    frames = []
    for image in resolve_images(api, args):
        try:
            row = frame_row(api, image)
        except Diagnose as error:
            frames.append({"image": image, "error": error.message})
            continue
        entry = {
            "image": image,
            "path": row["path"],
            "head": row["head"],
            "stamp": row["stamp"],
            "present": bool(row["present"]),
            "read_only": bool(row["ro"]),
            "conflict": "",
        }
        full = journal_lookup(api, f"staged-pilot-full-{image}")
        entry["full"] = {"done": bool(full), "version": full["version"] if full else None}
        if full:
            entry["full"]["run"] = full["run"]
        else:
            hits = marker_versions(api, image, f"staged-pilot:full:{image}:region")
            if hits and hits[0]["parent"] != row["head"]:
                entry["conflict"] = (
                    f"полное измерение держится за версию {hits[0]['parent']}, "
                    f"текущая голова {row['head']}"
                )
        hand = journal_lookup(api, f"staged-pilot-handoff-{image}")
        entry["handoff"] = {"done": bool(hand), "version": hand["version"] if hand else None}
        if hand:
            entry["handoff"]["run"] = hand["run"]
        else:
            run = recover_handoff_run(api, image, state)
            entry["handoff"]["run"] = run
            if run:
                try:
                    nxt = api.get(f"tag/progress/{run}").get("next")
                    if nxt:
                        entry["handoff"]["version"] = nxt["version"]
                        if nxt["conflict"]:
                            entry["conflict"] = (
                                (entry["conflict"] + " ") if entry["conflict"] else ""
                            ) + nxt["conflict"]
                except Diagnose:
                    pass
        if entry["full"]["done"] and entry["handoff"]["done"]:
            entry["next"] = None
        elif not entry["full"]["done"]:
            entry["next"] = "full"
        else:
            entry["next"] = "handoff"
        frames.append(entry)
    emit({"command": "status", "frames": frames})
    return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=int(os.getenv("WDV3_MANAGER_PORT", "8765")))
    parser.add_argument("--state", type=Path, default=Path("staged-pilot-state.json"))
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--wait", type=float, default=900.0)
    commands = parser.add_subparsers(dest="command", required=True)
    full = commands.add_parser("full", help="полное кадровое измерение 3.1 одним run")
    full.add_argument("--images", default="")
    full.add_argument("--all", action="store_true")
    full.add_argument("--profile", default="huge")
    full.add_argument("--general", type=float, default=0.35)
    full.add_argument("--character", type=float, default=0.75)
    handoff = commands.add_parser("handoff", help="передача детекторной базы в ветку tag после 3.2")
    handoff.add_argument("--image", type=int, required=True)
    handoff.add_argument(
        "--import-versions",
        default="",
        help="ID,ID штатных импортов (person, face); без флага берутся все kind=WDV3 кадра",
    )
    handoff.add_argument("--full-version", type=int, default=None)
    handoff.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    status = commands.add_parser("status", help="первая незавершённая точка и конфликты 4.3")
    status.add_argument("--images", default="")
    status.add_argument("--all", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    state = load_state(args.state)
    api = Manager(args.port)
    try:
        if args.command == "full":
            return command_full(api, args, state)
        if args.command == "handoff":
            return command_handoff(api, args, state)
        if args.command == "status":
            return command_status(api, args, state)
        raise Diagnose(f"неизвестная команда: {args.command}")
    except Stop as stop:
        print(stop.message, file=sys.stderr)
        return stop.code
    finally:
        api.close()


if __name__ == "__main__":
    sys.exit(main())
