# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.29.0"]
# ///
"""Изолированная подготовка слепого пилота add-staged-tagging-pilot.

Настраивает отдельный Manager (по умолчанию порт 18769, данные во временном
каталоге): регистрирует только четыре кадра Blind, фиксирует их по именам и
sha256 записью журнала до этапов, копирует базу терминов без подписей теста
(card примеры отбрасываются) и устанавливает методики стадий tag (пилотная
ревизия), tag_discovery и tag_description_review. Эталон reference.json не
открывается, ключи не читаются, рабочий экземпляр не изменяется. Повторный
запуск идемпотентен; несовпадение имени или хеша останавливает настройку.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.install_tagger import install as install_tag  # noqa: E402
from manager.knowledge import commit as commit_card  # noqa: E402

FRAMES = ("01.png", "02.png", "03.png", "04.png")
TASK = "staged-blind-frames"
EVENT = "staged-blind-setup"
QUESTION = "Слепая фиксация четырёх кадров Blind по именам и sha256"
SUMMARY = "Четыре кадра Blind зафиксированы по именам и sha256 до этапов"
SPECIALISTS = (
    ("tag_discovery", "Tag Discovery", "tag-discovery.md"),
    ("tag_description_review", "Tag Description Review", "tag-description-review.md"),
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def doc_text(name):
    return (ROOT / "docs" / name).read_text(encoding="utf8").strip()


def pilot_procedure():
    """Извлечь блок методики из docs/staged-tagging.md."""
    text = (ROOT / "docs/staged-tagging.md").read_text(encoding="utf8")
    match = re.search(r"^```staged-procedure\n(.*?)^```", text, re.S | re.M)
    if not match or not match.group(1).strip():
        raise ValueError("В docs/staged-tagging.md нет блока ```staged-procedure")
    return match.group(1).strip()


def install_stage(client, stage, name, procedure, reason, parameters=None, parent=None):
    """Идемпотентно принять методику этапа с точным текстом процедуры."""
    methods = client.get("methods").raise_for_status().json()
    current = methods["accepted"].get(stage)
    if current is not None:
        row = next(v for v in methods["versions"] if v["id"] == current)
        if row["procedure"] == procedure:
            return current
    mid = next(
        (
            v["id"]
            for v in methods["versions"]
            if v["stage"] == stage and v["procedure"] == procedure
        ),
        None,
    )
    if mid is None:
        body = {"stage": stage, "name": name, "procedure": procedure, "reason": reason}
        if parameters is not None:
            body["parameters"] = parameters
        if parent is not None:
            body["parent"] = parent
        mid = client.post("methods", json=body).raise_for_status().json()
    client.post(f"methods/{mid}/accept?expected={current or 0}").raise_for_status()
    return mid


def install_methods(client):
    base = install_tag(client)
    pilot = install_stage(
        client,
        "tag",
        "WDV3 Tagger",
        pilot_procedure(),
        "Поэтапный слепой пилот add-staged-tagging-pilot",
        parameters={"threshold": 0.35},
        parent=base,
    )
    specialists = {}
    for stage, name, source in SPECIALISTS:
        specialists[stage] = install_stage(
            client,
            stage,
            name,
            doc_text(source),
            f"Методика {stage} для изолированного слепого пилота",
        )
    return {"tag": pilot} | specialists


def prepare_frames(client, blind):
    """Зарегистрировать корень Blind и проверить только четыре кадра без TXT."""
    blind = Path(blind)
    if not blind.is_dir():
        raise ValueError(f"Каталог Blind не найден: {blind}")
    extra = sorted(p.name for p in blind.iterdir() if p.name not in FRAMES)
    if extra:
        raise ValueError(f"В Blind лишние файлы {extra}; ожидались только {FRAMES}")
    missing = [name for name in FRAMES if not (blind / name).is_file()]
    if missing:
        raise ValueError(f"Нет кадров Blind: {missing}")
    root = client.post(
        "roots", params={"path": str(blind.resolve()), "ro": False}
    ).raise_for_status().json()
    client.post("scan", params={"root": root}).raise_for_status()
    info = client.get("roots").raise_for_status().json()["roots"]
    if len(info) != 1 or info[0]["count"] != len(FRAMES):
        raise ValueError(
            f"В изолированном Manager ожидался один корень с {len(FRAMES)} кадрами,"
            f" найдено корней {len(info)}"
        )
    listing = client.get("images", params={"root": root}).raise_for_status().json()
    frames = sorted(item["path"] for item in listing["items"])
    if listing["count"] != len(FRAMES) or frames != list(FRAMES):
        raise ValueError(f"Состав кадров Blind неожиданный: {frames}")
    for item in listing["items"]:
        if item["base"] is not None or item["problem"]:
            raise ValueError(f"У {item['path']} обнаружен TXT или проблема: {item}")
        history = client.get(f"history/{item['id']}").raise_for_status().json()
        if len(history["versions"]) != 1 or history["versions"][0]["kind"] != "TXT":
            raise ValueError(f"У {item['path']} чужие версии до этапов")
        state = client.get(
            f"version/{item['id']}", params={"id": item["head"]}
        ).raise_for_status().json()
        if state.get("tags"):
            raise ValueError(f"У {item['path']} непустая подпись до этапов")
    return root, [(item["id"], item["path"]) for item in listing["items"]]


def fix_frames(client, run, blind, root, frames):
    """Записать или сверить соответствия кадров по именам и sha256."""
    blind = Path(blind)
    actions, evidence = [], [f"root:{root}"]
    for image, path in frames:
        sha = hashlib.sha256((blind / path).read_bytes()).hexdigest()
        actions.append(encode({"image": image, "path": path, "sha256": sha}))
        evidence.append(f"{path}:{sha}")
    saved = client.get("attempts", params={"task": TASK}).raise_for_status().json()
    if saved["count"]:
        item = saved["items"][0]
        if item["question"] == QUESTION and item["actions"] == actions:
            return {"event": item["event"], "verified": True}
        raise ValueError(
            "Кадры Blind не совпадают с записью журнала "
            f"{TASK}: имена или sha256 отличаются. Настройка остановлена без"
            " записи; смена состава требует нового запуска пилота."
        )
    entry = client.post(
        "attempts",
        json={
            "event": EVENT,
            "task": TASK,
            "kind": "blind_setup",
            "question": QUESTION,
            "run": run,
            "agent": "staged-setup",
            "agent_version": "1",
            "actions": actions,
            "evidence": evidence,
            "outcome": "success",
            "result": SUMMARY,
        },
    ).raise_for_status().json()
    return {"event": entry["attempt"], "verified": False}


def copy_knowledge(source, data):
    """Скопировать карточки терминов без примеров-подписей (kind=tag, головы)."""
    source, target = Path(source), Path(data) / "knowledge.sqlite3"
    if not source.is_file():
        raise ValueError(f"Нет базы знаний источника: {source}")
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        src.row_factory = sqlite3.Row
        rows = src.execute(
            """SELECT r.id,r.payload FROM revisions r JOIN heads h
            ON h.id=r.id AND h.version=r.version WHERE r.kind='tag'"""
        ).fetchall()
        cards = [(row["id"], json.loads(row["payload"])) for row in rows]
    copied = 0
    with closing(sqlite3.connect(target, timeout=15)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        for uid, payload in cards:
            if db.execute("SELECT 1 FROM heads WHERE id=?", (uid,)).fetchone():
                continue
            clean = {k: v for k, v in payload.items() if k != "examples"}
            clean["examples"] = []
            commit_card(db, uid, None, "tag", clean, author="staged-setup")
            copied += 1
        db.commit()
    return {"cards": len(cards), "copied": copied}


def verify_knowledge(client, data):
    """Проверить заполненность базы терминов и отсутствие подписей теста."""
    marks = ["WDV3-Danbooru-959816", "reference.json", *FRAMES]
    with closing(sqlite3.connect(Path(data) / "knowledge.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        cards = db.execute("SELECT count(*) FROM heads WHERE kind='tag'").fetchone()[0]
        terms = db.execute("SELECT count(*) FROM vocabulary").fetchone()[0]
        models = [
            row[0] for row in db.execute("SELECT model FROM sources ORDER BY model")
        ]
        leaks = []
        for row in db.execute("SELECT id,payload FROM revisions"):
            payload = json.loads(row["payload"])
            hits = [m for m in marks if m in row["payload"]]
            if hits or payload.get("examples"):
                leaks.append({"id": row["id"], "markers": hits})
        for row in db.execute("SELECT id,description FROM descriptions"):
            hits = [m for m in marks if m in (row["description"] or "")]
            if hits:
                leaks.append({"id": row["id"], "markers": hits})
    if leaks:
        raise ValueError(f"В базе терминов найдены подписи или ссылки теста: {leaks[:3]}")
    if not cards:
        raise ValueError("Карточки терминов не скопированы")
    if not terms:
        raise ValueError("Словарь терминов не заполнен")
    listing = client.get(
        "library", params={"source": "cards", "limit": 1}
    ).raise_for_status().json()
    if listing["count"] < 1:
        raise ValueError("Поиск по базе карточек пуст")
    return {"cards": cards, "terms": terms, "models": models}


def selection_smoke(client, run, root, images):
    """Совместимость стадии tag: закрепить выборку в режиме check и прочитать progress."""
    response = client.get(f"tag/progress/{run}")
    if response.is_success:
        return response.json() | {"reused": True}
    client.post(
        "tag/selection",
        json={
            "run": run,
            "root": root,
            "images": images,
            "mode": "check",
            "instruction": "Слепая проверка выбора и возобновления без измерений",
        },
    ).raise_for_status()
    state = client.get(f"tag/progress/{run}").raise_for_status().json()
    if state["mode"] != "check" or not state["next"]:
        raise ValueError("tag_progress не вернул кадр после выбора")
    return state | {"reused": False}


def check_profiles(client):
    profiles = client.get("region-wd").raise_for_status().json()
    if "huge" not in profiles:
        raise ValueError(
            "Профиль huge отсутствует в Manager: завершите задачи 1.x и"
            " перезапустите изолированный Manager (python -m manager)."
        )
    return profiles


def main():
    temp = Path(tempfile.gettempdir())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.getenv("WDV3_MANAGER_PORT", "18769")))
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.getenv("WDV3_MANAGER_DATA", temp / "opencode/staged959816/db")),
    )
    parser.add_argument(
        "--blind",
        type=Path,
        default=Path("C:/Users/annak/Downloads/WDV3-Danbooru-959816/Blind"),
    )
    parser.add_argument(
        "--knowledge",
        type=Path,
        default=Path(
            os.getenv("LOCALAPPDATA", str(Path.home() / "AppData/Local"))
        )
        / "WDV3/Manager/knowledge.sqlite3",
    )
    args = parser.parse_args()
    origin = f"http://127.0.0.1:{args.port}"
    with httpx.Client(
        base_url=origin + "/api/", headers={"origin": origin}, trust_env=False, timeout=60
    ) as client:
        try:
            client.get("health").raise_for_status()
            profiles = check_profiles(client)
            root, frames = prepare_frames(client, args.blind)
            knowledge = copy_knowledge(args.knowledge, args.data)
            verified = verify_knowledge(client, args.data)
            methods = install_methods(client)
            saved = client.get("attempts", params={"task": TASK}).raise_for_status().json()
            run = (
                saved["items"][0]["run"]
                if saved["count"]
                else client.post("runs", json={"stage": "tag"}).raise_for_status().json()["run"]
            )
            fixed = fix_frames(client, run, args.blind, root, frames)
            smoke = selection_smoke(client, run, root, [image for image, _ in frames])
        except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
            raise SystemExit(f"Изолированная настройка не завершена: {exc}") from exc
        print(
            json.dumps(
                {
                    "origin": origin,
                    "data": str(args.data.resolve()),
                    "blind": str(args.blind.resolve()),
                    "root": root,
                    "frames": [{"image": image, "path": path} for image, path in frames],
                    "profiles": {
                        key: info.get("ready") if isinstance(info, dict) else info
                        for key, info in profiles.items()
                    },
                    "knowledge": knowledge | verified,
                    "methods": methods,
                    "setup_run": run,
                    "blind_frames_task": TASK,
                    "fixed": fixed,
                    "selection_smoke": {
                        "mode": smoke["mode"],
                        "next": smoke["next"]["image"],
                        "reused": smoke["reused"],
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
