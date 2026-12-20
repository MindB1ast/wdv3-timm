"""Private offline rendering of pinned cohort-score-v1 search results."""
from base64 import b64encode
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
import sqlite3
import tempfile
import os

from PIL import Image

from . import danbooru_cohort_scorer as scorer
from .remote_package import split_pin


SIZES = (1, 5, 10, 50, 100)
MODES = {"cold": "Холодный", "warm": "Прогретый", "reuse_only": "Из кэша"}
GAPS = {"missing": "причина не записана", "budget": "исчерпан лимит бюджета",
        "failed": "сбой выполнения", "short": "мало кадров search",
        "unavailable": "исполнитель недоступен", "not_run": "серия не запускалась",
        "partial": "серия не завершена", "cache_miss": "промах кэша",
        "not_recorded": "показатель не записан"}
SOURCES = {"full": "Весь кадр", "person": "Человек", "face": "Лицо"}
REASONS = {"threshold": "порог", "allow": "разрешающее правило",
           "deny": "исключающее правило", "source": "выбор источника",
           "merge": "объединение", "unknown": "причина не установлена"}
RULES = {"general_threshold": "threshold", "region_gen_threshold": "threshold",
         "allowed_tags": "allow", "remove_tags_from_full": "deny",
         "remove_tags_from_region": "deny", "full_image_only_tags": "deny",
         "only_from_source": "source", "exclude_from_region": "merge"}
EXTRA = {"ram_mib": "RAM, МиБ", "vram_mib": "VRAM, МиБ", "calls": "Вызовы",
         "traffic_bytes": "Трафик, байт", "cost_rub": "Расход, ₽", "delivery_s": "Доставка, с",
         "models_s": "Модели, с", "import_s": "Импорт, с", "assembly_s": "Сборка, с",
         "export_s": "Экспорт, с"}


def _check(condition):
    if not condition:
        raise ValueError("Недостоверные свидетельства search")


def _sealed(db, split, receipt):
    from manager.optimizer_contract import snapshot_digest
    from manager.optimizer_data import search_snapshot

    _check(isinstance(db, sqlite3.Connection) and db.in_transaction)
    snapshot = search_snapshot(db, split)
    _check(split_pin(db, split) == receipt["split_sha256"]
           and snapshot_digest(snapshot) == receipt["search_sha256"])
    groups = dict(db.execute(
        "SELECT frame_id,group_key FROM optimizer_split_frames WHERE split=? AND part='search'",
        (split,)))
    return snapshot, groups


def _verify(db, split, receipt, pin, manifest, labels, vocabulary, run):
    _check(type(pin) is str and scorer.digest(receipt) == pin
           and receipt["schema"] == "cohort-visual-v1" and receipt["part"] == "search"
           and type(receipt["synthetic"]) is bool)
    snapshot, groups = _sealed(db, split, receipt)
    frames = {f["id"]: f for f in snapshot["frames"]}
    _check(manifest["search_sha256"] == receipt["search_sha256"]
           and manifest["vocabulary_sha256"] == snapshot["vocabulary_sha256"]
           and manifest["frames"].keys() == frames.keys()
           and receipt["previews"].keys() <= frames.keys()
           and 0 < len(receipt["previews"]) <= 100)
    for key, frame in frames.items():
        row = manifest["frames"][key]
        _check(frame["label_status"] in ("unverified", "verified")
               and row["image_sha256"] == frame["image_sha256"]
               and row["label_sha256"] == frame["label_sha256"]
               and row["group"] == groups[key])
    summary = scorer.score(manifest, labels, vocabulary, run,
                           manifest_sha256=receipt["manifest_sha256"],
                           run_sha256=receipt["run_sha256"])
    final = receipt["final"]
    _check(manifest["profiles"][final] == receipt["final_sha256"])
    return frames, summary


def _preview(raw, proof, frame):
    _check(proof["part"] == "search" and proof["image_sha256"] == frame["image_sha256"]
           and proof["pixel_sha256"] == frame["pixel_sha256"]
           and type(raw) is bytes and 0 < len(raw) <= 256 * 1024
           and sha256(raw).hexdigest() == proof["preview_sha256"])
    width, height = frame["width"], frame["height"]
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        w, h = image.size
        _check(0 < w <= min(width, 640) and 0 < h <= min(height, 640)
               and abs(w * height - h * width) <= max(width, height)
               and image.getexif().get(274, 1) == 1)
        clean = image.convert("RGB")
        clean.info.clear()
        clean.thumbnail((420, 420), Image.Resampling.LANCZOS)
        output = BytesIO()
        clean.save(output, "JPEG", quality=78)
    return b64encode(output.getvalue()).decode("ascii")


def _number(value):
    _check(type(value) in (float, int) and 0 <= value <= 10**15)
    return str(value).removesuffix(".0")


def _rule(item, added, run, final):
    """Render only typed decisions from the operator-pinned trace projection."""
    reason = REASONS[item["reason"]]
    trace = item.get("trace")
    if trace is None:
        return "Нет трассировки: применённое правило не подтверждено"
    rule, owner, effect = trace["rule"], trace["owner"], trace["effect"]
    _check(RULES[rule] == item["reason"] and owner in SOURCES and effect in ("keep", "block"))
    profile = final if added == (effect == "keep") else "A"
    _check(trace["profile_sha256"] == run["results"][profile]["profile_sha256"])
    source = item["source"]
    if rule == "general_threshold":
        _check(owner == "full")
    elif rule == "remove_tags_from_full":
        _check(owner != "full" and source == "full")
    elif rule == "only_from_source":
        _check(owner != "full" and owner != source)
    else:
        _check(owner == source != "full")
    decision = "сохранён" if effect == "keep" else "исключён"
    detail = f"{profile}: {owner}.{rule}"
    if item["reason"] == "threshold":
        a, b, score = item["a"], item["final"], trace["score"]
        reason += f" {_number(a)} → {_number(b)}, оценка {_number(score)}"
        _check(max(a, b, score) <= 1 and (score > a) != added and (score > b) == added)
    else:
        _check(rule == "allowed_tags" or effect == "block")
        index = trace["decision_index"]
        _check(type(index) is int and 0 <= index < 1_000_000)
        detail += f" · решение №{index + 1}"
    return f"{reason} · {detail} · тег {decision}"


def _evidence(item, frame, boxes, added, run, final):
    source = item["source"]
    text = SOURCES[source]
    box = item["bbox"]
    if source == "full":
        _check(box is None)
    else:
        w, h = frame["width"], frame["height"]
        _check(type(box) is list and len(box) == 4 and all(type(n) is int for n in box))
        x, y, right, bottom = box
        _check(0 <= x < right <= w and 0 <= y < bottom <= h)
        index = boxes.setdefault(tuple(box), len(boxes) + 1)
        text += f" №{index}"
    return f"{text} · {_rule(item, added, run, final)}"


def _figure(encoded, frame, boxes):
    w, h = frame["width"], frame["height"]
    overlay = []
    for (x, y, r, b), index in boxes.items():
        style = (f"left:{100*x/w:.4f}%;top:{100*y/h:.4f}%;"
                 f"width:{100*(r-x)/w:.4f}%;height:{100*(b-y)/h:.4f}%")
        overlay.append(f'<span style="{style}"><b>{index}</b></span>')
    return ('<figure><img alt="Превью search" loading="lazy" src="data:image/jpeg;base64,'
            + encoded + '">' + "".join(overlay) + "</figure>")


def _card(index, key, frame, proof, raw, run, final, labels):
    encoded = _preview(raw, proof, frame)
    a, b = (set(run["results"][p]["frames"][key]["merged_tags"]["general"])
            for p in ("A", final))
    changed = a ^ b
    reference = set(labels[key]["general"])
    evidence = proof.get("evidence", {})
    _check(evidence.keys() <= changed and len(changed) <= 512)
    boxes, columns = {}, []
    for title, tags in (("− Потери", a - b), ("+ Приобретения", b - a)):
        rows = []
        for tag in sorted(tags):
            _check(len(tag) <= 160)
            # Only general vocabulary entries; even vocabulary is not a path channel.
            name = escape(tag) if not any(c in tag for c in "/\\:@%") and ".." not in tag else "скрыто"
            status = "есть в разметке" if tag in reference else "не подтверждено"
            items = evidence.get(tag, [])
            _check(type(items) is list and len(items) <= 12)
            info = "<br>".join(_evidence(item, frame, boxes, tag in b, run, final)
                               for item in items)
            rows.append(f"<li><strong>{name}</strong> · {status}<br>"
                        f"<small>{info or 'Нет трассировки: источник и причина неизвестны'}</small></li>")
        columns.append(f"<div><h3>{title} · {len(tags)}</h3><ul>{''.join(rows)}</ul></div>")
    return (f"<article><h2>Кадр {index} · A: {len(a)} → {final}: {len(b)}"
            f" · общих: {len(a & b)}</h2><section>{_figure(encoded, frame, boxes)}"
            f"{''.join(columns)}</section></article>")


def _gap(code):
    return "— нет замера: " + GAPS[code]


def _timing(cell, size, keys):
    if "gap" in cell:
        _check(set(cell) == {"gap"})
        _check(cell["gap"] != "short" or size > len(keys))
        return _gap(cell["gap"])
    _check(size <= len(keys) and cell["frames"] == keys[:size]
           and set(cell) <= ({"frames", "first_s", "wall_s", "gaps"} | EXTRA.keys()))
    first, wall = cell["first_s"], cell["wall_s"]
    text = f"{_number(first)} / {_number(wall)} с"
    _check(0 <= first <= wall and wall > 0)
    gaps = cell.get("gaps", {})
    _check(gaps.keys() <= EXTRA.keys() - cell.keys() and "short" not in gaps.values())
    details = "; ".join(f"{label}: {_number(cell[k]) if k in cell else _gap(gaps.get(k, 'not_recorded'))}"
                        for k, label in EXTRA.items())
    return (f"<details><summary>{text} · {_number(size/wall)} кадр/с</summary>"
            f"<small>{details}</small></details>")


def _benchmarks(rows, keys, final):
    values = {}
    profiles = ("A",) if final == "A" else ("A", final)
    for row in rows:
        p, mode, size = row["profile"], row["mode"], row["size"]
        key = p, mode, size
        _check(p in ("A", final) and mode in MODES and type(size) is int
               and size in SIZES and key not in values)
        cell = row["result"]
        if mode == "reuse_only" and "gap" not in cell:
            _check("calls" in cell)
        if "calls" in cell:
            _check(type(cell["calls"]) is int and (mode != "reuse_only" or cell["calls"] == 0))
        values[key] = _timing(cell, size, keys)
    body = []
    for size in SIZES:
        for mode, title in MODES.items():
            default = (_gap("short") + f" ({len(keys)} из {size})" if size > len(keys)
                       else "— нет замера: в квитанции нет записи")
            cells = "".join(f"<td>{values.get((p, mode, size), default)}</td>" for p in profiles)
            body.append(f"<tr><th>{size} · {title}</th>{cells}</tr>")
    columns = "<th>База и финал · A</th>" if final == "A" else f"<th>A</th><th>Финал · {final}</th>"
    return ("<h2>Время до первой подписи / вся серия · скорость</h2>"
            f"<table><tr><th>Кадры · режим</th>{columns}</tr>"
            + "".join(body) + "</table>")


HEAD = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:;
style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Сравнение профилей · search</title>
<style>
body{font:16px/1.5 system-ui;color:#203344;background:#f1f5f8;max-width:1160px;margin:auto;padding:16px}
h1{font-size:1.55rem}h2,h3{font-size:1.08rem;margin:.5rem 0}
article,table{background:white;border-radius:10px;margin:12px 0}
article{padding:14px}table{width:100%;border-collapse:collapse;table-layout:fixed}
th,td{text-align:left;padding:6px;border-bottom:1px solid #dbe3eb;vertical-align:top}
summary{cursor:pointer;color:#005976}small{color:#405467}
section{display:grid;grid-template-columns:34% 1fr 1fr;gap:14px;align-items:start}
section div:last-child h3{color:#00634c}section div:first-of-type h3{color:#992e17}
figure{position:sticky;top:10px;margin:0}img{display:block;width:100%}
figure span{position:absolute;box-sizing:border-box;border:2px solid #ffe136;box-shadow:0 0 0 1px #222}
figure b{position:absolute;bottom:0;right:0;color:#171f26;background:#ffe136;padding:0 3px}
ul{padding:0;list-style:none}li{margin-bottom:10px}body{overflow-wrap:anywhere}
@media(max-width:740px){section{display:block}figure{position:relative;top:0;max-width:420px}
body{padding:8px}table{font-size:.87rem}}
</style><body>"""


def _overview(summary, final, synthetic, count):
    note = "СИНТЕТИКА · " if synthetic else ""
    if summary["preliminary"]:
        note += "Предварительно · "
    text = (f"<h1>{note}Search · A → {final}</h1>"
            f"<p>Кадров: {summary['frames']}. Превью: {count}. Только для исследования. "
            "Разметка Danbooru неполна: отсутствие тега не доказывает ошибку. "
            "Приобретения и потери — изменения выдачи, а не оценка правильности.</p>")
    profiles = [("A", "База")]
    if final == "A":
        text += "<p><strong>Финал — базовый профиль A.</strong> Изменений нет. Замеры приведены один раз.</p>"
    else:
        profiles.append((final, "Финал"))
    for profile, title in profiles:
        result = summary["profiles"][profile]
        all_tags = result["all"]
        macro = all_tags["macro"]
        text += (f"<p><strong>{title} · {profile}</strong> — совпадений: {all_tags['matches']}, "
                 f"пропусков: {all_tags['missing']} (вне словаря: {result['oov']}), "
                 f"не подтверждено: {all_tags['unconfirmed']}. Macro по всем: "
                 f"доля совпадений {macro['match_share']:.1%}, полнота {macro['recall']:.1%}, "
                 f"F1 {macro['f1']:.3f}.</p>")
    return text


def save_report(directory, *, db, split, receipt, receipt_sha256, manifest, labels,
                vocabulary, run, previews):
    """Write a new private HTML file. The receipt pin must come from the trusted operator."""
    try:
        frames, summary = _verify(db, split, receipt, receipt_sha256, manifest, labels,
                                  vocabulary, run)
        proofs, final = receipt["previews"], receipt["final"]
        _check(type(previews) is dict and previews.keys() == proofs.keys())
        data = bytearray((HEAD + _overview(summary, final, receipt["synthetic"], len(proofs))
                          + _benchmarks(receipt["measurements"], list(frames), final)).encode())
        for index, (key, frame) in enumerate(frames.items(), 1):
            if key in proofs:
                data.extend(_card(index, key, frame, proofs[key], previews[key], run, final, labels).encode())
                _check(len(data) + 14 <= 16 << 20)
        data.extend(b"</body></html>")
    except Exception:
        raise ValueError("Не удалось проверить данные локального отчёта search") from None

    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError("Нужен существующий каталог отчётов")
    output = tempfile.NamedTemporaryFile(dir=directory, prefix="cohort-", suffix=".html",
                                         delete=False)
    try:
        with output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
    except OSError:
        Path(output.name).unlink(missing_ok=True)
        raise
    return Path(output.name)
