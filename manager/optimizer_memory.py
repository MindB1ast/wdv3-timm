"""Versioned optimizer feedback and search memory. Raw provenance is user-side."""

import json
import math
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from Scripts.tag_names import canonical_tag
from Scripts.tag_review import apply_feedback, compare

from . import optimizer_data as data, optimizer_store as store
from .optimizer_contract import ContractError, canonical, digest
from .optimizer_evaluation import _vocabulary

DECISIONS = ("yes", "no", "unknown")
_DELTA_DECISIONS = {"positive": "yes", "negative": "no", "later": "unknown"}


def _text(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value or len(value) > 4000:
        raise ContractError("Ожидалась непустая строка")
    return value


def _tag(value):
    value = canonical_tag(_text(value))
    if any(char in value for char in ",\r\n"):
        raise ContractError("Ожидался отдельный тег")
    return value


def _case(db, access, frame_ref, image, version, region, tag):
    data._require_access(access, ("memory", "review"))
    if any(type(value) is not int or value < 1 for value in (image, version)) or not isinstance(region, str):
        raise ContractError("Ожидались идентификаторы кадра, версии и области")
    frame = data.resolve_frame(db, access, frame_ref)
    row = db.execute(
        """SELECT i.path,i.digest,v.state FROM versions v JOIN images i ON i.id=v.image
        WHERE i.id=? AND v.id=?""", (image, version)
    ).fetchone()
    if row is None or (row["path"], row["digest"]) != (frame["id"], frame["image_sha256"]):
        raise data.AccessDenied("Версия не соответствует доступному кадру")
    owner = ""
    if region:
        definition = json.loads(row["state"]).get("regions", {}).get(region)
        if definition is None:
            raise ContractError("Область отсутствует в указанной версии")
        owner = definition.get("parent_key") or ""
    return image, version, region, owner, _tag(tag)


def _human_head(db, target):
    return db.execute(
        """SELECT ref,external,kind,decision FROM optimizer_feedback
        WHERE image=? AND version=? AND region=? AND owner=? AND tag=?
        AND kind IN ('human','tag_delta') ORDER BY rowid DESC LIMIT 1""", target
    ).fetchone()


def _append(db, target, *, kind, external, decision=None, body, previous=None):
    payload = canonical(body)
    row = db.execute(
        """SELECT ref,image,version,region,owner,tag,decision,body FROM optimizer_feedback
        WHERE kind=? AND external=?""", (kind, external)
    ).fetchone()
    if row is not None:
        if tuple(row)[1:] != (*target, decision, payload):
            raise ContractError("Событие с этим ID уже сохранено с другими данными")
        return row["ref"]
    head = _human_head(db, target) if kind in ("human", "tag_delta") else None
    expected = None if head is None else head["ref"]
    if kind == "tag_delta" and head is not None and head["kind"] == "tag_delta":
        expected = head["external"]
    if kind in ("human", "tag_delta") and (kind == "human" or head is not None):
        if previous != expected:
            raise ContractError("Решение изменилось: обновите историю перед исправлением")
    ref = uuid4().hex
    db.execute(
        """INSERT INTO optimizer_feedback(ref,kind,external,image,version,region,owner,tag,decision,body)
        VALUES(?,?,?,?,?,?,?,?,?,?)""", (ref, kind, external, *target, decision, payload)
    )
    return ref


def record_user(db, access, frame_ref, *, image, version, tag, decision, event, author,
                previous=None, region=""):
    """Trusted Manager user action, with an optimistic link to the current answer."""
    data._require_access(access, ("review",))
    if decision not in DECISIONS:
        raise ContractError("Недопустимый ответ пользователя")
    target = _case(db, access, frame_ref, image, version, region, tag)
    return _append(db, target, kind="human", external=_text(event), decision=decision,
                   body={"author": _text(author), "previous": previous}, previous=previous)


def import_tag_delta(db, access, frame_ref, *, image, version, report, feedback, author):
    """Import the existing review export for one authorized frame, preserving its chain."""
    data._require_access(access, ("review",))
    frame = data.resolve_frame(db, access, frame_ref)
    reference = report["reference"]
    source = reference["frames"].get(frame["id"])
    if source is None or source["sha256"] != frame["image_sha256"]:
        raise data.AccessDenied("Сравнение не соответствует доступному кадру")
    reviewed = apply_feedback(report, feedback)
    observed = compare(reference, report["after"], report["before"])
    rows = {row["tag"]: row for row in observed["rows"] if row["name"] == frame["id"]}
    events = {entry["id"]: entry for entry in reviewed["events"]}
    imported = []
    for event in feedback["events"]:
        if event["key"] != source["key"]:
            continue
        tag = event["tag"]
        target = _case(db, access, frame_ref, image, version, "", tag)
        row = rows.get(tag, {})
        imported.append(_append(
            db, target, kind="tag_delta", external=event["id"],
            decision=_DELTA_DECISIONS[event["decision"]], previous=event.get("previous"),
            body={"author": _text(author), "base": report["base"], "comparison": report["comparison"],
                  "event": {key: events[event["id"]].get(key) for key in ("time", "previous")},
                  "observed": {key: row.get(key) for key in ("old", "new", "delta")}},
        ))
    return imported


def _journal_target(db, event, target):
    row = db.execute(
        """SELECT i.image,a.version,i.region FROM attempts a JOIN investigations i USING(task)
        WHERE a.id=?""", (event,)
    ).fetchone()
    if row is None or tuple(row) != (target[0], target[1], target[2]):
        raise ContractError("Исследование не относится к этой версии и области")


def link_journal(db, access, frame_ref, *, image, version, tag, attempt, region=""):
    target = _case(db, access, frame_ref, image, version, region, tag)
    _journal_target(db, attempt, target)
    return _append(db, target, kind="journal", external=digest([attempt, target[-1]]),
                   body={"attempt": attempt})


def import_model(db, access, frame_ref, *, image, version, tag, event, model, model_version,
                 decision, region="", journal_attempt=None):
    """Store an external proposition, never a human verdict."""
    if decision not in DECISIONS:
        raise ContractError("Недопустимая гипотеза")
    target = _case(db, access, frame_ref, image, version, region, tag)
    if journal_attempt is not None:
        _journal_target(db, journal_attempt, target)
    return _append(db, target, kind="model", external=_text(event), decision=decision,
                   body={"model": _text(model), "version": _text(model_version), "attempt": journal_attempt})


def feedback_history(db, access, frame_ref, *, image, version, tag, region=""):
    """Internal user-review data. Never forward raw history through optimizer MCP."""
    data._require_access(access, ("review",))
    target = _case(db, access, frame_ref, image, version, region, tag)
    history = []
    for row in db.execute(
        """SELECT ref,kind,decision,body FROM optimizer_feedback
        WHERE image=? AND version=? AND region=? AND owner=? AND tag=? ORDER BY rowid""", target
    ):
        entry = dict(row) | {"body": json.loads(row["body"])}
        if entry["kind"] == "journal":
            entry["journal_verdict"] = next(iter(db.execute(
                """SELECT verdict FROM judgements WHERE attempt=? AND role='user'
                ORDER BY rowid DESC LIMIT 1""", (entry["body"]["attempt"],)
            )), ("pending",))[0]
        history.append(entry)
    human = _human_head(db, target)
    proposals = {}
    for entry in history:
        if entry["kind"] == "model":
            proposals[(entry["body"]["model"], entry["body"]["version"])] = entry["decision"]
    return {
        "owner": target[3], "decision": human["decision"] if human else "unknown",
        "head": human["ref"] if human else None, "events": history,
        "model_conflict": {"yes", "no"} <= set(proposals.values()),
    }


def feedback_cases(db, access, frame_ref, *, image, version):
    """Distinct versioned questions with any linked human, journal or model evidence."""
    data._require_access(access, ("review",))
    _case(db, access, frame_ref, image, version, "", "version")
    return [
        {"region": row["region"], "tag": row["tag"]} | {
            key: value for key, value in feedback_history(
                db, access, frame_ref, image=image, version=version, region=row["region"], tag=row["tag"]
            ).items() if key != "events"
        }
        for row in db.execute(
            """SELECT DISTINCT region,tag FROM optimizer_feedback WHERE image=? AND version=?
            ORDER BY region,tag""", (image, version)
        )
    ]


def _conditions(values):
    fields = {"tag_definitions", "dataset_context", "normalization"}
    if not isinstance(values, dict) or values.keys() != fields:
        raise ContractError("Не зафиксированы условия сравнения")
    return {key: digest(_text(value)) for key, value in values.items()}


def _models(profile):
    return digest({
        "tagger": {key: profile["tagger"][key] for key in ("model", "weights_sha256")},
        "yolo": [
            [row["name"], row["model_path"], row["model_sha256"]]
            for row in profile["detectors"] if row["kind"] == "yolo"
        ],
    })


def _cost(attempt):
    values = {}
    for key in ("seconds", "cost"):
        value = attempt["result"].get(key)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ContractError("Некорректные затраты попытки")
        values[key] = value
    return values


def _worker_result(db, run, attempt_id, frames, read_artifact):
    """Read only the hash-checked queue receipt for a run's optimizer attempt."""
    row = db.execute(
        """SELECT a.id,r.profile_digest,r.versions,r.snapshot_digest FROM optimizer_run_attempts l
        JOIN optimizer_attempts a ON a.id=l.attempt JOIN optimizer_repeats r ON r.attempt=a.id
        WHERE l.run=? AND l.attempt=?""", (run["id"], attempt_id)
    ).fetchone()
    if row is None or row["snapshot_digest"] != run["snapshot_digest"]:
        raise data.AccessDenied("Попытка не относится к доступному запуску")
    attempt = store.attempt(db, attempt_id)
    if attempt["status"] not in ("completed", "failed", "stopped"):
        raise ContractError("Исход попытки ещё не установлен")
    artifacts = [item for item in store.artifacts(db, attempt_id) if item["kind"] == "optimizer_receipt"]
    if len(artifacts) != 1:
        if not artifacts and attempt["status"] == "stopped":
            return attempt, row, {}
        raise ContractError("Нужна единственная зафиксированная квитанция попытки")
    artifact = artifacts[0]
    raw = read_artifact(artifact["path"])
    if not isinstance(raw, bytes) or sha256(raw).hexdigest() != artifact["sha256"]:
        raise ContractError("Хеш квитанции попытки не совпадает")
    receipt = json.loads(raw)
    if receipt["schema_version"] != 1 or receipt["attempt"] != attempt_id:
        raise ContractError("Квитанция относится к другой попытке")
    dispatch = db.execute(
        "SELECT request_digest FROM optimizer_dispatches WHERE attempt=?", (attempt_id,)
    ).fetchone()
    if dispatch is None or receipt["request_digest"] != dispatch["request_digest"]:
        raise ContractError("Квитанция не соответствует выданному заданию")
    if type(receipt["complete"]) is not bool or receipt["complete"] != (attempt["status"] == "completed"):
        raise ContractError("Статус квитанции не соответствует попытке")
    if _cost(attempt) != {"seconds": receipt["seconds"], "cost": receipt["cost"]}:
        raise ContractError("Затраты квитанции не соответствуют попытке")
    report = receipt["report"]
    if report is None and not receipt["complete"]:
        return attempt, row, {}
    if report["plan"]["profile_digest"] != row["profile_digest"] or report["run_id"] != attempt_id:
        raise ContractError("Отчёт не соответствует профилю попытки")
    reports = report["frames"]
    if not isinstance(reports, dict) or set(reports) - frames.keys():
        raise data.AccessDenied("Отчёт содержит кадры вне поискового снимка")
    if any(type(value["complete"]) is not bool for value in reports.values()):
        raise ContractError("Некорректный статус кадра")
    complete = {name: value for name, value in reports.items() if value["complete"]}
    if receipt["complete"] and complete.keys() != frames.keys():
        raise ContractError("Квитанция заявляет полную обработку неполного набора")
    return attempt, row, complete


def _observed_tags(payload, vocabulary):
    names = {_tag(tag) for field in ("general", "character") for tag in payload.get(field, {})}
    return names & vocabulary


def _matched_regions(result, regions):
    """Anchor a detection to a versioned region only on unique exact geometry."""
    anchors = {}
    for key, region in regions.items():
        bbox = region.get("bbox")
        if bbox is not None:
            anchors.setdefault(tuple(bbox), []).append(key)
    matches = {}
    for source, rows in result.get("regions", {}).items():
        for row in rows:
            bbox = row.get("bbox")
            possible = anchors.get(tuple(bbox), []) if bbox is not None else []
            if len(possible) == 1:
                matches.setdefault(possible[0], []).append((source, row))
    return {key: rows[0] for key, rows in matches.items() if len(rows) == 1}


def _source(payload, tag, detectors, default=None):
    provenance = payload.get("provenance", {}).get(tag, {})
    source = provenance.get("source", "").split(":")[0] if default is None else default
    if source in ("full", "mixed"):
        return source, None
    return (detectors[source], source) if source in detectors else ("unknown", None)


def _diff(db, frame_ref, binding, region, owner, old, new, detectors, vocabulary, source=None):
    before, after = _observed_tags(old, vocabulary), _observed_tags(new, vocabulary)
    for tag in sorted(before ^ after):
        target = (*binding, region, owner, tag) if binding else None
        human = None if target is None else _human_head(db, target)
        decision = "unknown" if human is None else human["decision"]
        added = tag in after
        kind, detector = _source(new if added else old, tag, detectors, source)
        yield {
            "frame": frame_ref, "region": region, "owner": owner, "tag": tag, "added": added,
            "source": kind, "detector": detector,
            "binding": binding, "answer": None if human is None else human["ref"],
            "effect": "unknown" if decision == "unknown" else (
                "better" if added == (decision == "yes") else "worse"
            ),
        }


def record_trial(db, access, baseline, candidate, *, frame_versions, vocabulary_bytes,
                 conditions, read_artifact):
    """Persist a comparison of actual search outputs, freezing the feedback basis."""
    run = data._bound_run(db, access, ("memory",))
    if baseline == candidate:
        raise ContractError("Нужны две разные попытки")
    snapshot = data.search_snapshot(db, access.split_id)
    profile = store.profile(db, run["profile_id"])
    if not isinstance(vocabulary_bytes, bytes) or (
        sha256(vocabulary_bytes).hexdigest() != snapshot["vocabulary_sha256"]
        or profile["profile"]["tagger"]["labels_sha256"] != snapshot["vocabulary_sha256"]
    ):
        raise ContractError("Словарь не соответствует поисковому запуску")
    vocabulary = _vocabulary(vocabulary_bytes)
    frames = {frame["id"]: ref for frame, ref in data._eligible_frames(db, access.split_id, "search")}
    if set(frame_versions) - set(frames.values()):
        raise data.AccessDenied("Версии содержат кадры вне поискового снимка")
    bindings = {}
    for ref, (image, version) in frame_versions.items():
        _case(db, access, ref, image, version, "", "version")
        bindings[ref] = (image, version)
    left, left_meta, before = _worker_result(db, run, baseline, frames, read_artifact)
    right, right_meta, after = _worker_result(db, run, candidate, frames, read_artifact)
    if left["status"] != "completed" or left_meta["versions"] != right_meta["versions"]:
        raise ContractError("Нужна законченная база на тех же версиях входов")
    if json.loads(right_meta["versions"]) != run["versions"]:
        raise ContractError("Версии попыток не соответствуют запуску")
    detectors = {row["name"]: row["kind"] for row in profile["profile"]["detectors"]}
    records, unmatched = [], 0
    for name in sorted(before.keys() & after.keys()):
        ref = frames[name]
        binding = bindings.get(ref)
        records.extend(_diff(db, ref, binding, "", "", before[name]["merged_tags"],
                             after[name]["merged_tags"], detectors, vocabulary))
        regions = {} if binding is None else json.loads(db.execute(
            "SELECT state FROM versions WHERE id=?", (binding[1],)
        ).fetchone()[0]).get("regions", {})
        old_regions = _matched_regions(before[name], regions)
        new_regions = _matched_regions(after[name], regions)
        unmatched += sum(len(items) for side in (before[name], after[name])
                         for items in side.get("regions", {}).values()) - 2 * len(old_regions.keys() & new_regions.keys())
        for key in sorted(old_regions.keys() & new_regions.keys()):
            old_source, old = old_regions[key]
            new_source, new = new_regions[key]
            owner = regions[key].get("parent_key") or ""
            records.extend(_diff(db, ref, binding, key, owner, old, new, detectors, vocabulary,
                                 old_source if old_source == new_source else "mixed"))
    frozen = {
        "snapshot": run["snapshot_digest"], "profile": profile["digest"], "versions": run["versions"],
        "model_bindings": _models(profile["profile"]),
        "metric": digest(run["metric"]), "vocabulary": snapshot["vocabulary_sha256"],
        "conditions": _conditions(conditions), "bindings": bindings, "status": right["status"],
        "profiles": [left_meta["profile_digest"], right_meta["profile_digest"]],
        "costs": {"baseline": _cost(left), "candidate": _cost(right)},
        "coverage": {"expected": len(frames), "baseline": len(before), "candidate": len(after),
                     "paired": len(before.keys() & after.keys()), "unmatched_regions": unmatched},
        "targets": sorted(set(run["hypothesis"]["targets"]["tags"]) & vocabulary),
        "target_sources": sorted({detectors[name] for name in run["hypothesis"]["targets"]["detectors"]
                                  if name in detectors}),
        "target_detectors": [name for name in run["hypothesis"]["targets"]["detectors"] if name in detectors],
    }
    basis = digest([frozen, records])
    existing = db.execute(
        """SELECT ref FROM optimizer_memory_trials WHERE run=? AND baseline=? AND candidate=? AND basis=?""",
        (run["id"], baseline, candidate, basis)
    ).fetchone()
    if existing is not None:
        return existing["ref"]
    ref = uuid4().hex
    db.execute(
        """INSERT INTO optimizer_memory_trials(ref,run,baseline,candidate,basis,body) VALUES(?,?,?,?,?,?)""",
        (ref, run["id"], baseline, candidate, basis, canonical(frozen))
    )
    db.executemany(
        """INSERT INTO optimizer_memory_deltas(trial,frame,region,tag,source,body) VALUES(?,?,?,?,?,?)""",
        ((ref, row["frame"], row["region"], row["tag"], row["source"], canonical(row)) for row in records)
    )
    return ref


def _trial_rows(db, access):
    """Keep the original authorization and reject a trial if any input is hidden."""
    data._bound_run(db, access, ("memory",))
    frames = {ref: frame for frame, ref in data._eligible_frames(db, access.split_id, "search")}
    for row in db.execute(
        """SELECT * FROM optimizer_memory_trials WHERE run=?
        AND rowid IN (SELECT max(rowid) FROM optimizer_memory_trials WHERE run=?
                      GROUP BY baseline,candidate) ORDER BY rowid DESC""",
        (access.run_id, access.run_id),
    ):
        frozen = json.loads(row["body"])
        deltas = [json.loads(value["body"]) for value in db.execute(
            """SELECT body FROM optimizer_memory_deltas WHERE trial=? ORDER BY frame,region,tag""",
            (row["ref"],),
        )]
        if set(frozen["bindings"]) <= frames.keys() and all(delta["frame"] in frames for delta in deltas):
            yield row, frozen, deltas, frames


def _changed(db, run, conditions, frozen, deltas):
    profile = store.profile(db, run["profile_id"])
    snapshot = store.snapshot(db, run["snapshot_digest"])["snapshot"]
    expected = {
        "snapshot": run["snapshot_digest"], "profile": profile["digest"],
        "metric": digest(run["metric"]), "vocabulary": snapshot["vocabulary_sha256"],
    }
    changed = {key for key, value in expected.items() if value != frozen[key]}
    if _models(profile["profile"]) != frozen["model_bindings"]:
        changed.add("models")
    for key in ("models", "rules", "code", "metric_policy"):
        if (run["versions"] or {}).get(key) != frozen["versions"].get(key):
            changed.add(key)
    for key, value in conditions.items():
        if value != frozen["conditions"][key]:
            changed.add(key)
    for image, version in frozen["bindings"].values():
        (head,) = db.execute("SELECT head FROM images WHERE id=?", (image,)).fetchone()
        if head is not None and head != version:
            changed.add("frame_version")
    for row in deltas:
        if row["binding"] is not None:
            head = _human_head(db, (*row["binding"], row["region"], row["owner"], row["tag"]))
            if (None if head is None else head["ref"]) != row["answer"]:
                changed.add("feedback")
                break
    return sorted(changed)


def _independent(deltas, frames, groups):
    counts = {key: set() for key in ("better", "worse", "unknown")}
    for row in deltas:
        pixel = frames[row["frame"]]["pixel_sha256"]
        counts[row["effect"]].add(groups[pixel])
    return counts


def _outcome(frozen, deltas):
    if frozen["status"] != "completed":
        return "failed"
    # Local region deltas remain evidence, without adding the same decision to
    # the whole-frame result a second time.
    effects = [row["effect"] for row in deltas if not row["region"]]
    net = effects.count("better") - effects.count("worse")
    return "improved" if net > 0 else "regressed" if net < 0 else "inconclusive"


def search_trials(db, access, *, conditions, history=(), tag=None, source=None, detector=None,
                  frame_ref=None, outcome=None, limit=20):
    """Safe search projection. History contexts require separate server authorization."""
    run = data._bound_run(db, access, ("memory",))
    condition_ids = _conditions(conditions)
    tag = None if tag is None else _tag(tag)
    if detector is not None:
        detector = _text(detector)
    if (source not in (None, "full", "yolo", "sam", "mixed", "unknown")
            or outcome not in (None, "improved", "regressed", "inconclusive", "failed")
            or type(limit) is not int or not 1 <= limit <= 100):
        raise ContractError("Недопустимый фильтр памяти")
    selected = None if frame_ref is None else data.resolve_frame(db, access, frame_ref)
    trials = []
    frames_for_groups = [] if selected is None else [selected]
    for context in dict.fromkeys((access, *history)):
        data._require_access(context, ("memory",))
        try:
            rows = list(_trial_rows(db, context))
        except (data.AccessDenied, data.SplitError):
            # A former search split can cease to be fully visible. Do not retain
            # its rows, aggregates, links or even its result count.
            continue
        trials.extend(rows)
        if rows:
            frames_for_groups.extend(rows[0][3].values())
    groups = {
        frame["pixel_sha256"]: group
        for group, frames, _ in data._groups(db, frames_for_groups)
        for frame in frames
    }
    group_filter = None if selected is None else groups[selected["pixel_sha256"]]
    counters = {key: set() for key in ("better", "worse", "unknown")}
    items = []
    for row, frozen, deltas, frames in trials:
        if group_filter is not None and not any(
            groups[frame["pixel_sha256"]] == group_filter for frame in frames.values()
        ):
            continue
        matches = [
            delta for delta in deltas
            if (tag is None or delta["tag"] == tag)
            and (source is None or delta["source"] == source)
            and (detector is None or delta["detector"] == detector)
            and (group_filter is None or groups[frames[delta["frame"]]["pixel_sha256"]] == group_filter)
        ]
        if not matches and (
            (tag is not None and tag not in frozen["targets"])
            or (source is not None and source not in frozen["target_sources"])
            or (detector is not None and detector not in frozen["target_detectors"])
        ):
            continue
        label = _outcome(frozen, deltas)
        if outcome is not None and label != outcome:
            continue
        changed = _changed(db, run, condition_ids, frozen, deltas)
        independent = _independent(matches, frames, groups)
        if not changed:
            for key, keys in independent.items():
                counters[key].update(keys)
        if len(items) >= limit:
            continue
        matching_keys = {(delta["frame"], delta["region"], delta["tag"]) for delta in matches}
        items.append({
            "trial_ref": row["ref"], "outcome": label, "comparable": not changed, "changed": changed,
            "costs": frozen["costs"], "coverage": frozen["coverage"],
            "independent_examples": {key: len(keys) for key, keys in independent.items()},
            # A selected tag must not remove counterexamples from the same
            # experiment. Region paths, owners and raw evidence stay internal.
            "deltas": [
                {key: delta[key] for key in ("frame", "tag", "added", "source", "effect")}
                | {"scope": "region" if delta["region"] else "frame",
                   "matches_query": (delta["frame"], delta["region"], delta["tag"]) in matching_keys}
                for delta in deltas
            ],
        })
    return {"items": items, "independent_examples": {key: len(keys) for key, keys in counters.items()}}


def trial_details(db, access, ref):
    """Authorized internal drill-down for Manager; not an agent projection."""
    data._bound_run(db, access, ("review",))
    frames = {key for _, key in data._eligible_frames(db, access.split_id, "search")}
    row = db.execute("SELECT * FROM optimizer_memory_trials WHERE ref=? AND run=?",
                     (ref, access.run_id)).fetchone()
    if row is None:
        raise data.AccessDenied("Сравнение недоступно")
    deltas = [json.loads(value["body"]) for value in db.execute(
        "SELECT body FROM optimizer_memory_deltas WHERE trial=? ORDER BY frame,region,tag", (ref,)
    )]
    body = json.loads(row["body"])
    if not set(body["bindings"]) <= frames or any(delta["frame"] not in frames for delta in deltas):
        raise data.AccessDenied("Сравнение недоступно")
    return {"baseline": row["baseline"], "candidate": row["candidate"], "conditions": body, "deltas": deltas}


class OptimizerMemory:
    """Manager transaction boundary; contexts and user actions come from the server."""

    def __init__(self, catalog):
        self.catalog = catalog

    def record_user(self, access, frame_ref, **values):
        with self.catalog.open(True) as db:
            return record_user(db, access, frame_ref, **values)

    def import_tag_delta(self, access, frame_ref, **values):
        with self.catalog.open(True) as db:
            return import_tag_delta(db, access, frame_ref, **values)

    def import_model(self, access, frame_ref, **values):
        with self.catalog.open(True) as db:
            return import_model(db, access, frame_ref, **values)

    def link_journal(self, access, frame_ref, **values):
        with self.catalog.open(True) as db:
            return link_journal(db, access, frame_ref, **values)

    def feedback_history(self, access, frame_ref, **case):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            return feedback_history(db, access, frame_ref, **case)

    def feedback_cases(self, access, frame_ref, **case):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            return feedback_cases(db, access, frame_ref, **case)

    def _read_queue_receipt(self, value):
        root = self.catalog.data / "optimizer-queue"
        path = Path(value)
        if (path.parent.parent != root or path.name != "receipt.json"
                or not data.REF_PATTERN.fullmatch(path.parent.name)
                or path.resolve(strict=True) != path):
            raise data.AccessDenied("Квитанция находится вне хранилища очереди")
        return path.read_bytes()

    def record_trial(self, access, baseline, candidate, **inputs):
        inputs.setdefault("read_artifact", self._read_queue_receipt)
        with self.catalog.open(True) as db:
            return record_trial(db, access, baseline, candidate, **inputs)

    def search(self, access, **filters):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            return search_trials(db, access, **filters)

    def trial_details(self, access, ref):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            return trial_details(db, access, ref)
