"""Model-free scoring and the trusted one-shot evaluator for an optimizer final."""

import csv
import json
from hashlib import sha256
from io import StringIO
from time import monotonic

from Scripts.metric_math import F1_DEFINITION, METRIC_EPSILON, harmonic_f1, prec_recall
from Scripts.tag_names import parse_tags

from . import optimizer_data as data, optimizer_store as store
from .optimizer_contract import (
    METRIC_DIRECTIONS, METRIC_POLICY_VERSION, ContractError, apply_changes, canonical,
    digest, profile_digest, validate_candidate, validate_metric, validate_versions,
)

EVALUATOR_VERSION = "optimizer-evaluation-v1"


def _tags(value):
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(tag, str) or not tag.strip() or any(c in tag for c in ",\r\n\0")
        for tag in value
    ):
        raise ContractError("Ожидался список отдельных тегов")
    return set(parse_tags(value))


def _index(rows, key):
    indexed = {}
    for row in rows:
        identity = key(row)
        if identity in indexed:
            raise ContractError("Повторяющийся идентификатор оценки")
        indexed[identity] = row
    return indexed


def _identity(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ContractError("Недопустимый идентификатор оценки")
    return value


def _scope(row):
    frame = _identity(row["frame"])
    region, owner = row.get("region"), row.get("owner")
    if region is None and owner is not None:
        raise ContractError("Владелец допустим только у региона")
    if region is not None:
        _identity(region)
    if owner is not None:
        _identity(owner)
    return frame, region, owner


def partial_feedback(baseline, candidate, decisions):
    """Classify changes on human-reviewed frame/region/tag pairs; no full metrics."""
    before = _index(baseline, _scope)
    after = _index(candidate, _scope)
    latest = {}
    seen = {}
    for row in decisions:
        if row["source"] != "user":
            continue
        order = row["order"]
        if type(order) is not int or order < 0 or row["decision"] not in ("yes", "no", "unclear"):
            raise ContractError("Недопустимое решение пользователя")
        (tag,) = _tags([row["tag"]])
        key = (*_scope(row), tag)
        if seen.setdefault((key, order), row["decision"]) != row["decision"]:
            raise ContractError("Конфликт решений пользователя с одинаковым порядком")
        previous = latest.get(key)
        if previous is None or order > previous[0]:
            latest[key] = (order, row["decision"])

    sides = [{key: _tags(row["tags"]) for key, row in side.items()} for side in (before, after)]
    result = {"better": [], "worse": [], "unknown": [], "unprocessed": []}
    for key in sorted(set(before) | set(after) | {value[:3] for value in latest},
                      key=lambda key: tuple(value or "" for value in key)):
        if any(key not in side for side in sides):
            result["unprocessed"].append(dict(zip(("frame", "region", "owner"), key)))
            continue
        left, right = (side[key] for side in sides)
        for tag in sorted(left ^ right):
            decision = latest.get((*key, tag), (None, "unclear"))[1]
            bucket = "unknown" if decision == "unclear" else (
                "better" if (tag in right) == (decision == "yes") else "worse"
            )
            result[bucket].append(dict(zip(
                ("frame", "region", "owner", "tag", "decision", "change"),
                (*key, tag, decision, "added" if tag in right else "removed"),
            )))
    return result


def _metrics(tp, fp, fn):
    precision, recall = prec_recall(tp, fp, fn)
    return {"precision": precision, "recall": recall, "f1_score": harmonic_f1(precision, recall),
            "TP": tp, "FP": fp, "FN": fn}


def score_complete(references, predictions, vocabulary):
    """Score validated, exhaustive rows on a single fixed vocabulary."""
    truth = _index(references, lambda row: _identity(row["id"]))
    predicted = _index(predictions, lambda row: _identity(row["id"]))
    known = _tags(list(vocabulary))
    if not truth or not known or set(predicted) - set(truth):
        raise ContractError("Пустой эталон/словарь или предсказание без эталона")
    reference_tags = {key: _tags(row["tags"]) for key, row in truth.items()}
    # Missing rows are not equivalent to successful empty predictions for coverage.
    prediction_tags = {key: _tags(row["tags"]) for key, row in predicted.items()}
    actual = {key: tags & known for key, tags in prediction_tags.items()}
    expected = {key: tags & known for key, tags in reference_tags.items()}
    by_tag = {}
    by_sample = {}
    for key, wanted in expected.items():
        got = actual.get(key, set())
        by_sample[key] = _metrics(len(wanted & got), len(got - wanted), len(wanted - got))
        for tags, index in ((wanted & got, 0), (got - wanted, 1), (wanted - got, 2)):
            for tag in tags:
                by_tag.setdefault(tag, [0, 0, 0])[index] += 1
    precision = sum(row["precision"] for row in by_sample.values()) / len(expected)
    recall = sum(row["recall"] for row in by_sample.values()) / len(expected)
    return {
        "Precision": precision, "Recall": recall, "F1-score": harmonic_f1(precision, recall),
        **{key: sum(row[key] for row in by_sample.values()) for key in ("TP", "FP", "FN")},
        "expected": len(expected), "processed": len(actual), "coverage": len(actual) / len(expected),
        "missing_ids": sorted(set(expected) - set(actual)),
        "epsilon": METRIC_EPSILON, "metric_policy_version": METRIC_POLICY_VERSION,
        "F1_definition": F1_DEFINITION, "by_sample": by_sample,
        "by_tag": {tag: _metrics(*counts) for tag, counts in sorted(by_tag.items())},
        "out_of_vocabulary": {
            "reference": {key: sorted(tags - known) for key, tags in reference_tags.items() if tags - known},
            "prediction": {key: sorted(tags - known) for key, tags in prediction_tags.items() if tags - known},
        },
    }


def _regions(rows):
    return _index(rows, lambda row: _identity(row["id"]))


def _reference(raw):
    """Plain UTF-8 TXT, or JSON with explicit stable region reference identities."""
    text = raw.decode("utf-8-sig")
    if not text.lstrip().startswith("{"):
        return {"tags": parse_tags(text), "regions": None}
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {"tags", "regions"}:
        raise ContractError("Недопустимый формат регионального эталона")
    _tags(value["tags"])
    if value["regions"] is not None:
        for region in _regions(value["regions"]).values():
            _tags(region["tags"])
    return value


def _score_regions(references, predictions, vocabulary):
    annotated = [row for row in references if row["regions"] is not None]
    wanted, got, unmatched = [], [], []
    for row in annotated:
        frame_id = row["id"]
        regions = _regions(row["regions"])
        matched = _regions(predictions.get(frame_id, {}).get("regions", ()))
        for key, region in regions.items():
            identity = canonical([frame_id, key])
            wanted.append({"id": identity, "tags": region["tags"]})
            if key in matched:
                got.append({"id": identity, "tags": matched[key]["tags"]})
        unmatched.extend([frame_id, key] for key in sorted(set(matched) - set(regions)))
    return {
        "status": "measured" if wanted else "unmeasured",
        "annotated_frames": len(annotated),
        "unmatched_predictions": unmatched,
        "anchored_tag_metrics": score_complete(wanted, got, vocabulary) if wanted else None,
    }


def _vocabulary(raw):
    rows = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    if not rows or any(row.get("category") not in {"0", "4", "9"} for row in rows):
        raise ContractError("Недопустимый словарь selected_tags.csv")
    names = [row.get("name") for row in rows if row["category"] in {"0", "4"}]
    tags = _tags(names)
    if not tags or len(tags) != len(names):
        raise ContractError("Пустой словарь или повторяющийся тег")
    return tags


def _decision(policy, scores, groups):
    reasons = []
    if groups < policy["min_samples"]:
        reasons.append({"kind": "insufficient_independent_groups"})
    for name, result in scores.items():
        if result["coverage"] < policy["min_coverage"]:
            reasons.append({"kind": "coverage", "branch": name})
    comparisons = {}
    for baseline in ("full", "regional_base"):
        improvements = {
            key: (scores["candidate"][key] - scores[baseline][key])
            * (1 if direction == "maximize" else -1)
            for key, direction in METRIC_DIRECTIONS.items()
        }
        comparisons[baseline] = improvements
        change = improvements[policy["metric"]]
        if change <= 0 or change < policy["min_improvement"]:
            reasons.append({"kind": "improvement", "branch": baseline, "metric": policy["metric"]})
        for key, maximum in policy["allowed_regressions"].items():
            if improvements[key] < -maximum:
                reasons.append({"kind": "regression", "branch": baseline, "metric": key})
    return comparisons, reasons


def _pin(db, access, attempt_id):
    run = data._bound_run(db, access, ("evaluation",))
    split = data._split(db, access.split_id)
    if db.execute("SELECT 1 FROM optimizer_split_reveals WHERE split=?", (access.split_id,)).fetchone():
        raise data.AccessDenied("Закрытая часть уже раскрыта")
    if db.execute("SELECT 1 FROM optimizer_evaluation_finals WHERE split=?", (access.split_id,)).fetchone():
        raise data.AccessDenied("Финальный кандидат уже зафиксирован")
    if db.execute(
        """SELECT 1 FROM optimizer_run_attempts l JOIN optimizer_attempts a ON a.id=l.attempt
        JOIN optimizer_run_splits b ON b.run=l.run
        WHERE b.split=? AND a.status IN ('reserved','running','unknown') LIMIT 1""", (access.split_id,)
    ).fetchone():
        raise data.AccessDenied("Поиск ещё не завершён или исход попытки неизвестен")
    row = db.execute(
        """SELECT a.changes,r.profile_digest,r.versions,r.snapshot_digest
        FROM optimizer_run_attempts l JOIN optimizer_attempts a ON a.id=l.attempt
        JOIN optimizer_repeats r ON r.attempt=a.id
        WHERE l.run=? AND a.id=? AND a.status='completed' AND r.state='completed'""",
        (access.run_id, attempt_id),
    ).fetchone()
    if row is None:
        raise data.AccessDenied("Нужна завершённая поисковая попытка этого запуска")
    versions = validate_versions(run["versions"])
    if versions != json.loads(row["versions"]) or run["snapshot_digest"] != row["snapshot_digest"]:
        raise data.AccessDenied("Входы финального кандидата не совпадают с запуском")
    baseline = store.profile(db, run["profile_id"])
    regional = baseline["profile"]
    changes = validate_candidate(json.loads(row["changes"]), run["bounds"], regional)
    candidate = apply_changes(regional, changes)
    if profile_digest(candidate) != row["profile_digest"] or profile_digest(regional) != baseline["digest"]:
        raise data.AccessDenied("Профиль не соответствует зафиксированной попытке")
    full = dict(regional, detectors=[dict(detector, enabled=False) for detector in regional["detectors"]])
    frozen = {
        "evaluator": EVALUATOR_VERSION, "run": access.run_id, "attempt": attempt_id,
        "closed_snapshot": split["closed_snapshot"], "manifest": split["manifest_digest"],
        "search_snapshot": run["snapshot_digest"], "plan": run["plan_digest"],
        "profiles": {"full": full, "regional_base": regional, "candidate": candidate},
        "metric": validate_metric(run["metric"]), "budget": run["budget"], "versions": versions,
    }
    db.execute(
        """INSERT INTO optimizer_evaluation_finals(split,run,attempt,digest,body) VALUES(?,?,?,?,?)""",
        (access.split_id, access.run_id, attempt_id, digest(frozen), canonical(frozen)),
    )
    return profile_digest(candidate)


def _execution_rows(result, profile, selection, versions):
    if (result["profile_digest"] != profile_digest(profile)
            or validate_versions(result["versions"]) != versions):
        raise ContractError("Исполнитель вернул другой профиль или версии входов")
    allowed = {row["id"]: row["image_sha256"] for row in selection}
    rows = _index(result["frames"], lambda row: _identity(row["id"]))
    for key, row in rows.items():
        if key not in allowed or row["image_sha256"] != allowed[key]:
            raise ContractError("Исполнитель вернул результат для другого изображения")
        if type(row["complete"]) is not bool:
            raise ContractError("Не указан статус обработки")
        if row["complete"]:
            _tags(row["tags"])
            for region in _regions(row.get("regions", ())).values():
                _tags(region["tags"])
    return {key: row for key, row in rows.items() if row["complete"]}


def executor_predictor(executor, *, read_versions, mode="reuse", match_regions=None):
    """Adapt an isolated CandidateExecutor using observed worker versions."""
    def predict(profile, selection, load_image, expected_versions):
        if validate_versions(read_versions()) != expected_versions:
            raise ContractError("Версии ресурсов исполнителя не совпадают с запуском")
        # CandidateExecutor reads each path itself and verifies the same frozen
        # file digest before parsing; injected predictors can use load_image.
        result = executor.run(profile, selection, mode=mode)
        observed_versions = validate_versions(read_versions())
        if observed_versions != expected_versions:
            raise ContractError("Ресурсы исполнителя изменились во время оценки")
        checksums = {row["id"]: row["image_sha256"] for row in selection}
        frames = []
        for key, row in result["frames"].items():
            tags = row.get("merged_tags", {})
            frame = {
                "id": key, "image_sha256": checksums.get(key), "complete": row["complete"],
                "tags": list(tags.get("general", {})) + list(tags.get("character", {})),
            }
            if row["complete"] and match_regions is not None:
                frame["regions"] = match_regions(key, row.get("regions", {}))
            frames.append(frame)
        return {
            "profile_digest": result["plan"]["profile_digest"],
            "versions": observed_versions, "frames": frames,
        }

    return predict


class OptimizerEvaluator:
    """Only trusted Manager code may construct the access context or predictor."""

    def __init__(self, catalog):
        self.catalog = catalog

    def pin_final(self, access, attempt_id):
        """Freeze one completed attempt before any access to closed inputs."""
        with self.catalog.open(True) as db:
            return _pin(db, access, attempt_id)

    def evaluate(self, access, *, load_image, load_label, vocabulary_bytes, predict):
        """Claim once, then evaluate all three branches on identical selected inputs."""
        split_id = data._require_access(access, ("evaluation",))
        images, labels = {}, {}

        def capture(cache, loader):
            def read(identity):
                raw = loader(identity)
                cache[identity] = raw
                return raw
            return read

        with self.catalog.open(True) as db:
            pin = db.execute(
                "SELECT body,digest FROM optimizer_evaluation_finals WHERE split=? AND run=?",
                (split_id, access.run_id),
            ).fetchone()
            if pin is None:
                raise data.AccessDenied("Финальный кандидат не зафиксирован в этом запуске")
            frozen = json.loads(pin["body"])
            split = data._split(db, split_id)
            manifest = json.loads(split["body"])
            if not isinstance(vocabulary_bytes, bytes) or (
                sha256(vocabulary_bytes).hexdigest() != manifest["vocabulary_sha256"]
            ):
                raise ContractError("Словарь не соответствует закрытому снимку")
            profile_vocab = frozen["profiles"]["regional_base"]["tagger"]["labels_sha256"]
            if profile_vocab != manifest["vocabulary_sha256"]:
                raise ContractError("Словарь оценки не соответствует словарю зафиксированного профиля")
            vocabulary = _vocabulary(vocabulary_bytes)
            snapshot = data._claim_closed_snapshot(
                db, access, load_image=capture(images, load_image), load_label=capture(labels, load_label)
            )
            representatives = {frame["id"] for frame in snapshot["frames"]}
            groups = len({
                row["group_key"] for row in db.execute(
                    "SELECT frame_id,group_key FROM optimizer_split_frames WHERE split=? AND part='closed'",
                    (split_id,),
                ) if row["frame_id"] in representatives
            })

        # The reveal committed before any predictor sees the inputs. A failure
        # or interrupted process cannot reopen this split or choose a new final.
        report = {"evaluator": EVALUATOR_VERSION, "metric_policy": METRIC_POLICY_VERSION,
                  "final": pin["digest"], "independent_groups": groups, "eligible": False}
        try:
            self._evaluate_claim(frozen, snapshot, vocabulary, groups, images, labels, predict, report)
        except Exception as exc:
            report["status"] = "failed"
            report["reasons"] = [{"kind": "evaluation_error", "error_type": type(exc).__name__}]
            report["eligible"] = False
        with self.catalog.open(True) as db:
            db.execute("INSERT INTO optimizer_evaluation_reports(split,body) VALUES(?,?)",
                       (split_id, canonical(report)))
        return report

    @staticmethod
    def _evaluate_claim(frozen, snapshot, vocabulary, groups, images, labels, predict, report):
        frames = snapshot["frames"]
        if any(frame["label_status"] != "verified" for frame in frames):
            report.update(status="research_only", reasons=[{"kind": "incomplete_reference"}])
            return
        references = [dict(_reference(labels[frame["id"]]), id=frame["id"]) for frame in frames]
        selection = [{key: frame[key] for key in ("id", "image_sha256")} for frame in frames]
        selected_images = {row["id"]: images[row["id"]] for row in selection}
        scores, regions = {}, {}
        started = monotonic()
        for name in ("full", "regional_base", "candidate"):
            profile, versions = frozen["profiles"][name], frozen["versions"]
            predictions = {}
            if monotonic() - started < frozen["budget"]["max_seconds"]:
                try:
                    result = predict(json.loads(canonical(profile)), [dict(row) for row in selection],
                                     selected_images.__getitem__, json.loads(canonical(versions)))
                except ContractError:
                    raise
                except (OSError, RuntimeError) as exc:
                    report.setdefault("branch_failures", {})[name] = type(exc).__name__
                else:
                    predictions = _execution_rows(result, profile, selection, versions)
            scores[name] = score_complete(references, list(predictions.values()), vocabulary)
            regions[name] = _score_regions(references, predictions, vocabulary)
        elapsed = monotonic() - started
        comparisons, reasons = _decision(frozen["metric"], scores, groups)
        if elapsed > frozen["budget"]["max_seconds"]:
            reasons.append({"kind": "time_budget"})
        report.update(status="evaluated", eligible=not reasons, scores=scores, regional=regions,
                      comparisons=comparisons, reasons=reasons, elapsed_seconds=elapsed)

    def report(self, access):
        """Internal diagnostic report. Do not serialize it to agent-facing APIs."""
        split_id = data._require_access(access, ("evaluation",))
        with self.catalog.open() as db:
            row = db.execute(
                """SELECT r.body FROM optimizer_evaluation_finals f
                LEFT JOIN optimizer_evaluation_reports r ON r.split=f.split
                WHERE f.split=? AND f.run=?""", (split_id, access.run_id)
            ).fetchone()
            if row is None:
                raise data.AccessDenied("Отчёт недоступен")
            return None if row["body"] is None else json.loads(row["body"])
