"""Trusted split construction and the shared optimizer data boundary."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from struct import pack
from uuid import uuid4

from .optimizer_contract import (
    ContractError,
    canonical,
    digest,
    snapshot_digest,
    validate_candidate,
    validate_snapshot,
)

# File digests from the staged pilot fixation. Register the corresponding
# decoded pixel identities before using independent splits.
REVEALED_PILOT_IMAGE_SHA256 = frozenset({
    "ef9af482786df286545d77215dae0d8dd620c695c47179a8946b90a39b00956c",
    "4cfa15b18c9fddaae2e0ae0136ea449f981ad0e76a475066984cbaf876c8858e",
    "b6c47652275e355184f34d8e5c64f6c3dc4defe6eea151a7fad8f3e9fcee0d12",
    "a3ddf94d9156525f34aebcb900383664d6f30f02395125f7b119a499ce1b90cd",
})
PARTS = ("search", "closed", "analysis")
SEARCH_SURFACES = ("api", "memory", "queue", "search")
REF_PATTERN = re.compile(r"[0-9a-f]{32}")
SHA_PATTERN = re.compile(r"[0-9a-f]{64}")
LINK_PATTERN = re.compile(r"[/\\:@%]|\.\.|[\x00-\x1f]")
TOKENS = (
    ("image", "image_sha256"),
    ("pixel", "pixel_sha256"),
    ("label", "label_sha256"),
    ("group", "group"),
)


class SplitError(ContractError):
    """Data cannot be used as an independent split."""


class AccessDenied(ValueError):
    """The operation is unavailable in this access context."""


@dataclass(frozen=True)
class AccessContext:
    """Create on the server after authorizing a split (and, for queue, a run)."""

    surface: str
    split_id: str
    run_id: str | None = None

    def __post_init__(self):
        if self.surface not in (*SEARCH_SURFACES, "analysis", "evaluation", "review"):
            raise AccessDenied("Неизвестный контекст доступа")
        if not isinstance(self.split_id, str) or not REF_PATTERN.fullmatch(self.split_id):
            raise AccessDenied("Раздел недоступен")


def image_identity(raw):
    """Hash the exact input and its EXIF-oriented, decoded RGBA raster."""
    from PIL import Image, ImageOps

    if not isinstance(raw, bytes):
        raise SplitError("Загрузчик должен вернуть байты изображения")
    with Image.open(BytesIO(raw)) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise SplitError("Ожидалось изображение с одним кадром")
        with ImageOps.exif_transpose(image) as oriented, oriented.convert("RGBA") as raster:
            width, height = raster.size
            pixels = sha256(b"optimizer-rgba-v1\0" + pack(">II", width, height))
            pixels.update(raster.tobytes())
    return {
        "image_sha256": sha256(raw).hexdigest(),
        "pixel_sha256": pixels.hexdigest(),
        "width": width,
        "height": height,
    }


def verify_pixels(snapshot, load_image):
    """Use a trusted loader resolving frame IDs in an authorized data source."""
    normalized = validate_snapshot(snapshot)
    for frame in normalized["frames"]:
        actual = image_identity(load_image(frame["id"]))
        for key, value in actual.items():
            if frame.get(key) is not None and frame[key] != value:
                raise SplitError("Содержимое или размер зафиксированного изображения изменились")
        frame.update(actual)
    return normalized


def register_pilot_pixels(db, originals):
    """Register trusted original bytes, checking all four fixation file digests."""
    identities = [image_identity(raw) for raw in originals]
    if {item["image_sha256"] for item in identities} != REVEALED_PILOT_IMAGE_SHA256:
        raise SplitError("Нужны все оригиналы зафиксированных кадров пилота")
    _register_pixels(db, identities)


def register_legacy_pixels(db, originals):
    """Backfill legacy search identities from exact recorded source bytes."""
    known = {
        frame["image_sha256"]
        for (body,) in _legacy_snapshots(db)
        for frame in json.loads(body)["frames"]
    }
    identities = [image_identity(raw) for raw in originals]
    if any(item["image_sha256"] not in known for item in identities):
        raise SplitError("Оригинал не соответствует снимкам старых запусков")
    _register_pixels(db, identities)


def _register_pixels(db, identities):
    for item in identities:
        image, pixel = item["image_sha256"], item["pixel_sha256"]
        db.execute(
            """INSERT INTO optimizer_verified_pixels(image,pixel) SELECT ?,?
            WHERE NOT EXISTS(SELECT 1 FROM optimizer_verified_pixels WHERE image=?)""",
            (image, pixel, image),
        )


def _tokens(frame):
    return {(kind, frame[key]) for kind, key in TOKENS if frame.get(key) is not None}


def _registry(db):
    pilot = dict(db.execute("SELECT image,pixel FROM optimizer_verified_pixels"))
    if not REVEALED_PILOT_IMAGE_SHA256 <= pilot.keys():
        raise SplitError("Не зарегистрированы пиксельные идентичности кадров пилота")
    revealed = {(kind, value) for kind, value in db.execute(
        "SELECT kind,content_hash FROM optimizer_revealed"
    )}
    for image in REVEALED_PILOT_IMAGE_SHA256:
        revealed.update({("image", image), ("pixel", pilot[image])})
    return revealed


def assert_legacy_run_allowed(db, snapshot):
    """Keep the internal pre-split store usable, without a bypass after seal."""
    if db.execute("SELECT 1 FROM optimizer_splits LIMIT 1").fetchone():
        raise AccessDenied("Запуск должен быть привязан к поисковой части раздела")
    revealed = {(kind, value) for kind, value in db.execute(
        "SELECT kind,content_hash FROM optimizer_revealed"
    )}
    for image, pixel in db.execute("SELECT image,pixel FROM optimizer_verified_pixels"):
        if image in REVEALED_PILOT_IMAGE_SHA256:
            revealed.add(("pixel", pixel))
    revealed.update(("image", value) for value in REVEALED_PILOT_IMAGE_SHA256)
    if any(_tokens(frame) & revealed for frame in snapshot["frames"]):
        raise AccessDenied("Ранее раскрытые кадры доступны только для разбора")


def _legacy_snapshots(db):
    return db.execute(
        """SELECT DISTINCT s.body FROM optimizer_runs r
        JOIN optimizer_snapshots s ON s.digest=r.snapshot
        WHERE NOT EXISTS(SELECT 1 FROM optimizer_run_splits b WHERE b.run=r.id)"""
    )


def _historical(db):
    for row in db.execute(
        """SELECT f.frame_body, f.part, r.split IS NOT NULL AS revealed
        FROM optimizer_split_frames f LEFT JOIN optimizer_split_reveals r ON r.split=f.split"""
    ):
        part = "analysis" if row["part"] == "closed" and row["revealed"] else row["part"]
        yield _tokens(json.loads(row["frame_body"])), part
    # Legacy runs need trusted pixel identities too, even if they used a
    # different file encoding for the same frame.
    verified = dict(db.execute("SELECT image,pixel FROM optimizer_verified_pixels"))
    for (body,) in _legacy_snapshots(db):
        for frame in json.loads(body)["frames"]:
            pixel = verified.get(frame["image_sha256"])
            if pixel is None:
                raise SplitError("Не зарегистрированы пиксельные идентичности кадров старых запусков")
            frame["pixel_sha256"] = pixel
            yield _tokens(frame), "search"


def _groups(db, frames):
    """Connect current frames and historical aliases by typed identity tokens."""
    parents = {}

    def root(token):
        parents.setdefault(token, token)
        while parents[token] != token:
            parents[token] = parents[parents[token]]
            token = parents[token]
        return token

    def connect(tokens):
        first, *rest = sorted(tokens)
        for token in rest:
            parents[root(token)] = root(first)
        return first

    seen = [(connect(tokens), part) for tokens, part in _historical(db)]
    current = [(connect(_tokens(frame)), frame) for frame in frames]
    history = {}
    for token, part in seen:
        history.setdefault(root(token), set()).add(part)
    for token in _registry(db):
        history.setdefault(root(token), set()).add("analysis")
    groups = {}
    for token, frame in current:
        groups.setdefault(root(token), []).append(frame)
    for key, members in groups.items():
        group_key = digest(sorted(set().union(*map(_tokens, members))))
        yield group_key, members, history.get(key, set())


def _unique_pixels(frames):
    """Use one representative per pixel identity; reject contradictory labels."""
    unique = {}
    for frame in sorted(frames, key=lambda item: item["id"]):
        pixel = frame["pixel_sha256"]
        previous = unique.setdefault(pixel, frame)
        if (previous["label_status"], previous["label_sha256"]) != (
            frame["label_status"], frame["label_sha256"]
        ):
            raise SplitError("Одинаковые пиксели имеют противоречивую разметку")
    return list(unique.values())


def plan_split(db, snapshot, *, load_image, closed_fraction=0.5, seed=""):
    """Plan a split; the seed and source are selected on the trusted side."""
    if type(closed_fraction) not in (int, float) or not 0 < closed_fraction < 1:
        raise SplitError("closed_fraction должен быть между 0 и 1")
    if not isinstance(seed, str):
        raise SplitError("seed должен быть строкой")
    source = verify_pixels(snapshot, load_image)
    return _assign_groups(db, source, closed_fraction, seed)


def _assign_groups(db, source, closed_fraction, seed):
    """Internal: both callers have independently verified the normalized input."""
    _unique_pixels(source["frames"])
    groups = list(_groups(db, source["frames"]))
    if any("closed" in history for _, _, history in groups):
        raise SplitError("Связанная группа уже зафиксирована в нераскрытой закрытой части")
    eligible = [key for key, _, history in groups if not history]
    searchable = [key for key, _, history in groups if "analysis" not in history]
    count = min(max(1, round(len(eligible) * closed_fraction)), len(searchable) - 1)
    if count < 1 or not eligible:
        raise SplitError("Недостаточно независимых групп для поиска и оценки")
    closed = set(sorted(eligible, key=lambda key: digest([seed, key]))[:count])
    assignments = []
    for key, members, history in sorted(groups):
        part = "analysis" if "analysis" in history else "closed" if key in closed else "search"
        assignments.append((key, part, members))
    return source, assignments


def _subset(source, frames):
    return {
        "schema_version": 1,
        "vocabulary_sha256": source["vocabulary_sha256"],
        "frames": _unique_pixels(frames),
    }


def seal_split(db, snapshot, *, load_image, closed_fraction=0.5, seed="", author="local"):
    """Persist all memberships and a content-addressed closed subset atomically."""
    source, assignments = plan_split(
        db, snapshot, load_image=load_image, closed_fraction=closed_fraction, seed=seed
    )
    return _persist_split(db, source, assignments, author)


def _persist_split(db, source, assignments, author, *, parent=None, pod_evidence=None):
    """Internal writer for planned or operator-verified inherited assignments."""
    from .optimizer_store import save_snapshot

    split_id = uuid4().hex
    closed = [frame for _, part, frames in assignments if part == "closed" for frame in frames]
    closed_digest = save_snapshot(db, _subset(source, closed))["digest"]
    manifest = {
        "schema_version": 1,
        "source_digest": snapshot_digest(source),
        "vocabulary_sha256": source["vocabulary_sha256"],
        "closed_snapshot": closed_digest,
        "groups": [(key, part) for key, part, _ in assignments],
    }
    if parent is not None:
        manifest["parent"] = parent
    if pod_evidence is not None:
        manifest["pod_preparation"] = pod_evidence
    for key, part, frames in assignments:
        db.executemany(
            """INSERT INTO optimizer_split_frames(split,ref,frame_id,group_key,part,
            image_sha256,label_sha256,frame_body) VALUES(?,?,?,?,?,?,?,?)""",
            (
                (split_id, uuid4().hex, frame["id"], key, part, frame["image_sha256"],
                 frame["label_sha256"], canonical(frame))
                for frame in frames
            ),
        )
    db.execute(
        """INSERT INTO optimizer_splits(id,source_digest,closed_snapshot,manifest_digest,body,author)
        VALUES(?,?,?,?,?,?)""",
        (split_id, manifest["source_digest"], closed_digest, digest(manifest), canonical(manifest), author),
    )
    return split_id


def _split(db, split_id):
    row = db.execute("SELECT * FROM optimizer_splits WHERE id=?", (split_id,)).fetchone()
    if row is None:
        raise AccessDenied("Раздел недоступен")
    manifest = json.loads(row["body"])
    if "pod_preparation" in manifest:
        from .pod_preparation import check_seal

        check_seal(db, row, manifest)
    return row


def _frames(db, split_id, part):
    return [
        (json.loads(row["frame_body"]), row["ref"])
        for row in db.execute(
            """SELECT frame_body,ref FROM optimizer_split_frames
            WHERE split=? AND part=? ORDER BY frame_id""", (split_id, part)
        )
    ]


def _eligible_frames(db, split_id, part):
    rows = _frames(db, split_id, part)
    # Re-check historical relationships, including reveals recorded after seal.
    allowed = {
        frame["id"]
        for _, frames, history in _groups(db, [frame for frame, _ in rows])
        if "closed" not in history and (part == "analysis" or "analysis" not in history)
        for frame in frames
    }
    unique = _unique_pixels([frame for frame, _ in rows if frame["id"] in allowed])
    ids = {frame["id"] for frame in unique}
    return [(frame, ref) for frame, ref in rows if frame["id"] in ids]


def search_snapshot(db, split_id):
    """Trusted run input. Reject a stale split rather than silently shrink it."""
    record = _split(db, split_id)
    frames = [frame for frame, _ in _eligible_frames(db, split_id, "search")]
    expected = _unique_pixels([frame for frame, _ in _frames(db, split_id, "search")])
    if not frames or frames != expected:
        raise AccessDenied("Состав поиска больше не доступен целиком")
    source = json.loads(record["body"])
    return validate_snapshot(_subset(source, frames))


def reveal_identities(db, identities, *, source, reason, split_id=None):
    """Append trusted identities; an exact repeat leaves the first evidence intact."""
    identities = set(identities)
    if any(
        kind not in {"image", "pixel", "label", "group"}
        or not isinstance(value, str)
        or (not value.strip() if kind == "group" else not SHA_PATTERN.fullmatch(value))
        for kind, value in identities
    ):
        raise SplitError("Недопустимая идентичность раскрытия")
    if any(not isinstance(text, str) or not text.strip() for text in (source, reason)):
        raise SplitError("Нужны источник и причина раскрытия")
    db.executemany(
        """INSERT INTO optimizer_revealed(kind,content_hash,source,reason,split)
        SELECT ?,?,?,?,? WHERE NOT EXISTS(
            SELECT 1 FROM optimizer_revealed WHERE kind=? AND content_hash=?)""",
        (
            (kind, value, source, reason, split_id, kind, value)
            for kind, value in sorted(identities)
        ),
    )


def _require_access(access, surfaces):
    if type(access) is not AccessContext or access.surface not in surfaces:
        raise AccessDenied("Операция недоступна для этого контекста")
    return access.split_id


def _claim_closed_snapshot(db, access, *, load_image, load_label=None):
    """Internal one-shot claim. The transaction must commit before use."""
    split_id = _require_access(access, ("evaluation",))
    record = _split(db, split_id)
    if "pod_preparation" in json.loads(record["body"]):
        raise AccessDenied("Для удалённого контроля требуется отдельное разрешение")
    pin = db.execute(
        "SELECT body,digest FROM optimizer_evaluation_finals WHERE split=? AND run=?",
        (split_id, access.run_id),
    ).fetchone()
    if pin is None:
        raise AccessDenied("Финальный кандидат не зафиксирован в этом запуске")
    frozen = json.loads(pin["body"])
    if (digest(frozen) != pin["digest"] or frozen["manifest"] != record["manifest_digest"]
            or frozen["closed_snapshot"] != record["closed_snapshot"]):
        raise SplitError("Зафиксированные входы оценки повреждены")
    if db.execute("SELECT 1 FROM optimizer_split_reveals WHERE split=?", (split_id,)).fetchone():
        raise AccessDenied("Закрытая часть уже раскрыта")
    frames = [frame for frame, _ in _frames(db, split_id, "closed")]
    if any(history != {"closed"} for _, _, history in _groups(db, frames)):
        raise AccessDenied("Закрытая часть утратила независимость")
    manifest = json.loads(record["body"])
    expected = validate_snapshot(_subset(manifest, frames))
    (raw,) = db.execute(
        "SELECT body FROM optimizer_snapshots WHERE digest=?", (record["closed_snapshot"],)
    ).fetchone()
    body = json.loads(raw)
    if digest(manifest) != record["manifest_digest"] or (
        snapshot_digest(body) != record["closed_snapshot"] or body != expected
    ):
        raise SplitError("Закрытый снимок не соответствует зафиксированному разделу")
    # Check all aliases against the trusted source, before consuming the split.
    verify_pixels(expected | {"frames": frames}, load_image)
    for frame in frames:
        if frame["label_sha256"] is not None:
            label = None if load_label is None else load_label(frame["id"])
            if not isinstance(label, bytes) or sha256(label).hexdigest() != frame["label_sha256"]:
                raise SplitError("Разметка закрытого кадра изменилась или недоступна")
    db.execute(
        "INSERT INTO optimizer_split_reveals(split,source,reason) VALUES(?,?,?)",
        (split_id, "evaluation", "Однократное открытие закрытого снимка"),
    )
    reveal_identities(
        db, set().union(*map(_tokens, frames)), source="evaluation",
        reason="Однократное открытие закрытого снимка", split_id=split_id,
    )
    return body


def safe_split_view(db, access):
    """Return only visible frame handles, never free text, hashes or raw IDs."""
    split_id = _require_access(access, (*SEARCH_SURFACES, "analysis"))
    _split(db, split_id)
    part = "analysis" if access.surface == "analysis" else "search"
    return {"frames": [{"ref": ref} for _, ref in _eligible_frames(db, split_id, part)]}


def resolve_frame(db, access, ref):
    """Resolve a visible handle on the server; never serialize the return value."""
    split_id = _require_access(access, (*SEARCH_SURFACES, "analysis", "review"))
    _split(db, split_id)
    if isinstance(ref, str) and REF_PATTERN.fullmatch(ref):
        part = "analysis" if access.surface == "analysis" else "search"
        for frame, visible_ref in _eligible_frames(db, split_id, part):
            if visible_ref == ref:
                return frame
    raise AccessDenied("Кадр недоступен")


def _bound_run(db, access, surfaces):
    from .optimizer_store import run

    split_id = _require_access(access, surfaces)
    if not db.execute(
        "SELECT 1 FROM optimizer_run_splits WHERE run=? AND split=?", (access.run_id, split_id)
    ).fetchone():
        raise AccessDenied("Запуск недоступен")
    stored = run(db, access.run_id)
    if stored["snapshot_digest"] != snapshot_digest(search_snapshot(db, split_id)):
        raise AccessDenied("Снимок запуска недоступен")
    return stored


def verify_search_input(db, access, *, load_image):
    """Trusted dispatch check. Pass the same verified bytes to the executor."""
    _bound_run(db, access, ("queue",))
    if "pod_preparation" in json.loads(_split(db, access.split_id)["body"]):
        raise AccessDenied("Для удалённого поиска требуется проверка плана пода")
    assert_search_open(db, access.split_id)
    return verify_pixels(search_snapshot(db, access.split_id), load_image)


def assert_search_open(db, split_id):
    if db.execute("SELECT 1 FROM optimizer_evaluation_finals WHERE split=?", (split_id,)).fetchone():
        raise AccessDenied("Поиск закрыт: финальный кандидат уже зафиксирован")


def project_memory(db, access):
    """Server-derived attempt counts for an authorized search run.

    Arbitrary results, metadata, artifact links and even raw run IDs are absent.
    """
    from .optimizer_store import ATTEMPT_STATES

    run = _bound_run(db, access, ("memory", "api"))
    counts = dict.fromkeys(ATTEMPT_STATES, 0)
    for state, count in db.execute(
        """SELECT a.status,count(*) FROM optimizer_run_attempts l
        JOIN optimizer_attempts a ON a.id=l.attempt WHERE l.run=? GROUP BY a.status""",
        (run["id"],),
    ):
        if state in counts:
            counts[state] = count
    return {"attempt_counts": counts}


def _guard_params(db, access, params, surface):
    _require_access(access, (surface,))
    if type(params) is not dict or set(params) - {"frame_ref", "limit"}:
        raise AccessDenied("Недопустимый параметр запроса")
    _split(db, access.split_id)
    if "frame_ref" in params:
        resolve_frame(db, access, params["frame_ref"])
    if "limit" in params and (type(params["limit"]) is not int or not 1 <= params["limit"] <= 100):
        raise AccessDenied("Недопустимый лимит")
    return dict(params)


def guard_api_params(db, access, params):
    return _guard_params(db, access, params, "api")


def guard_memory_params(db, access, params):
    return _guard_params(db, access, params, "memory")


def guard_queue_payload(db, access, payload):
    """Bind candidate changes to a server-selected run and its frozen bounds."""
    from .optimizer_store import profile

    run = _bound_run(db, access, ("queue",))
    assert_search_open(db, access.split_id)
    if type(payload) is not dict or payload.keys() != {"changes"}:
        raise AccessDenied("Очередь принимает только изменения профиля")
    baseline = profile(db, run["profile_id"])["profile"]
    try:
        changes = validate_candidate(payload["changes"], run["bounds"], baseline)
    except ContractError:
        raise AccessDenied("Изменения выходят за разрешённые границы") from None
    # Only profile literals from the typed change schema are accepted. Never
    # interpret them as reference selectors, paths or query parameters.
    protected = set()
    for (body,) in db.execute(
        "SELECT frame_body FROM optimizer_split_frames WHERE part IN ('closed','analysis')"
    ):
        frame = json.loads(body)
        protected.add(frame["id"].casefold())
        protected.update(value.casefold() for _, value in _tokens(frame))
    protected.update(value.casefold() for _, value in _registry(db))
    protected.update(value for row in db.execute(
        "SELECT id,closed_snapshot,source_digest,manifest_digest FROM optimizer_splits"
    ) for value in row)
    protected.update(ref for (ref,) in db.execute(
        "SELECT ref FROM optimizer_split_frames WHERE part IN ('closed','analysis')"
    ))
    protected_name = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(value) for value in sorted(protected)) + r")(?!\w)"
    )

    def check(value):
        if isinstance(value, str):
            folded = value.casefold()
            return bool(
                LINK_PATTERN.search(value) or SHA_PATTERN.search(folded) or protected_name.search(folded)
            )
        if isinstance(value, dict):
            return any(check(key) or check(item) for key, item in value.items())
        if isinstance(value, list):
            return any(map(check, value))
        return False

    if any(check(op.get(key)) for op in changes for key in ("value", "prompt")):
        raise AccessDenied("Изменения содержат недопустимую ссылку")
    return changes


class OptimizerData:
    """Transaction entry points for the Manager catalog."""

    def __init__(self, catalog):
        self.catalog = catalog

    def register_pilot_pixels(self, originals):
        with self.catalog.open(True) as db:
            register_pilot_pixels(db, originals)

    def register_legacy_pixels(self, originals):
        with self.catalog.open(True) as db:
            register_legacy_pixels(db, originals)

    def seal_split(self, snapshot, **kwargs):
        with self.catalog.open(True) as db:
            return seal_split(db, snapshot, **kwargs)

    def safe_split_view(self, access):
        with self.catalog.open() as db:
            db.execute("BEGIN")
            return safe_split_view(db, access)

    def reveal_identities(self, identities, **kwargs):
        with self.catalog.open(True) as db:
            reveal_identities(db, identities, **kwargs)

    def reserve_search_attempt(self, access, payload):
        from .optimizer_store import reserve_attempt

        with self.catalog.open(True) as db:
            changes = guard_queue_payload(db, access, payload)
            reservation = reserve_attempt(db, access.run_id, changes)
            return {
                key: reservation[key]
                for key in ("state", "reused", "requires_reconciliation")
            }
