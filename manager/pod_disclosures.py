"""Transactional SQLite journal for pod cohort disclosures.

One operator-owned directory per split/population holds a SQLite journal
(``journal.db``), the pinned cohort order (``cohort.jsonl``) and one
values file per released profile. Candidate profile values (per-frame
SHA-256 digests of sorted general sets, in canonical sorted-frame-key
order -- exactly the ``values`` the old cohort scorer's ``project``
builds) are spooled to disk first, then checked by streaming the cohort
file and every previously released profile file in lockstep: pairwise
group-difference support, joint-pattern group support, and a full
recheck of the same support invariant over the *whole* release history.
Every released values file is re-hashed against its journal-recorded
``values_sha256`` before (and on every) use, so a substituted or lost
historical file is refused, never trusted.

Publication is two-phase and anchored in the trusted registry
(``manager.pod_disclosure_registry``, contract
``docs/pod-disclosure-registry.md``). Under one local ``BEGIN
IMMEDIATE`` transaction the journal verifies the caller's expected head,
the cohort file, all historical values files and the whole history
support; computes the planned batch record and its next chain head;
reserves exactly that transition in the registry (idempotent under the
same planned head, any other transition blocked while a pending
reservation exists); then -- in the same local transaction -- inserts
the batch record, its reservation binding (``reservation_id`` plus the
registry's immutable ``reservation_receipt``) and the saved receipt
atomically, and commits with fsync. Only afterwards does it call
``registry.commit`` with the current registry head for CAS. Nothing is
returned as a decision before that confirmed commit; a crash inside the
window is recovered exclusively through ``registry.reconcile`` with the
externally supplied bound receipt, and a pending reservation is never
dropped or re-based on a snapshot.

History loss is never bypassed: disclosure requires an existing,
hash-chained journal whose head equals the caller-supplied
``expected_head_sha256`` and a registry binding that agrees with the
freshly read local state. A missing, truncated, tampered or rolled-back
journal, a stale head, a changed cohort file, a population mismatch or
an incompatible registry contract refuses with ``DisclosureError``.
Genesis is an explicit ``initialize`` on a nonexistent split directory,
anchored to a registry identity; it is never recreated implicitly and
``adopt_local``-style migration is not performed here at all.
"""
import json
import os
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from audit.danbooru_cohort_scorer import MIN_GROUPS, PROFILES
from audit.danbooru_cohort_scorer import population as _old_population

from .pod_disclosure_registry import PodDisclosureRegistry, RegistryError
from .pod_disclosure_registry import SCHEMA as REGISTRY_SCHEMA
from .pod_disclosure_registry import composition_pin
from .pod_metrics import ExpectedFrame, digest


SCHEMA = "pod-disclosures-v2"
_ERROR = "Invalid or incomplete pod disclosure journal"
_MAX_RECORD = 1024 * 1024
_SPLIT_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_PIN = re.compile(r"[0-9a-f]{64}\Z")
_DB = "journal.db"
_COHORT = "cohort.jsonl"
_LEGACY_JOURNAL = "journal.jsonl"
_GENESIS_KEYS = {"type", "schema", "split", "population", "frames", "groups",
                 "cohort_sha256", "previous", "head"}
_BATCH_KEYS = {"type", "schema", "split", "population", "batch", "previous",
               "cohort_sha256", "released", "head"}
_COHORT_KEYS = {"group", "image_sha256", "index", "key_sha256",
                "label_sha256", "size"}
_ENTRY_KEYS = {"profile", "file", "values_sha256"}
_RECEIPT_KEYS = {"seq", "head_sha256"}
_RESERVATION_KEYS = {"schema", "status", "eligible", "reservation_id",
                     "identity_id", "reservation_status", "cohort_sha256",
                     "local_head_before", "local_head_after",
                     "local_seq_before", "local_seq_after", "created",
                     "registry_head", "reservation_receipt"}
_META_KEYS = {"schema", "registry_schema", "split", "population", "frames",
              "groups", "cohort_sha256", "identity_id", "registry_seq",
              "registry_head_sha256"}
_DDL = (
    "CREATE TABLE IF NOT EXISTS meta"
    "(key TEXT PRIMARY KEY, value TEXT)",
    "CREATE TABLE IF NOT EXISTS records"
    "(seq INTEGER PRIMARY KEY, record TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS reservations"
    "(seq INTEGER PRIMARY KEY, reservation_id TEXT NOT NULL UNIQUE,"
    " receipt_seq INTEGER NOT NULL, receipt_head TEXT NOT NULL)",
)


class DisclosureError(ValueError):
    """Generic refusal. Messages carry no frame keys, groups or values."""

    def __init__(self, message=_ERROR):
        super().__init__(message)


class DisclosureUncertain(DisclosureError):
    """The outcome is not proven; no positive decision is returned.

    Exact shape: ``applied`` is ``True`` when the local batch is durably
    applied but its ``registry.commit`` confirmation is unproven, and
    ``None`` when even the local COMMIT outcome is unknown (the commit
    raised; every file is kept and nothing is deleted, so a fresh
    verified read -- ``head_state()`` -- resolves the truth). In both
    cases ``registry_receipt`` is ``None``; ``reservation_id`` is the pin
    of the reservation whose transition is involved and
    ``local_head_after`` is the pin of the planned local head. Recovery
    goes exclusively through ``registry.reconcile`` with the
    reservation's bound receipt (taken externally, e.g. from
    ``registry.status(identity)["pending"]["reservation_receipt"]``) or,
    when the verified read shows the transition was never applied, by
    re-running ``disclose`` with the same planned transition and a fresh
    receipt (the same pending is continued). A plain ``DisclosureError``
    stays a proven refusal: nothing was applied and the caller's state
    is unchanged.
    """

    def __init__(self, *, reservation_id, local_head_after, applied):
        _require(_pin(reservation_id) and _pin(local_head_after)
                 and applied in (True, None))
        super().__init__(_ERROR)
        self.applied = applied  # True: durably applied; None: unknown
        self.registry_receipt = None
        self.reservation_id = reservation_id
        self.local_head_after = local_head_after


def _require(ok):
    if not ok:
        raise DisclosureError()


def _pin(value):
    return type(value) is str and _PIN.fullmatch(value) is not None


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _json_object(line):
    try:
        data = json.loads(line, object_pairs_hook=_unique)
    except Exception:
        raise DisclosureError() from None
    _require(isinstance(data, dict))
    return data


def _lines(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        while True:
            line = stream.readline(_MAX_RECORD + 2)
            if line == "":
                return
            _require(len(line) <= _MAX_RECORD + 1 and line.endswith("\n"))
            yield line[:-1]


def _next_line(stream):
    line = stream.readline(_MAX_RECORD + 2)
    _require(bool(line) and len(line) <= _MAX_RECORD + 1 and line.endswith("\n"))
    return line[:-1]


def _require_file(path):
    _require(path.is_file() and not path.is_symlink())


def _file_sha256(path):
    _require_file(path)
    hasher = sha256()
    try:
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    return hasher.hexdigest()
                hasher.update(chunk)
    except OSError:
        raise DisclosureError() from None


def _sync_dir(path):
    if os.name != "posix":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _registry_head(registry):
    try:
        return registry.head()
    except RegistryError:
        raise DisclosureError() from None


def _split_dir(root, split, population):
    _require(type(split) is str and _SPLIT_RE.fullmatch(split) is not None
             and _pin(population)
             and isinstance(root, (str, os.PathLike)))
    return Path(root) / f"{split}-{population}"


def population_for(manifest):
    """Old cohort-scorer population pin for a cohort-score manifest."""
    _require(isinstance(manifest, Mapping))
    try:
        value = _old_population(manifest)
    except Exception:
        raise DisclosureError() from None
    _require(_pin(value))
    return value


def _receipt_ok(value):
    """Strict receipt shape (contract guard): {"seq": int, "head_sha256": pin}."""
    _require(isinstance(value, Mapping) and set(value) == _RECEIPT_KEYS
             and type(value["seq"]) is int and value["seq"] >= 0
             and _pin(value["head_sha256"]))
    return {"seq": value["seq"], "head_sha256": value["head_sha256"]}


def _frame_from(key, value, *, from_mapping):
    if isinstance(value, ExpectedFrame):
        _require(value.key == key)
        return value
    _require(isinstance(value, Mapping))
    fields = {"image_sha256", "label_sha256", "group", "size"}
    if from_mapping:
        _require(set(value) == fields)
    else:
        _require(set(value) == fields | {"key"} and value["key"] == key)
    return ExpectedFrame(key=key, image_sha256=value["image_sha256"],
                         label_sha256=value["label_sha256"], group=value["group"],
                         size=value["size"])


def _coerce_frames(frames):
    """Cohort frames in canonical sorted-key order (initialize only)."""
    if isinstance(frames, Mapping):
        items = ((k, v, True) for k, v in frames.items())
    else:
        _require(not isinstance(frames, (str, bytes, bytearray))
                 and isinstance(frames, Iterable))
        items = ((item.key if isinstance(item, ExpectedFrame) else item["key"],
                  item, False) for item in frames)
    out, keys, images = [], set(), set()
    try:
        for key, value, from_mapping in items:
            frame = _frame_from(key, value, from_mapping=from_mapping)
            _require(frame.key not in keys and frame.image_sha256 not in images)
            keys.add(frame.key)
            images.add(frame.image_sha256)
            out.append(frame)
    except DisclosureError:
        raise
    except Exception:
        raise DisclosureError() from None
    _require(out)
    out.sort(key=lambda frame: frame.key)
    return out


def _cohort_lines(cohort):
    """Canonical cohort.jsonl lines plus their file hash (the detail pin)."""
    hasher, lines = sha256(), []
    for index, frame in enumerate(cohort):
        record = dict(group=frame.group, image_sha256=frame.image_sha256,
                      index=index,
                      key_sha256=sha256(frame.key.encode("utf-8")).hexdigest(),
                      label_sha256=frame.label_sha256, size=frame.size)
        line = _canonical(record) + b"\n"
        lines.append(line)
        hasher.update(line)
    return lines, hasher.hexdigest()


@dataclass(frozen=True)
class CandidateProfile:
    """One candidate: code, profile pin, per-frame value digests in order."""

    code: str
    profile_sha256: str
    values: object

    def __post_init__(self):
        _require(type(self.code) is str and self.code in PROFILES
                 and _pin(self.profile_sha256))


def _one_candidate(code, value):
    if isinstance(value, CandidateProfile):
        _require(code is None or value.code == code)
        return value
    if isinstance(value, Mapping):
        if code is None:
            _require(set(value) == {"code", "profile_sha256", "values"})
            return CandidateProfile(value["code"], value["profile_sha256"],
                                    value["values"])
        _require(set(value) == {"profile_sha256", "values"})
        return CandidateProfile(code, value["profile_sha256"], value["values"])
    if code is not None and isinstance(value, (list, tuple)) and len(value) == 2:
        return CandidateProfile(code, value[0], value[1])
    raise DisclosureError()


def _candidate_items(candidates):
    if isinstance(candidates, Mapping):
        items = [_one_candidate(code, value) for code, value in candidates.items()]
    else:
        _require(not isinstance(candidates, (str, bytes, bytearray))
                 and isinstance(candidates, Iterable))
        items = [_one_candidate(None, value) for value in candidates]
    _require(items and len(items) <= len(PROFILES)
             and len({item.code for item in items}) == len(items))
    items.sort(key=lambda item: item.code)
    return items


def _values_name(code, profile_sha256, values_sha256):
    return f"{code}-{profile_sha256}-{values_sha256}.jsonl"


def _spool_candidate(split_dir, candidate, frames_count):
    """Stream candidate values to a staging file; returns (path, name, sha)."""
    staging = split_dir / "staging"
    staging.mkdir(exist_ok=True)
    tmp = staging / f".{candidate.code}-{candidate.profile_sha256}.tmp"
    _require(not tmp.is_symlink())
    try:
        iterator = iter(candidate.values)
    except Exception:
        raise DisclosureError() from None
    hasher, count = sha256(), 0
    try:
        with tmp.open("wb") as stream:
            for value in iterator:
                _require(count < frames_count and _pin(value))
                line = (value + "\n").encode("ascii")
                stream.write(line)
                hasher.update(line)
                count += 1
            _require(count == frames_count)
            stream.flush()
            os.fsync(stream.fileno())
    except DisclosureError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception:
        tmp.unlink(missing_ok=True)
        raise DisclosureError() from None
    values_sha = hasher.hexdigest()
    name = _values_name(candidate.code, candidate.profile_sha256, values_sha)
    staged = staging / name
    if staged.exists():
        _require(not staged.is_symlink() and _file_sha256(staged) == values_sha)
        tmp.unlink(missing_ok=True)
    else:
        os.replace(tmp, staged)
        _sync_dir(staging)
    return staged, name, values_sha


def _supported(cohort_path, candidate_path, previous_paths, frames_count):
    """Lockstep streaming support check, as in the old scorer's ``supported``."""
    streams = []
    try:
        cohort = cohort_path.open("r", encoding="utf-8", newline="")
        streams.append(cohort)
        candidate = candidate_path.open("r", encoding="utf-8", newline="")
        streams.append(candidate)
        previous = []
        for path in previous_paths:
            _require_file(path)
            stream = path.open("r", encoding="utf-8", newline="")
            streams.append(stream)
            previous.append(stream)
        group_ids, patterns = {}, {}
        diffs = [set() for _ in previous]
        for index in range(frames_count):
            record = _json_object(_next_line(cohort))
            _require(set(record) == _COHORT_KEYS and record["index"] == index
                     and type(record["group"]) is str and bool(record["group"])
                     and _pin(record["image_sha256"]) and _pin(record["label_sha256"])
                     and _pin(record["key_sha256"])
                     and record["size"] in ("small", "medium", "large"))
            group = group_ids.setdefault(record["group"], len(group_ids))
            value = _next_line(candidate)
            _require(_pin(value))
            pattern = []
            for slot, stream in enumerate(previous):
                other = _next_line(stream)
                _require(_pin(other))
                if other != value:
                    diffs[slot].add(group)
                pattern.append(other)
            patterns.setdefault(tuple(pattern + [value]), set()).add(group)
        for stream in streams:
            _require(stream.read(1) == "")
        return (all(len(s) >= MIN_GROUPS for s in diffs)
                and all(len(s) >= MIN_GROUPS for s in patterns.values()))
    except DisclosureError:
        raise
    except Exception:
        raise DisclosureError() from None
    finally:
        for stream in streams:
            stream.close()


def _decision(*, split, population, genesis, allowed, previously, batch_index,
              head_before, head_after, registry_receipt):
    return dict(schema=SCHEMA, status="research_only", eligible=False,
                audience="operator", suppressed=not allowed,
                allowed=sorted(allowed), previously_released=sorted(previously),
                split=split, population=population, frames=genesis["frames"],
                groups=genesis["groups"], batch_index=batch_index,
                head_before=head_before, head_after=head_after,
                registry_receipt=dict(registry_receipt))


class PodDisclosureJournal:
    """Operator journal for one (split, population) under one root.

    Instances hold only validated names; every call re-reads and
    re-verifies the on-disk state under a fresh transaction, so no
    cached snapshot is ever trusted.
    """

    def __init__(self, root, *, split, population):
        _require(type(split) is str and _SPLIT_RE.fullmatch(split) is not None
                 and _pin(population) and isinstance(root, (str, os.PathLike)))
        self._root = os.fspath(root)
        self._split = split
        self._population = population
        self._dir = _split_dir(root, split, population)

    @property
    def directory(self):
        return self._dir

    # -- storage ------------------------------------------------------------
    def _connect(self):
        try:
            _require_file(self._dir / _DB)
        except DisclosureError:
            raise
        except Exception:
            raise DisclosureError() from None
        try:
            conn = sqlite3.connect(self._dir / _DB, timeout=60.0,
                                   isolation_level=None)
        except Exception:
            raise DisclosureError() from None
        try:
            conn.execute("PRAGMA synchronous=FULL")
            return conn
        except Exception:
            try:  # never leak an open connection on a foreign/corrupt db
                conn.close()
            except Exception:
                pass
            raise DisclosureError() from None

    def _registry_call(self, call):
        try:
            return call()
        except RegistryError:
            raise DisclosureError() from None

    def _meta(self, conn):
        try:
            raw = dict(conn.execute("SELECT key, value FROM meta"))
        except DisclosureError:
            raise
        except Exception:
            raise DisclosureError() from None
        _require(set(raw) == _META_KEYS and raw["schema"] == SCHEMA
                 and raw["registry_schema"] == REGISTRY_SCHEMA
                 and raw["split"] == self._split
                 and raw["population"] == self._population
                 and _pin(raw["cohort_sha256"]) and _pin(raw["identity_id"]))
        frames = self._meta_int(raw, "frames")
        groups = self._meta_int(raw, "groups")
        _require(0 < groups <= frames)
        receipt_seq, receipt_head = None, None
        if raw["registry_seq"] is not None:
            _require(raw["registry_head_sha256"] is not None)
            receipt_seq = self._meta_int(raw, "registry_seq")
            _require(receipt_seq >= 0 and _pin(raw["registry_head_sha256"]))
            receipt_head = raw["registry_head_sha256"]
        else:
            _require(raw["registry_head_sha256"] is None)
        return dict(frames=frames, groups=groups, cohort_sha256=raw["cohort_sha256"],
                    identity_id=raw["identity_id"], registry_seq=receipt_seq,
                    registry_head=receipt_head)

    def _meta_int(self, raw, key):
        value = raw[key]
        _require(type(value) is str and value.isdigit())
        return int(value)

    def _chain(self, conn, *, expected_head=None, expected_batches=None):
        """Verify the full hash chain and reservation bindings; build state."""
        genesis, released, order = None, {}, []
        head, rows_seen = None, 0
        reserved = {row[0] for row in
                    conn.execute("SELECT seq FROM reservations")}
        seen = set()
        try:
            for seq, text in conn.execute(
                    "SELECT seq, record FROM records ORDER BY seq"):
                _require(seq == rows_seen and type(text) is str
                         and len(text) <= _MAX_RECORD)
                record = _json_object(text)
                core = {k: v for k, v in record.items() if k != "head"}
                _require(_pin(record.get("head")) and digest(core) == record["head"])
                if genesis is None:
                    _require(set(record) == _GENESIS_KEYS
                             and record["type"] == "genesis"
                             and record["schema"] == SCHEMA
                             and record["split"] == self._split
                             and record["population"] == self._population
                             and type(record["frames"]) is int
                             and record["frames"] > 0
                             and type(record["groups"]) is int
                             and 0 < record["groups"] <= record["frames"]
                             and _pin(record["cohort_sha256"])
                             and record["previous"] is None)
                    genesis = core
                else:
                    _require(set(record) == _BATCH_KEYS
                             and record["type"] == "batch"
                             and record["schema"] == SCHEMA
                             and record["split"] == self._split
                             and record["population"] == self._population
                             and record["batch"] == seq - 1
                             and record["previous"] == head
                             and record["cohort_sha256"] == genesis["cohort_sha256"]
                             and isinstance(record["released"], dict)
                             and record["released"]
                             and len(record["released"]) <= len(PROFILES))
                    for code, entry in record["released"].items():
                        _require(type(code) is str and code in PROFILES
                                 and code not in released
                                 and isinstance(entry, dict)
                                 and set(entry) == _ENTRY_KEYS
                                 and _pin(entry["profile"])
                                 and _pin(entry["values_sha256"])
                                 and entry["file"] == _values_name(
                                     code, entry["profile"],
                                     entry["values_sha256"]))
                        released[code] = entry
                        order.append(code)
                    row = conn.execute(
                        "SELECT reservation_id, receipt_seq, receipt_head"
                        " FROM reservations WHERE seq=?", (seq,)).fetchone()
                    _require(row is not None and _pin(row[0])
                             and type(row[1]) is int and row[1] >= 0
                             and _pin(row[2]))
                    seen.add(seq)
                head = record["head"]
                rows_seen += 1
        except DisclosureError:
            raise
        except Exception:
            raise DisclosureError() from None
        # local_seq: 0 at genesis, +1 per applied batch.
        batch = rows_seen - 1
        _require(genesis is not None and seen == reserved
                 and (expected_head is None or head == expected_head)
                 and (expected_batches is None or batch == expected_batches))
        return dict(genesis=genesis, released=released, order=order,
                    head=head, batch=batch)

    def _load(self, conn, *, expected_head=None, expected_batches=None):
        state = self._chain(conn, expected_head=expected_head,
                            expected_batches=expected_batches)
        meta = self._meta(conn)
        genesis = state["genesis"]
        _require(meta["cohort_sha256"] == genesis["cohort_sha256"]
                 and meta["frames"] == genesis["frames"]
                 and meta["groups"] == genesis["groups"])
        state["meta"] = meta
        return state

    def _sweep_staging(self):
        """Remove leftover incomplete spool files (crash orphans only)."""
        staging = self._dir / "staging"
        if not staging.is_dir():
            return
        for path in staging.iterdir():
            if path.name.startswith(".") and path.name.endswith(".tmp"):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    # -- contract state -------------------------------------------------------
    def head_state(self):
        """The registry-contract state, fully verified under one snapshot.

        Beyond the chain and meta this verifies the cohort file, re-hashes
        every historical values file and rechecks the whole history
        support, all under one consistent read transaction: a state fed
        to ``registry.reconcile`` is never an unverified snapshot.
        """
        conn = self._connect()
        try:
            try:
                conn.execute("BEGIN")  # deferred: one consistent read snapshot
                state = self._load(conn)
                self._verify_cohort(state)
                self._verify_released_files(state)
                self._recheck_history(state)
                meta = state["meta"]
                result = {"local_head": state["head"],
                          "local_seq": state["batch"],
                          "cohort_sha256": state["genesis"]["cohort_sha256"],
                          "registry_seq": meta["registry_seq"],
                          "registry_head_sha256": meta["registry_head"]}
            except DisclosureError:
                raise
            except Exception:
                raise DisclosureError() from None
            finally:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            return result
        finally:
            conn.close()

    def _verify_cohort(self, state):
        _require(_file_sha256(self._dir / _COHORT)
                 == state["genesis"]["cohort_sha256"])

    def _verify_released_files(self, state):
        """Re-hash every historical values file before any use."""
        profiles = self._dir / "profiles"
        for code in state["order"]:
            entry = state["released"][code]
            path = profiles / entry["file"]
            _require(_file_sha256(path) == entry["values_sha256"])

    def _recheck_history(self, state):
        """Re-run the full support invariant over the whole release history.

        For each released profile k (in release order): pairwise group
        difference against every earlier profile j >= MIN_GROUPS, and the
        joint pattern of profiles 0..k >= MIN_GROUPS per distinct tuple.
        A history that could never have been legitimately released is
        refused here before any new candidate is considered.
        """
        if not state["order"]:
            return
        profiles = self._dir / "profiles"
        streams = []
        try:
            cohort = (self._dir / _COHORT).open("r", encoding="utf-8", newline="")
            streams.append(cohort)
            outs = []
            for code in state["order"]:
                path = profiles / state["released"][code]["file"]
                _require_file(path)
                stream = path.open("r", encoding="utf-8", newline="")
                streams.append(stream)
                outs.append(stream)
            pair = {(k, j): set() for k in range(len(outs))
                    for j in range(k)}  # every pair checked, even identical
            patterns, group_ids = {}, {}
            for index in range(state["genesis"]["frames"]):
                record = _json_object(_next_line(cohort))
                _require(set(record) == _COHORT_KEYS and record["index"] == index
                         and type(record["group"]) is str and bool(record["group"])
                         and _pin(record["image_sha256"])
                         and _pin(record["label_sha256"])
                         and _pin(record["key_sha256"])
                         and record["size"] in ("small", "medium", "large"))
                group = group_ids.setdefault(record["group"], len(group_ids))
                values = []
                for stream in outs:
                    value = _next_line(stream)
                    _require(_pin(value))
                    values.append(value)
                for k in range(len(outs)):
                    for j in range(k):
                        if values[j] != values[k]:
                            pair[(k, j)].add(group)
                    patterns.setdefault(tuple(values[:k + 1]), set()).add(group)
            for stream in streams:
                _require(stream.read(1) == "")
            _require(all(len(s) >= MIN_GROUPS for s in pair.values())
                     and all(len(s) >= MIN_GROUPS for s in patterns.values()))
        except DisclosureError:
            raise
        except Exception:
            raise DisclosureError() from None
        finally:
            for stream in streams:
                stream.close()

    def _verify_registry_position(self, state, expected):
        """The journal must never be ahead of the registry the caller names."""
        meta = state["meta"]
        if meta["registry_seq"] is None:
            return
        _require(not (meta["registry_seq"] > expected["seq"]
                      or (meta["registry_seq"] == expected["seq"]
                          and meta["registry_head"] != expected["head_sha256"])))

    # -- open / initialize ------------------------------------------------------
    @classmethod
    def open(cls, root, *, split, population):
        """Open and fully verify an existing journal. Never creates one."""
        journal = cls(root, split=split, population=population)
        conn = journal._connect()
        try:
            journal._load(conn)
        finally:
            conn.close()
        return journal

    @classmethod
    def initialize(cls, root, *, split, population, frames, registry,
                   expected_registry_head):
        """Explicit one-time genesis for a split/population, registry-anchored.

        Never overwrites an existing journal and never runs without the
        trusted registry: the composition identity is opened (or reused)
        in the registry and the local genesis head is bound to it before
        this returns. Re-running with the same frames on an existing
        genesis-only journal completes an interrupted binding
        idempotently; any existing batch history, any cohort mismatch or
        any foreign alias/binding refuses. There is no adoption of old
        history and no creation at an arbitrary unanchored path.
        """
        _receipt_ok(expected_registry_head)
        _require(isinstance(registry, PodDisclosureRegistry))
        # The caller's external receipt is verified against the registry's
        # verified head BEFORE anything is written or created: a stale or
        # rolled-back receipt refuses here, and another party's advancement
        # of the catalog is never adopted silently.
        _require(_registry_head(registry) == _receipt_ok(expected_registry_head))
        journal = cls(root, split=split, population=population)
        cohort = _coerce_frames(frames)
        lines, cohort_sha = _cohort_lines(cohort)
        composition = composition_pin(cohort)
        groups = len({frame.group for frame in cohort})
        if (journal._dir / _DB).is_file():
            return journal._complete_binding(registry, cohort, cohort_sha,
                                             composition, expected_registry_head)
        _require(not journal._dir.exists())  # legacy/incomplete leftovers refuse
        profiles = journal._dir / "profiles"
        staging = journal._dir / "staging"
        created = []  # only what THIS call created; a loser never deletes foreign state

        def cleanup():
            for path in reversed(created):
                try:
                    if path.is_dir():
                        path.rmdir()
                    else:
                        path.unlink(missing_ok=True)
                except OSError:
                    pass

        try:
            journal._dir.mkdir(parents=True, exist_ok=False)
            created.append(journal._dir)
            profiles.mkdir(exist_ok=False)
            created.append(profiles)
            staging.mkdir(exist_ok=False)
            created.append(staging)
            tmp = journal._dir / (_COHORT + ".tmp")
            handle = tmp.open("xb")
            created.append(tmp)  # registered before any write/fsync can fail
            with handle:
                for line in lines:
                    handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            cohort_path = journal._dir / _COHORT
            _require(not cohort_path.exists())  # verified ownership
            os.replace(tmp, cohort_path)
            created.append(cohort_path)
            _sync_dir(journal._dir)
            _require(not (journal._dir / _DB).exists())  # verified ownership
            conn = sqlite3.connect(journal._dir / _DB, timeout=60.0,
                                   isolation_level=None)
            created.append(journal._dir / _DB)
            try:
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute("BEGIN IMMEDIATE")
                for sql in _DDL:
                    conn.execute(sql)
                genesis = dict(type="genesis", schema=SCHEMA, split=split,
                               population=population, frames=len(cohort),
                               groups=groups, cohort_sha256=cohort_sha,
                               previous=None)
                head = digest(genesis)
                conn.execute("INSERT INTO records VALUES(0,?)", (
                    _canonical(dict(genesis, head=head)).decode("utf-8"),))
                conn.executemany(
                    "INSERT INTO meta VALUES(?,?)",
                    [("schema", SCHEMA), ("registry_schema", REGISTRY_SCHEMA),
                     ("split", split), ("population", population),
                     ("frames", str(len(cohort))), ("groups", str(groups)),
                     ("cohort_sha256", cohort_sha), ("identity_id", composition),
                     ("registry_seq", None), ("registry_head_sha256", None)])
                conn.execute("COMMIT")
            finally:
                conn.close()
            _sync_dir(journal._dir)
        except DisclosureError:
            cleanup()
            raise
        except Exception:
            cleanup()
            raise DisclosureError() from None
        return journal._complete_binding(registry, cohort, cohort_sha,
                                         composition, expected_registry_head)

    def _complete_binding(self, registry, cohort, cohort_sha, composition,
                          expected_registry_head):
        """Bind (or finish binding) the verified genesis to its identity."""
        conn = self._connect()
        in_tx = False
        try:
            conn.execute("BEGIN IMMEDIATE")
            in_tx = True
            state = self._load(conn, expected_batches=0)
            _require(state["genesis"]["cohort_sha256"] == cohort_sha)
            _require(state["meta"]["identity_id"] == composition)
            _require(_file_sha256(self._dir / _COHORT) == cohort_sha)
            # initialize already verified the caller's external receipt
            # against the registry's verified head; the CAS chain starts
            # from that exact receipt and never re-reads the global head
            # to accept someone else's advancement.
            current = _receipt_ok(expected_registry_head)
            try:
                resolved = self._registry_call(lambda: registry.identity_for(
                    split=self._split, population=self._population,
                    root=self._root))
                _require(resolved == composition)
            except DisclosureError:
                opened = self._registry_call(lambda: registry.open_identity(
                    cohort, split=self._split, population=self._population,
                    root=self._root, expected_registry_head=current))
                _require(_pin(opened.get("identity_id"))
                         and opened["identity_id"] == composition)
                current = _receipt_ok(opened["registry_head"])
            bound = self._registry_call(lambda: registry.bind_local(
                composition, cohort_sha256=cohort_sha, local_head=state["head"],
                local_seq=0, split=self._split, population=self._population,
                root=self._root, expected_registry_head=current))
            _require(isinstance(bound, Mapping)
                     and _pin(bound.get("identity_id"))
                     and bound["identity_id"] == composition
                     and bound.get("local_seq") == 0
                     and bound.get("local_head") == state["head"])
            receipt = _receipt_ok(bound["registry_head"])
            conn.execute("UPDATE meta SET value=? WHERE key='registry_seq'",
                         (str(receipt["seq"]),))
            conn.execute("UPDATE meta SET value=? WHERE key='registry_head_sha256'",
                         (receipt["head_sha256"],))
            conn.execute("COMMIT")
            in_tx = False
        except DisclosureError:
            if in_tx:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            raise
        except Exception:
            if in_tx:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            raise DisclosureError() from None
        finally:
            conn.close()
        return dict(schema=SCHEMA, status="research_only", eligible=False,
                    audience="operator", split=self._split,
                    population=self._population, frames=state["genesis"]["frames"],
                    groups=state["genesis"]["groups"],
                    cohort_sha256=cohort_sha, head=state["head"],
                    identity_id=composition, registry_seq=receipt["seq"],
                    registry_head_sha256=receipt["head_sha256"],
                    bound=bool(bound["bound"]))

    # -- disclosure -------------------------------------------------------------
    def disclose(self, registry, candidates, *, expected_head_sha256,
                 expected_registry_head, authorize_db=None):
        """Check candidates against the whole verified history; publish one batch.

        Two-phase and registry-anchored: prepare + reserve + durable local
        append happen under one local ``BEGIN IMMEDIATE``; only after the
        registry ``commit`` confirms the reserved transition does this
        return the operator-only decision, whose ``registry_receipt`` is
        the exact receipt returned by that successful ``commit`` (never a
        re-read global head). Unsupported candidates yield a suppressed
        no-op decision -- but only after ``registry.confirm_bound`` (with
        the callback on its own transaction, no ``head()`` bypass)
        confirms the exact binding agreement (cohort, local head, seq),
        the absence of a pending reservation and the caller's expected
        external head; ``registry_receipt`` is the exact confirmed
        receipt it returns.

        ``authorize_db`` is the agreed narrow hook (see
        docs/pod-disclosures.md): an optional ``authorize_db(db)``
        callable the journal passes through to ``registry.reserve``,
        ``registry.commit`` and the no-op ``registry.confirm_bound``
        check; the
        registry runs it inside its own transaction after integrity
        verification and admits only an exact ``True`` result, refusing
        otherwise, so callback exceptions are never propagated. Without a
        callback the calls stay plain (compatible with registries without
        the keyword). Journal/cohort/values-file/contract failures raise
        ``DisclosureError`` (proven refusal: nothing applied) and never
        fall back to genesis. A ``commit`` that cannot confirm its
        reserved transition after the durable local append raises
        ``DisclosureUncertain``: no positive answer, recovery only via
        ``registry.reconcile`` with the reservation's bound receipt.
        """
        _require(_pin(expected_head_sha256))
        receipt = _receipt_ok(expected_registry_head)
        _require(isinstance(registry, PodDisclosureRegistry))
        _require(authorize_db is None or callable(authorize_db))
        items = _candidate_items(candidates)
        conn = self._connect()
        moved, staged_paths, state, planned, reservation = [], set(), None, None, None
        in_tx, commit_unknown = False, False
        try:
            conn.execute("BEGIN IMMEDIATE")
            in_tx = True
            self._sweep_staging()
            state = self._load(conn, expected_head=expected_head_sha256)
            self._verify_registry_position(state, receipt)
            self._verify_cohort(state)
            self._verify_released_files(state)
            self._recheck_history(state)
            previously, allowed, allowed_entries = self._evaluate(
                state, items, staged_paths, moved)
            if not allowed:
                # No-op: the registry confirms, on its own write
                # transaction (with the callback on that same
                # transaction), that the committed binding still matches
                # this journal state exactly (cohort, local head, seq)
                # and no pending reservation exists; the returned exact
                # current receipt must equal the caller's expected head.
                # There is no bypass through a bare head() read.
                confirmed = self._confirm_bound(registry, state, receipt,
                                                authorize_db)
                # Private files of this verified no-op are removed only
                # while the write transaction is provably still active;
                # on any doubt they are kept for reuse.
                self._locked_cleanup(conn, staged_paths, moved)
                conn.execute("ROLLBACK")
                in_tx = False
                return _decision(split=self._split, population=self._population,
                                 genesis=state["genesis"], allowed=allowed,
                                 previously=previously, batch_index=None,
                                 head_before=state["head"],
                                 head_after=state["head"],
                                 registry_receipt=confirmed)
            planned = self._planned(state, allowed_entries)
            reservation = self._reserve(conn, registry, state, planned,
                                        receipt, authorize_db)
            self._apply(conn, planned, reservation)
            try:
                conn.execute("COMMIT")
            except Exception:
                # The local outcome is unknown: the commit may or may not
                # have landed. Keep every file, delete nothing, assert no
                # applied result; a fresh verified read resolves the truth.
                commit_unknown = True
                raise DisclosureUncertain(
                    reservation_id=reservation["reservation_id"],
                    local_head_after=planned["head"], applied=None) from None
            in_tx = False
        except DisclosureError:
            if commit_unknown:
                raise  # files kept, no deletion, no rollback assertion
            self._abort(conn, in_tx, staged_paths, moved)
            raise
        except RegistryError:
            self._abort(conn, in_tx, staged_paths, moved)
            raise DisclosureError() from None
        except Exception:
            self._abort(conn, in_tx, staged_paths, moved)
            raise DisclosureError() from None
        finally:
            conn.close()
        committed = self._commit(registry, reservation, planned, authorize_db)
        return _decision(split=self._split, population=self._population,
                         genesis=state["genesis"], allowed=allowed,
                         previously=previously, batch_index=state["batch"],
                         head_before=state["head"], head_after=planned["head"],
                         registry_receipt=committed)

    def _evaluate(self, state, items, staged_paths, moved):
        """Spool candidates, classify conflicts, run support checks, move files."""
        profiles = self._dir / "profiles"
        cohort_path = self._dir / _COHORT
        previous_paths = [profiles / state["released"][code]["file"]
                          for code in state["order"]]
        staged, previously = {}, []
        allowed, allowed_entries = [], {}
        try:
            for candidate in items:
                entry = state["released"].get(candidate.code)
                if entry is not None:
                    _require(candidate.profile_sha256 == entry["profile"])
                path, name, values_sha = _spool_candidate(
                    self._dir, candidate, state["genesis"]["frames"])
                staged[candidate.code] = (path, name, values_sha,
                                          candidate.profile_sha256)
                staged_paths.add(path)
                if entry is not None:
                    _require(values_sha == entry["values_sha256"])
                    previously.append(candidate.code)
            for code in previously:
                staged[code][0].unlink(missing_ok=True)
                staged_paths.discard(staged[code][0])
            if state["genesis"]["groups"] >= MIN_GROUPS:
                for candidate in items:
                    if candidate.code in state["released"]:
                        continue
                    path, name, values_sha, profile_pin = staged[candidate.code]
                    if not _supported(cohort_path, path, previous_paths,
                                      state["genesis"]["frames"]):
                        path.unlink(missing_ok=True)
                        staged_paths.discard(path)
                        continue
                    final = profiles / name
                    if final.exists():
                        _require(not final.is_symlink()
                                 and _file_sha256(final) == values_sha)
                        path.unlink(missing_ok=True)
                    else:
                        os.replace(path, final)
                        _sync_dir(profiles)
                        moved.append(final)
                    staged_paths.discard(path)
                    allowed.append(candidate.code)
                    allowed_entries[candidate.code] = dict(
                        profile=profile_pin, file=name, values_sha256=values_sha)
                    previous_paths.append(final)
        except DisclosureError:
            raise
        except Exception:
            raise DisclosureError() from None
        return previously, allowed, allowed_entries

    def _planned(self, state, allowed_entries):
        """The deterministic batch record and its planned next chain head."""
        core = dict(type="batch", schema=SCHEMA, split=self._split,
                    population=self._population, batch=state["batch"],
                    previous=state["head"],
                    cohort_sha256=state["genesis"]["cohort_sha256"],
                    released={code: allowed_entries[code]
                              for code in sorted(allowed_entries)})
        return {"core": core, "head": digest(core), "seq": state["batch"] + 1}

    def _reserve(self, conn, registry, state, planned, expected_receipt,
                 authorize_db):
        """Reserve exactly the planned transition; validate the view strictly."""
        def call():
            if authorize_db is None:
                return registry.reserve(
                    state["meta"]["identity_id"],
                    cohort_sha256=state["genesis"]["cohort_sha256"],
                    local_head_before=state["head"],
                    local_head_after=planned["head"],
                    local_seq_before=state["batch"],
                    local_seq_after=state["batch"] + 1, split=self._split,
                    population=self._population, root=self._root,
                    expected_registry_head=expected_receipt)
            return registry.reserve(
                state["meta"]["identity_id"],
                cohort_sha256=state["genesis"]["cohort_sha256"],
                local_head_before=state["head"],
                local_head_after=planned["head"],
                local_seq_before=state["batch"],
                local_seq_after=state["batch"] + 1, split=self._split,
                population=self._population, root=self._root,
                expected_registry_head=expected_receipt,
                authorize_db=authorize_db)
        view = self._registry_call(call)
        _require(isinstance(view, Mapping) and set(view) == _RESERVATION_KEYS
                 and view["reservation_status"] == "pending"
                 and _pin(view["reservation_id"])
                 and view["identity_id"] == state["meta"]["identity_id"]
                 and view["cohort_sha256"] == state["genesis"]["cohort_sha256"]
                 and view["local_head_before"] == state["head"]
                 and view["local_head_after"] == planned["head"]
                 and view["local_seq_before"] == state["batch"]
                 and view["local_seq_after"] == state["batch"] + 1
                 and type(view["created"]) is bool)
        _receipt_ok(view["registry_head"])
        _receipt_ok(view["reservation_receipt"])
        row = conn.execute("SELECT 1 FROM reservations WHERE reservation_id=?",
                           (view["reservation_id"],)).fetchone()
        _require(row is None)  # under this BEGIN IMMEDIATE: not applied yet
        return view

    def _apply(self, conn, planned, reservation):
        """Atomically persist the record, its reservation binding and receipt."""
        record = dict(planned["core"], head=planned["head"])
        bound = reservation["reservation_receipt"]
        try:
            conn.execute("INSERT INTO records VALUES(?,?)",
                         (planned["seq"],
                          _canonical(record).decode("utf-8")))
            conn.execute("INSERT INTO reservations VALUES(?,?,?,?)",
                         (planned["seq"], reservation["reservation_id"],
                          bound["seq"], bound["head_sha256"]))
            conn.execute("UPDATE meta SET value=? WHERE key='registry_seq'",
                         (str(bound["seq"]),))
            conn.execute("UPDATE meta SET value=? WHERE key='registry_head_sha256'",
                         (bound["head_sha256"],))
        except Exception:
            raise DisclosureError() from None

    def _confirm_bound(self, registry, state, receipt, authorize_db):
        """The agreed no-op seam: registry.confirm_bound, never a head() bypass.

        The registry verifies, in its own write transaction (the callback
        runs on that same transaction), the caller's expected receipt,
        the identity's verified membership, the exact binding agreement
        (cohort, local head, seq) and the absence of a pending
        reservation, and returns the exact current receipt without
        advancing. Callback and registry failures are translated into a
        proven ``DisclosureError``.
        """

        def call():
            if authorize_db is None:
                return registry.confirm_bound(
                    state["meta"]["identity_id"],
                    cohort_sha256=state["genesis"]["cohort_sha256"],
                    local_head=state["head"], local_seq=state["batch"],
                    expected_registry_head=receipt)
            return registry.confirm_bound(
                state["meta"]["identity_id"],
                cohort_sha256=state["genesis"]["cohort_sha256"],
                local_head=state["head"], local_seq=state["batch"],
                expected_registry_head=receipt, authorize_db=authorize_db)
        try:
            confirmed = call()
        except RegistryError:
            raise DisclosureError() from None
        except Exception:
            raise DisclosureError() from None
        _require(isinstance(confirmed, Mapping)
                 and set(confirmed) == _RECEIPT_KEYS
                 and type(confirmed["seq"]) is int and confirmed["seq"] >= 0
                 and _pin(confirmed["head_sha256"]))
        _require(confirmed == receipt)
        return confirmed

    def _commit(self, registry, reservation, planned, authorize_db):
        """Close the reservation; return its exact commit receipt.

        The CAS runs from the receipt this reserve interaction returned,
        with the optional in-transaction authorization. Any failure to
        obtain and strictly validate a committed view after the durable
        local append is an uncertain outcome: the batch IS applied, no
        positive decision is returned, and recovery goes exclusively
        through ``registry.reconcile`` with the reservation's bound
        receipt (the journal's own saved receipt is the same pin but the
        external one must come from ``registry.status`` or the
        operator's notes).
        """
        expected = reservation["registry_head"]

        def call():
            if authorize_db is None:
                return registry.commit(reservation["reservation_id"],
                                       local_head_after=planned["head"],
                                       expected_registry_head=expected)
            return registry.commit(reservation["reservation_id"],
                                   local_head_after=planned["head"],
                                   expected_registry_head=expected,
                                   authorize_db=authorize_db)
        try:
            view = call()
            _require(isinstance(view, Mapping)
                     and set(view) == _RESERVATION_KEYS
                     and view["reservation_status"] == "committed")
            receipt = _receipt_ok(view["registry_head"])
        except Exception:
            raise DisclosureUncertain(
                reservation_id=reservation["reservation_id"],
                local_head_after=planned["head"], applied=True) from None
        return receipt

    def _locked_cleanup(self, conn, staged_paths, moved):
        """Remove this transaction's private files only under a proven lock.

        SQLite may auto-rollback after an error and release the write
        lock before ``_abort`` runs; in that window another writer can
        reuse the content-addressed files and commit a record that
        references them. Removal therefore happens only while the write
        transaction is provably still active on this connection
        (``in_transaction``); on any doubt everything is KEPT for reuse --
        the files are content-addressed and absorbed after hash
        verification. Returns True when the files were removed.
        """
        if conn is not None and conn.in_transaction:
            self._remove(moved)
            self._remove(staged_paths)
            return True
        return False

    def _abort(self, conn, in_tx, staged_paths, moved):
        if conn is None:
            return
        if in_tx:
            self._locked_cleanup(conn, staged_paths, moved)
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass

    def _remove(self, paths):
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


__all__ = [
    "SCHEMA", "CandidateProfile", "DisclosureError", "DisclosureUncertain",
    "PodDisclosureJournal", "population_for",
]
