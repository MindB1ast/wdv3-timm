"""Isolated resident owner for loaded WD/YOLO models across portions.

One instance per process/session, for multiple portions of one
approved role, through the existing inference calculators. This is
*not* a global cache: no module-level state, nothing survives the
instance, and the one-shot path (``resident=None`` everywhere) keeps
today's behaviour byte-for-byte.

Ownership model, deliberately narrow:

* Keys are real model identities -- the canonical digest of the
  ``model_identity`` dict the calculator already computed (file
  hashes, weights hash, adapter/profile, compute/device, engine
  versions) -- plus role and device. Paths are never keys: the same
  weights at a different mount path reuse, changed bytes do not
  (different identity, new entry, old one evicted by the limits).
* Compatibility is checked before use: role and device must match
  the resident's, every calculator must carry a resolvable WD/YOLO
  identity, and the projected entry/byte limits must fit (idle
  entries are evicted LRU first; refuse if still over, without
  evicting anything).
* YOLO sharing is per-portion only: each portion gets a fresh path
  map containing exactly the paths whose *current* identity matches
  a resident entry (same path with two identities in one portion is
  a conflict and refuses). No cross-portion path dict exists, so a
  replaced file can never inherit the previous portion's object.
* The resident retains only model objects (the WD wrapper and YOLO
  models, parked on CPU between portions by the calculators' own
  ``to('cpu')``) and integer counters. Images, scores, cancellation
  state and other jobs' objects are never stored; calculators are
  referenced only for the duration of an active portion. Predictor
  result/batch references are scrubbed before a model is retained
  or released, so no source frame survives in a resident model.
* A portion is committed to the cache only by ``end_portion`` on
  the success path (the caller invokes it after final version
  verification, tail emission, fsync and confirmed publication);
  any earlier failure goes through ``abort_portion``, which parks
  and drops the portion's temporary models without capturing.
* Loads/inferences are accounted honestly per portion from the
  calculators' own counter deltas (including first-use loads), plus
  capture events. There is no dummy warmup inference: the first
  portion pays its loads in its own counters. Archive counters are
  *not* changed (see docs/pod-resident-models.md): a reusing portion
  reports wd_load/yolo_load 0 in its archive tail, which the existing
  strict checkers accept as the bounded "0 or exactly one load per
  distinct file" semantics; process-level truth lives in snapshot().

``close()`` parks every resident model to CPU and drops all model
references; ``abort_portion`` releases a failed portion without
capturing its (possibly partial) models. No schema, protocol or
Scripts/comfy code is touched by this module.
"""
import os
import threading
from pathlib import Path

from .contract import digest, require

__all__ = ["ResidentModels"]


def _identity_key(kind, device, spec):
    identity = spec.get("identity") if isinstance(spec, dict) else None
    require(type(identity) is dict and identity.get("weights_sha256"))
    return (kind, device, digest(identity))


def _spec_bytes(spec):
    total = 0
    for value in (spec.get("files") or {}).values():
        path = Path(value)
        require(path.is_file())
        total += path.stat().st_size
    return total


def _yolo_path(model_spec):
    path = model_spec.get("local_path")
    if not path:
        path = next((v for k, v in (model_spec.get("files") or {}).items()
                     if "weight" in k), None)
    require(path)
    return path


def _park(obj):
    model = getattr(obj, "model", obj)  # WD wrappers carry .model
    found = getattr(model, "to", None)
    if callable(found):
        found("cpu")


def _scrub(obj):
    """Drop predictor result/batch references (duck-typed, best effort).

    A YOLO predictor retains the last batch's Results (with source
    frames) after inference; a resident model must never retain
    them. Clearing the attributes is enough: the next call re-sets
    them. Weights and configuration on the model are untouched.
    Every holder is scrubbed -- the object itself, a wrapper's
    ``.model``, and any ``.predictor`` reachable from either (a real
    YOLO object's predictor lives on the outer wrapper, not only on
    the inner module) -- independently of any ``to()`` side effects.
    """
    holders, seen = [], set()

    def add(holder):
        if holder is not None and id(holder) not in seen:
            seen.add(id(holder))
            holders.append(holder)

    add(obj)
    add(getattr(obj, "model", None))
    for holder in list(holders):
        add(getattr(holder, "predictor", None))
    for holder in holders:
        for attr, empty in (("results", []), ("batch", None)):
            if hasattr(holder, attr):
                try:
                    setattr(holder, attr, empty)
                except Exception:
                    pass


def _release(obj):
    _scrub(obj)
    try:
        _park(obj)
    except Exception:
        pass  # release is best-effort; references are dropped regardless


class _Entry:
    __slots__ = ("key", "kind", "obj", "nbytes", "last_used", "loads",
                 "inferences", "portions")

    def __init__(self, key, kind, obj, nbytes, portion):
        self.key, self.kind, self.obj = key, kind, obj
        self.nbytes, self.last_used = nbytes, portion
        self.loads = self.inferences = self.portions = 0


class ResidentModels:
    """Resident WD/YOLO owner for one role+device in one process.

    Limits: ``max_entries`` distinct resident models and, when
    ``max_bytes > 0``, their total on-disk weights bytes. Both are
    enforced before a portion begins, evicting least-recently-used
    idle entries (parked to CPU and dropped) or refusing.
    """

    def __init__(self, *, role, device="cuda", max_entries=8, max_bytes=0):
        require(role in ("tag", "search") and type(device) is str and device
                and type(max_entries) is int and max_entries >= 1
                and type(max_bytes) is int and max_bytes >= 0)
        self.role, self.device = role, device
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self._entries = {}          # key -> _Entry (current residents)
        self._lock = threading.RLock()
        # (calcs, baselines, wd_key, yolo_maps, portion, portion_yolo_map)
        self._active = None
        self._portion = 0
        self._closed = False
        self._evictions = 0
        self._totals = dict(wd_loads=0, wd_inferences=0, yolo_loads=0,
                            yolo_inferences=0, portions=0, aborted=0,
                            capture_failed=0)

    # -- portion lifecycle ---------------------------------------------------
    def begin_portion(self, calculators, *, role, device):
        """Atomically reserve the single active portion, then begin it.

        The closed/active check, compatibility computation, limit
        fitting and slot reservation all run under the resident lock:
        a concurrent begin can only observe the finished reservation
        (and reject), never race the check. A refused begin never
        touches an existing winner's active record.
        """
        with self._lock:
            return self._begin_portion_locked(calculators, role=role,
                                              device=device)

    def _begin_portion_locked(self, calculators, *, role, device):
        """Check compatibility/limits, then share resident models in.

        Each calculator gets a fresh per-portion ``models`` map holding
        only paths proven to match a resident identity in *this*
        portion, and, when a WD entry exists, the resident WD wrapper.
        Calculators without a resident entry load lazily on first use
        exactly as before (and are captured by ``end_portion`` on
        success). Any failure here leaves no active portion behind.
        """
        calculators = list(calculators)
        portion = None
        try:
            require(not self._closed and self._active is None and calculators)
            require(role == self.role and device == self.device)
            wd_keys, yolo_maps, path_keys = set(), [], {}
            for calc in calculators:
                inference = calc.inference
                require(type(inference) is dict
                        and type(inference.get("wd")) is dict)
                wd_keys.add(_identity_key("wd", device, inference["wd"]))
                mapping = {}
                for source in inference.get("sources") or []:
                    model = source["model"]
                    key = _identity_key("yolo", device, model)
                    path = _yolo_path(model)
                    # One path, one identity within this portion.
                    require(path_keys.setdefault(path, key) == key)
                    mapping[source["name"]] = (key, path, _spec_bytes(model))
                yolo_maps.append(mapping)
            require(len(wd_keys) == 1)
            wd_key = wd_keys.pop()
            wanted = {wd_key: _spec_bytes(calculators[0].inference["wd"])}
            for mapping in yolo_maps:
                for key, _path, nbytes in mapping.values():
                    wanted[key] = nbytes
            self._fit(wanted)
            with self._lock:
                self._portion += 1
                portion = self._portion
                entry = self._entries.get(wd_key)
                portion_map = {}
                for mapping in yolo_maps:
                    for key, path, _n in mapping.values():
                        resident = self._entries.get(key)
                        if resident is not None:
                            portion_map[path] = resident.obj
                for calc in calculators:
                    if entry is not None:
                        calc.wd = entry.obj
                    calc.models = portion_map
                baselines = [(calc, dict(calc.counters))
                             for calc in calculators]
                self._active = (calculators, baselines, wd_key, yolo_maps,
                                portion, portion_map, wanted)
            return portion
        except BaseException:
            if (portion is not None and self._active is not None
                    and self._active[4] == portion):
                self._active = None
            raise

    def end_portion(self, calculators):
        """Capture newly loaded models and account this portion. Success only."""
        with self._lock:
            return self._finish(list(calculators), capture=True)

    def abort_portion(self, calculators):
        """Release a failed portion without capturing its models."""
        with self._lock:
            return self._finish(list(calculators), capture=False)

    def abort_open_portion(self, calculators):
        """Abort only if *this* portion is open (idempotent cleanup path).

        The series runner aborts on its own failures; the adapter
        additionally aborts after a post-series failure (fsync/link)
        when the portion may still be open. No-op when none is open
        or when the open portion belongs to other calculators (a
        stale abort never touches the current winner).
        """
        with self._lock:
            if self._active is None:
                return None
            if [id(c) for c in self._active[0]] != [id(c) for c in calculators]:
                return None
            return self._finish(list(calculators), capture=False)

    def _finish(self, calculators, *, capture):
        """Atomically commit (or abort) one portion.

        All new cache contents are prepared first; nothing in
        ``_entries`` changes until every capture has been prepared
        successfully. Work already performed is never lost, though:
        load/inference deltas are committed exactly once whether or
        not the cache commit succeeds (a capture failure increments
        the separate ``capture_failed`` counter instead of
        ``portions``). A failure mid-way (e.g. inside the second
        capture) discards the whole prepared cache commit, resets
        the active portion, and counts no success -- the published
        archive and the next portion are unaffected. Abort releases
        are best-effort and never raise.
        """
        require(not self._closed and self._active is not None)
        active = self._active
        (active_calcs, baselines, wd_key, yolo_maps, portion,
         portion_map, wanted) = active
        require([id(c) for c in active_calcs] == [id(c) for c in calculators])
        deltas = None
        committed = False
        try:
            deltas = dict(wd_loads=0, wd_inferences=0, yolo_loads=0,
                          yolo_inferences=0)
            for calc, base in baselines:
                now = calc.counters
                deltas["wd_loads"] += now.get("wd_load", 0) - base.get("wd_load", 0)
                deltas["wd_inferences"] += (now.get("wd_inference", 0)
                                            - base.get("wd_inference", 0))
                deltas["yolo_loads"] += (now.get("yolo_load", 0)
                                         - base.get("yolo_load", 0))
                deltas["yolo_inferences"] += (now.get("yolo_inference", 0)
                                              - base.get("yolo_inference", 0))
            totals = dict(self._totals)
            totals["wd_loads"] += deltas["wd_loads"]
            totals["wd_inferences"] += deltas["wd_inferences"]
            totals["yolo_loads"] += deltas["yolo_loads"]
            totals["yolo_inferences"] += deltas["yolo_inferences"]
            totals["portions" if capture else "aborted"] += 1
            actions, captured = [], []
            if capture:
                obj = getattr(calculators[0], "wd", None)
                if obj is not None:
                    _scrub(obj)
                    actions.append(self._capture(
                        wd_key, "wd", obj, wanted[wd_key], portion,
                        loads_delta=deltas["wd_loads"],
                        inferences_delta=deltas["wd_inferences"]))
                    captured.append(self._label(wd_key))
                seen_yolo = set()
                for mapping in yolo_maps:
                    for key, path, nbytes in mapping.values():
                        if key in seen_yolo:
                            continue
                        seen_yolo.add(key)
                        model = portion_map.get(path)
                        if model is None:
                            continue
                        _scrub(model)  # retained weights only, no last batch
                        existed = key in self._entries
                        actions.append(self._capture(
                            key, "yolo", model, nbytes, portion,
                            loads_delta=0 if existed else 1,
                            inferences_delta=0))
                        captured.append(self._label(key))
            # Commit point: only infallible assignments beyond here.
            for action in actions:
                if action[0] == "insert":
                    self._entries[action[1].key] = action[1]
                else:
                    _tag, entry, fields = action
                    entry.loads = fields["loads"]
                    entry.inferences = fields["inferences"]
                    entry.portions = fields["portions"]
                    entry.last_used = fields["last_used"]
            self._totals = totals
            committed = True
            self._active = None
        except BaseException:
            if capture and not committed and deltas is not None:
                # The work happened (loads/inferences already paid);
                # count it exactly once even though no cache entry was
                # committed -- separately from successful portions.
                failed = dict(self._totals)
                failed["wd_loads"] += deltas["wd_loads"]
                failed["wd_inferences"] += deltas["wd_inferences"]
                failed["yolo_loads"] += deltas["yolo_loads"]
                failed["yolo_inferences"] += deltas["yolo_inferences"]
                failed["capture_failed"] += 1
                self._totals = failed
            if self._active is active:
                self._active = None  # reset for the next portion
            raise
        if not capture:
            # Failed portion: park and drop every model it touched
            # (newly loaded ones are not captured; pre-existing resident
            # ones stay resident, parked). _release never raises.
            seen = set()
            for obj in [getattr(c, "wd", None) for c in calculators]:
                if obj is not None and id(obj) not in seen:
                    seen.add(id(obj))
                    _release(obj)
            for model in portion_map.values():
                if id(model) not in seen:
                    seen.add(id(model))
                    _release(model)
        return dict(portion=portion, captured=sorted(captured), **deltas)

    def _capture(self, key, kind, obj, nbytes, portion, *, loads_delta,
                 inferences_delta):
        """Prepare one capture action without mutating the cache yet."""
        existing = self._entries.get(key)
        if existing is None:
            entry = _Entry(key, kind, obj, nbytes, portion)
            entry.loads = loads_delta
            entry.inferences = inferences_delta
            entry.portions = 1
            return ("insert", entry)
        return ("update", existing,
                dict(loads=existing.loads + loads_delta,
                     inferences=existing.inferences + inferences_delta,
                     portions=existing.portions + 1, last_used=portion))

    def _fits(self, entries, new):
        return (len(entries) + len(new) <= self.max_entries
                and (not self.max_bytes
                     or sum(e.nbytes for e in entries.values())
                     + sum(new.values()) <= self.max_bytes))

    def _fit(self, wanted):
        """Evict idle LRU entries until the wanted new keys fit the limits.

        Two-phase: first prove the wanted set fits after evicting idle
        entries; only then evict. A refusal therefore mutates nothing
        (no half-evicted cache behind a failed begin). ``nbytes`` here
        is on-disk file size, a proxy bound -- loaded RAM may exceed
        it (see docs); entries count is the hard structural limit.
        """
        with self._lock:
            new = {k: v for k, v in wanted.items() if k not in self._entries}
            if self._fits(self._entries, new):
                return
            idle = sorted((e for k, e in self._entries.items()
                           if k not in wanted),
                          key=lambda e: (e.last_used, str(e.key)))
            remaining = dict(self._entries)
            victims = []
            for victim in idle:
                if self._fits(remaining, new):
                    break
                victims.append(victim)
                del remaining[victim.key]
            require(self._fits(remaining, new))  # refuse before evicting
            for victim in victims:
                self._drop(victim)

    def _drop(self, entry):
        _release(entry.obj)
        del self._entries[entry.key]
        self._evictions += 1

    @staticmethod
    def _label(key):
        return f"{key[0]}:{key[1]}:{key[2]}"

    # -- introspection / shutdown ---------------------------------------------
    def snapshot(self):
        """Resident entries + honest cumulative accounting (no job data)."""
        with self._lock:
            return dict(role=self.role, device=self.device,
                        closed=self._closed, active=self._active is not None,
                        portion=self._portion, evictions=self._evictions,
                        totals=dict(self._totals),
                        entries=[dict(key=self._label(e.key), kind=e.kind,
                                      file_bytes=e.nbytes, bytes=e.nbytes,
                                      loads=e.loads,
                                      inferences=(e.inferences if e.kind == "wd"
                                                  else None),
                                      portions=e.portions,
                                      last_used=e.last_used)
                                 for e in sorted(self._entries.values(),
                                                 key=lambda e: str(e.key))])

    def close(self):
        """Park every resident model to CPU and drop all references. Idempotent.

        Strict contract: while a portion is active this refuses
        immediately (``ValueError``) without changing any state or
        statistic -- it must never reset a running portion or move
        models under an executing ``calculate()``. After
        ``end_portion``/``abort_portion`` it closes normally; a
        second close is a no-op.
        """
        with self._lock:
            if self._closed:
                return
            require(self._active is None)
            self._closed = True
            objects, seen = [], set()
            for entry in self._entries.values():
                if id(entry.obj) not in seen:
                    seen.add(id(entry.obj))
                    objects.append(entry.obj)
            self._entries.clear()
        for obj in objects:
            _release(obj)
