"""Content identities and a loader-free DAG planner for persistent calculations."""
from dataclasses import dataclass, field
import hashlib
from importlib.metadata import PackageNotFoundError,version as package_version
import os
from pathlib import Path
import threading
import uuid
from typing import Any

from .artifact_store import StoreError, canonical_bytes, computation_key, sha256

FORMAT_FIELDS = ('tag_separator', 'replace_underscores', 'escape_parentheses')
RESOURCE_FIELDS = ('image_batch_size', 'region_batch_size', 'sam_batch_size',
                   'cache_mode','cache_dataset_root','cache_refresh',
                   'schedule','low_memory_mode','reserve_mib','tree_limit_mib','poll_seconds')


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _ntfs_change_time(path):
    """NTFS ChangeTime via GetFileInformationByHandleEx; None when unavailable.

    Python st_ctime on Windows is the creation time, not a change marker, so it
    is never used here. Any read failure or a zero timestamp means the caller
    must refuse to reuse a cached digest.
    """
    import ctypes
    from ctypes import wintypes

    class FILE_BASIC_INFO(ctypes.Structure):
        _fields_ = [('CreationTime', wintypes.LARGE_INTEGER),
                    ('LastAccessTime', wintypes.LARGE_INTEGER),
                    ('LastWriteTime', wintypes.LARGE_INTEGER),
                    ('ChangeTime', wintypes.LARGE_INTEGER),
                    ('FileAttributes', wintypes.DWORD)]

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.HANDLE]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                                      wintypes.LPVOID, wintypes.DWORD]
    kernel32.GetFileInformationByHandleEx.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x02000000, None)
    invalid = ctypes.c_void_p(-1).value
    if handle is None or handle in (0, invalid):
        return None
    try:
        info = FILE_BASIC_INFO()
        if not kernel32.GetFileInformationByHandleEx(handle, 0, ctypes.byref(info),
                                                     ctypes.sizeof(info)):
            return None
        return info.ChangeTime or None
    finally:
        kernel32.CloseHandle(handle)


def _file_snapshot(path):
    """File snapshot for digest reuse; 'usable' is False when info is unreliable."""
    stat = os.stat(path)  # OSError propagates like file_digest
    size, mtime = stat.st_size, stat.st_mtime_ns
    identity = (stat.st_dev, stat.st_ino)
    if os.name == 'posix':
        marker = ('ctime_ns', stat.st_ctime_ns)
    else:
        change_time = _ntfs_change_time(path)
        marker = ('ntfs_change_time', change_time) if change_time is not None else None
    identity_known = identity != (0, 0) and identity[1] not in (None, 0)
    usable = identity_known and marker is not None
    return dict(size=size, mtime=mtime, identity=identity if identity_known else None,
                marker=marker, usable=usable)


class FileDigestCache:
    """Digest memoisation for one series call; no cross-request state.

    Reuse requires an exact match of the recorded file snapshot: size,
    mtime_ns, file identity (st_dev, st_ino) and a content-change marker
    (Unix st_ctime_ns; Windows NTFS ChangeTime, never the creation time).
    Unreliable or unavailable information refuses reuse and re-hashes.
    Only digests computed by a real read inside this request are stored.
    """

    def __init__(self):
        self._entries = {}
        self._lock = threading.Lock()
        self._closed = False

    def digest(self, path):
        path = Path(path)
        with self._lock:
            if self._closed:
                return file_digest(path)
            resolved = str(path.resolve())
            record = self._entries.get(resolved)
            snapshot = _file_snapshot(path)
            if record is not None and snapshot['usable'] and record['snapshot'] == snapshot:
                return record['digest']
        digest = file_digest(path)
        after = _file_snapshot(path)
        with self._lock:
            if self._closed:
                return digest
            if not snapshot['usable'] or not after['usable']:
                return digest
            if after != snapshot:
                # The file changed while it was hashed: the digest cannot be
                # trusted for this request, so refuse it and cache nothing.
                raise StoreError(f"Resource file changed while hashing: {path}")
            self._entries[resolved] = dict(snapshot=snapshot, digest=digest)
        return digest

    def close(self):
        with self._lock:
            self._entries.clear()
            self._closed = True



def pixel_identity(image):
    return computation_key('pixels', dict(size=list(image.size), mode=image.mode,
                           pixels=sha256(image.tobytes()), decode='exif-rgb-white-alpha-v1'))


def model_identity(spec, digest_cache=None, respect_pin=True):
    """Resolve only explicit local files or an explicit pin; never call a loader."""
    files = spec.get('files', {})
    local_ready=bool(files) and all(Path(path).is_file() for path in files.values())
    if respect_pin and spec.get('identity') and (spec.get('_resolved_identity') or not local_ready):
        identity = spec['identity']
        if not isinstance(identity, dict) or not identity.get('weights_sha256'):
            raise StoreError('Invalid pinned model identity')
        return {**identity,**{field:spec[field] for field in ('compute','adapter','profile') if field in spec}}
    if not files or not any('weight' in name for name in files):
        return None
    if not all(Path(path).is_file() for path in files.values()):
        return None
    hashes={name:(digest_cache.digest(path) if digest_cache is not None
                  else file_digest(path))
            for name,path in sorted(files.items())}
    versions={}
    for package in ('torch','timm','ultralytics','transformers','Pillow'):
        try:versions[package]=package_version(package)
        except PackageNotFoundError:versions[package]=None
    return dict(files=hashes,
                weights_sha256=sha256(canonical_bytes({name:value for name,value in hashes.items() if 'weight' in name})),
                adapter=spec.get('adapter', 'wdv3-v1'), profile=spec.get('profile', {}),
                compute=spec.get('compute', {}),engines=versions)


def policy_snapshot(options=None, sources=None, postprocessing=None):
    options = options or {}
    return dict(version=1, options={k: v for k, v in options.items()
                                  if k not in FORMAT_FIELDS + RESOURCE_FIELDS},
                sources=sources or [], postprocessing=postprocessing or [])


def format_snapshot(options=None):
    options = options or {}
    return dict(version=1, tag_separator=options.get('tag_separator', ', '),
                replace_underscores=options.get('replace_underscores', True),
                escape_parentheses=options.get('escape_parentheses', True))


@dataclass(frozen=True)
class Stage:
    stage: str
    inputs: dict
    dependencies: tuple = ()
    source: str | None = None
    image_id: str | None = None
    model: dict | None = None
    version: int = 1
    key: str = field(init=False)

    def __post_init__(self):
        identity = model_identity(self.model) if self.model is not None else None
        object.__setattr__(self, 'key', computation_key(self.stage, dict(inputs=self.inputs,
                           dependencies=list(self.dependencies), model=identity), version=self.version))

    def data(self):
        return dict(stage=self.stage, inputs=self.inputs, dependencies=list(self.dependencies),
                    source=self.source, image_id=self.image_id, model=self.model,
                    version=self.version, computation_key=self.key)


def plan(store, stages, *, mode='reuse', refresh=(), carry=()):
    if mode not in ('reuse', 'reuse_only', 'refresh'):
        raise StoreError('Unknown inference mode')
    stages = list(stages)
    keys = set()
    actions = []
    invalidated = set()
    carried = set(carry)
    for stage in stages:
        if stage.key in keys:
            continue
        if not set(stage.dependencies).issubset(keys):
            raise StoreError('Stages must be an ordered DAG; dependency missing')
        keys.add(stage.key)
        selected = mode == 'refresh' and (not refresh or stage.stage in refresh or stage.source in refresh or stage.key in refresh)
        dependent = bool(set(stage.dependencies) & invalidated)
        forced = stage.key in carried
        action = dict(stage.data(), **{k:v for k,v in store.lookup(stage.key).items() if k != 'computation_key'})
        if stage.model is not None and model_identity(stage.model) is None:
            action.update(status='missing', reason='unresolved_identity')
        elif selected or dependent or forced:
            action.update(status='invalidated',
                          reason='refresh_selected' if selected else 'dependency_refreshed')
            action.pop('artifact_id', None)
        if action['status'] != 'reused':
            invalidated.add(stage.key)
        actions.append(action)
    return dict(schema_version=1, mode=mode, refresh=list(refresh), actions=actions,
                ready=all(a['status'] == 'reused' for a in actions))


LOADER_ORDER = {'yolo': 0, 'sam': 1, 'wd': 2}
_GEOMETRY_STAGES = ('yolo_geometry', 'sam_geometry')


def stage_loader(stage_name):
    """Map a persistent stage name to its model loader family."""
    if stage_name.startswith('wd_'):
        return 'wd'
    if stage_name.startswith('yolo_'):
        return 'yolo'
    if stage_name.startswith('sam_'):
        return 'sam'
    return None


def stage_levels(stages):
    """Dependency levels for an ordered DAG; duplicate keys keep the first level."""
    levels = {}
    for stage in stages:
        if stage.key in levels:
            continue
        if not set(stage.dependencies).issubset(levels):
            raise StoreError('Stages must be an ordered DAG; dependency missing')
        levels[stage.key] = (max(levels[d] for d in stage.dependencies) + 1
                             if stage.dependencies else 0)
    return levels


def _summary(action):
    return {key: action[key] for key in
            ('computation_key', 'stage', 'source', 'image_id', 'status', 'reason')
            if key in action}


def _empty_regions(store, artifact_id):
    try:
        payload = store.load(artifact_id)['payload']
    except StoreError:
        return None
    if isinstance(payload, dict) and isinstance(payload.get('regions'), list):
        return not payload['regions']
    return None


def plan_groups(store, stages, *, mode='reuse', refresh=(), carry=(), deferred=(), uses=None):
    """Loader-free multi-model plan grouped by dependency wave and weights.

    Geometry sources stay at their dependency level (YOLO before SAM); all WD
    actions share one final wave, so full-frame and crop inputs reuse one model
    stage. Deferred entries carry no invented keys: crop keys appear only after
    compatible geometry exists. Cascade children whose cached parent has no
    regions are skipped without creating a group or a call.
    """
    stages = list(stages)
    base = plan(store, stages, mode=mode, refresh=refresh, carry=carry)
    levels = stage_levels(stages)
    uses = uses or {}
    occurrences = {}
    for stage in stages:
        occurrences[stage.key] = occurrences.get(stage.key, 0) + 1
    actions = base['actions']
    by_key = {action['computation_key']: action for action in actions}
    for action in actions:
        key = action['computation_key']
        action['level'] = levels[key]
        loader = stage_loader(action['stage'])
        action['loader'] = loader
        if action.get('consumers') is None and key in uses:
            action['consumers'] = list(uses[key])
        identity = model_identity(action['model']) if action.get('model') is not None else None
        if (identity is not None and loader == 'sam'
                and isinstance(action.get('model'), dict)
                and action['model'].get('settings') is not None):
            # Settings select a compatible loader/backend even for identical files.
            identity = dict(identity, settings=action['model']['settings'])
        action['model_key'] = (sha256(canonical_bytes({'loader': loader, 'identity': identity}))
                               if identity is not None and loader is not None else None)
    # Cascade children: dependencies are parent geometry stages.
    for action in actions:
        if action['stage'] not in _GEOMETRY_STAGES or not action['dependencies']:
            continue
        states = []
        for dependency in action['dependencies']:
            parent = by_key.get(dependency)
            if parent is None:
                states.append('pending')
            elif parent['status'] == 'skipped':
                states.append('empty')
            elif parent['status'] != 'reused':
                states.append('pending')
            else:
                empty = _empty_regions(store, parent.get('artifact_id'))
                states.append('empty' if empty else ('pending' if empty is None else 'ready'))
        if 'empty' in states:
            action.update(status='skipped', reason='no_parent_regions')
            action.pop('artifact_id', None)
        elif 'pending' in states:
            action.update(status='deferred', reason='dependency_pending')
            action.pop('artifact_id', None)
    deferred_rows = [dict(row) for row in deferred]
    for action in actions:
        if action['status'] == 'deferred':
            deferred_rows.append(_summary(action))
        elif action['status'] == 'skipped':
            # Skipped cascade children stay visible in skipped, not deferred.
            pass
    geometry_levels = [action['level'] for action in actions
                       if action['loader'] in ('yolo', 'sam')]
    wd_wave = max(geometry_levels) + 1 if geometry_levels else 0
    grouped = {}
    actionable = mode != 'reuse_only'
    for action in actions:
        loader = action['loader']
        key = action['computation_key']
        if action['status'] not in ('missing', 'invalidated'):
            continue
        if action.get('reason') in ('unresolved_identity', 'dependency_pending'):
            continue
        if action.get('model_key') is None:
            continue
        wave = wd_wave if loader == 'wd' else action['level']
        if not actionable:
            continue
        group_key = (wave, LOADER_ORDER.get(loader, 9), action['model_key'])
        group = grouped.get(group_key)
        if group is None:
            group = grouped[group_key] = dict(
                group_id=sha256(canonical_bytes(list(group_key))), wave=wave,
                loader=loader, model_key=action['model_key'], order=len(grouped),
                keys=[], stages=[], sources=[])
        if key not in group['keys']:
            group['keys'].append(key)
        if action['stage'] not in group['stages']:
            group['stages'].append(action['stage'])
        if action.get('source') and action['source'] not in group['sources']:
            group['sources'].append(action['source'])
    groups = sorted(grouped.values(), key=lambda g: (g['wave'], g['order'], g['group_id']))
    for index, group in enumerate(groups):
        group['position'] = index
    estimated = {name: 0 for name in ('wd_full', 'wd_crop', 'yolo_geometry', 'sam_geometry')}
    for group in groups:
        for key in group['keys']:
            stage = by_key[key]['stage']
            estimated[stage] = estimated.get(stage, 0) + 1
    missing = [_summary(a) for a in actions if a['status'] in ('missing', 'invalidated')]
    skipped = [_summary(a) for a in actions if a['status'] == 'skipped']
    reused = [a['computation_key'] for a in actions if a['status'] == 'reused']
    shared = sorted({key for key, count in occurrences.items()
                     if count > 1 or len(uses.get(key, ())) > 1})
    ready = all(a['status'] in ('reused', 'skipped') for a in actions) and not deferred_rows
    return dict(schema_version=1, mode=mode, refresh=list(refresh), actions=actions,
                groups=groups, ready=ready, reused=reused, missing=missing,
                skipped=skipped, deferred=deferred_rows, shared=shared,
                estimated_calls=estimated, levels=levels)


def cascade_stages(image_id, pixels, cascade_plan, model_specs):
    """Build ordered persistent stages for a compiled cascade plan, without I/O.

    `model_specs` binds each stage_id to a loader-free model specification
    (pinned identity or explicit local files). A child depends on its parent;
    plan_groups resolves empty cached parents without loading the child model.
    """
    from .cascade import compile_plan
    compiled = compile_plan(cascade_plan)
    specs = {stage.stage_id: model_specs[stage.stage_id] for stage in compiled.stages}
    stages, keys = [], {}
    for stage in compiled.stages:
        if stage.kind == 'yolo':
            detector = stage.detector or {}
            geometry = dict(kind='yolo', confidence=detector.get('confidence', .25),
                            classes=detector.get('classes', [0]))
            name = 'yolo_geometry'
        else:
            source = stage.sam_source or {}
            geometry = {key: source.get(key, default) for key, default in (
                ('kind', 'sam'), ('prompt', source.get('prompt', '')),
                ('confidence', .5), ('mask_threshold', .5),
                ('min_mask_area_px', 1), ('max_regions', 64))}
            name = 'sam_geometry'
        dependencies = ((keys[stage.parent_stage],) if stage.parent_stage else ())
        item = Stage(name, dict(pixels=pixels, geometry=geometry), dependencies=dependencies,
                     source=stage.stage_id, image_id=image_id, model=specs[stage.stage_id])
        stages.append(item)
        keys[stage.stage_id] = item.key
    return stages


class LeaseHeartbeat:
    def __init__(self, store, claim, seconds=120):
        self.store, self.claim, self.seconds = store, claim, seconds
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.wait(self.seconds / 3):
            try:
                self.store.heartbeat(self.claim, lease_seconds=self.seconds)
            except Exception as exc:
                self.error = exc
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def execute(store, calculation_plan, executors, *, run_id=None) -> dict[str, Any]:
    """Executors are lazy callables(action, dependency records), invoked only on misses."""
    if calculation_plan.get('schema_version') != 1:
        raise StoreError('Unsupported plan version')
    run_id = run_id or uuid.uuid4().hex
    report: dict[str, Any] = dict(schema_version=1, run_id=run_id, actions=[])
    refs = {}
    for action in calculation_plan['actions']:
        row = {k:v for k,v in action.items() if k not in ('inputs', 'model')}
        key = action['computation_key']
        missing_deps = [key for key in action['dependencies'] if key not in refs]
        if missing_deps:
            row.update(status='missing', reason='dependency_missing', missing=missing_deps)
        elif action['reason'] == 'unresolved_identity':
            row.update(status='missing', reason='unresolved_identity')
        else:
            hit = store.lookup(key)
            force = action['reason'] in ('refresh_selected', 'dependency_refreshed')
            if not force and hit['status'] == 'reused':
                row.update(hit)
                refs[key] = hit['artifact_id']
            elif calculation_plan['mode'] == 'reuse_only' and action['stage'] not in ('policy', 'text', 'evidence', 'crop'):
                row.update(hit)
            elif action['stage'] not in executors:
                row.update(status='missing', reason='executor_unavailable')
            else:
                claim = store.claim(key, refresh=force)
                if claim['status'] == 'reused':
                    row.update(claim)
                    refs[key] = claim['artifact_id']
                elif claim['status'] == 'waiting':
                    row.update(status='waiting', reason='active_owner')
                else:
                    try:
                        deps = [store.load(refs[d]) for d in action['dependencies']]
                        with LeaseHeartbeat(store, claim) as lease:
                            value = executors[action['stage']](action, deps)
                            if lease.error:
                                raise lease.error
                            ref = store.publish(claim, action['stage'], value.get('payload', value),
                                                dependencies=[refs[d] for d in action['dependencies']]+value.get('artifact_dependencies',[]),
                                                blobs=value.get('blobs'), run_id=run_id)
                        refs[key] = ref
                        row.update(status='computed', reason='refresh' if force else 'cache_miss', artifact_id=ref)
                    except Exception as exc:
                        try:
                            store.release(claim)
                        except StoreError:
                            pass
                        row.update(status='failed', reason=type(exc).__name__, detail=str(exc))
        row['parent_refs'] = [refs[d] for d in action['dependencies'] if d in refs]
        report['actions'].append(row)
    report['complete'] = len(refs) == len(calculation_plan['actions'])
    return report
