"""Low-RAM staged_cpu schedule for ComfyUI Tag Folder.

The frame path in comfy_processing.tag_folder stays unchanged. When the
options select schedule=staged_cpu, planning and heavy stages go through
comfy_persistent_runtime.SeriesRunner over the dataset ArtifactStore. The
parent never loads model weights: groups run as monitored child processes
unless explicit test hooks/runner_factory are supplied.
"""

from copy import deepcopy
from pathlib import Path
import json

from .Scripts.artifact_store import ArtifactStore, StoreError
from .Scripts.evidence import Bundle
from .Scripts.inference_plan import file_digest
from .Scripts.low_ram_mode import schedule_settings, normalize_limits


class StagedFolderError(RuntimeError):
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


class StagedFolderCancelled(StagedFolderError):
    pass


def comfy_cancelled():
    """Non-raising ComfyUI interruption check (false outside ComfyUI)."""
    try:
        from comfy import model_management as management
    except ImportError:
        return False
    check = getattr(management, 'processing_interrupted', None)
    if not callable(check):
        return False
    try:
        return bool(check())
    except Exception:
        return False


def _is_cancelled(cancel):
    if comfy_cancelled():
        return True
    if cancel is None:
        return False
    if hasattr(cancel, 'is_set'):
        try:
            return bool(cancel.is_set())
        except Exception:
            return False
    if callable(cancel):
        try:
            return bool(cancel())
        except Exception:
            return False
    return bool(cancel)


def _sam_local_files(settings):
    from .comfy_processing import sam_folder
    checkpoint = Path(str(settings.get('checkpoint', ''))).expanduser()
    folder = checkpoint.parent if checkpoint.suffix else checkpoint
    if settings.get('model_id') == 'unsloth/sam3.1':
        folder = sam_folder(str(checkpoint), str(folder), False)
    if not folder.is_dir():
        raise ValueError(f'staged_cpu: SAM folder not found: {folder}')
    required = ('model.safetensors', 'config.json', 'tokenizer_config.json')
    if any(not (folder / name).is_file() for name in required):
        raise ValueError(
            f'staged_cpu: incomplete local SAM folder {folder}; '
            'model.safetensors, config.json and tokenizer files are required before start')
    if not any((folder / name).is_file() for name in
               ('processor_config.json', 'preprocessor_config.json')):
        raise ValueError(f'staged_cpu: SAM processor_config.json is missing in {folder}')
    if not ((folder / 'tokenizer.json').is_file()
            or ((folder / 'vocab.json').is_file() and (folder / 'merges.txt').is_file())):
        raise ValueError(f'staged_cpu: SAM tokenizer files are missing in {folder}')
    return folder


def staged_settings(files, runtime, options=None, *, detectors=None, sam_model=None,
                    sources=None):
    """Validate staged_cpu conflicts before plan/model/file work.

    Returns None for the legacy frame schedule (old graphs keep working).
    """
    options = dict(options or {})
    try:
        settings = schedule_settings(options)
    except ValueError as exc:
        raise ValueError(f'staged_cpu: {exc}') from exc
    if settings['schedule'] != 'staged_cpu':
        return None
    if settings['low_memory_mode'] is not True:
        raise ValueError('schedule=staged_cpu requires low_memory_mode=true')
    limits = normalize_limits(**settings['limits'])

    cache_mode = options.get('cache_mode', 'reuse')
    if cache_mode not in ('reuse', 'reuse_only', 'refresh'):
        raise ValueError(
            'schedule=staged_cpu requires persistent storage: set calculation_mode '
            '(cache_mode) to reuse, reuse_only or refresh; cache_mode=off is incompatible')
    if not isinstance(files, dict) or not isinstance(files.get('paths'), list) \
            or not files['paths']:
        raise ValueError('staged_cpu Tag Folder requires a nonempty files selection')

    override = str(options.get('cache_dataset_root', '') or '').strip()
    if override:
        from .comfy_automatic_cache import cache_dataset_root
        root = cache_dataset_root(override)
        if not root.is_dir():
            raise ValueError(f'staged_cpu: cache_dataset_root does not exist: {root}')
    else:
        raw_root = files.get('root')
        if not raw_root:
            raise ValueError('staged_cpu: Tag Folder files have no dataset root and '
                             'cache_dataset_root is empty')
        root = Path(raw_root).resolve()
        if not root.is_dir():
            raise ValueError(f'staged_cpu: dataset root does not exist: {root}')
    for path in files['paths']:
        resolved = Path(path).resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f'staged_cpu: frame {path} is outside persistent dataset root {root}; '
                'leave cache_dataset_root empty for Tag Folder or point it at the '
                'dataset containing the selected frames') from exc
        if any(part == '.wdv3' for part in relative.parts):
            raise ValueError(f'staged_cpu: frame cannot live inside the .wdv3 store: {path}')

    from .comfy_nodes import DeferredWDRuntime
    if not isinstance(runtime, DeferredWDRuntime):
        raise ValueError(
            'schedule=staged_cpu requires lazy Load Tagger Model without loaded weights '
            '(DeferredWDRuntime); a preloaded or incompatible WD resource is present '
            'in the parent process')
    if getattr(runtime, '_network', None) is not None:
        raise ValueError(
            'schedule=staged_cpu cannot run with preloaded WD weights in the parent '
            'process; reload the workflow or disconnect the earlier WD consumer')
    directory = getattr(runtime, 'directory', None)
    if not directory or not Path(directory).is_dir():
        raise ValueError('staged_cpu requires a local WD model directory')
    if not any((Path(directory) / name).is_file()
               for name in ('model.safetensors', 'pytorch_model.bin')):
        raise ValueError(f'staged_cpu requires local WD weights in {directory}')

    configs, models = detectors or ([], {})
    if models:
        raise ValueError(
            'schedule=staged_cpu requires unloaded YOLO resources; a preloaded detector '
            'model is present in the parent process')
    from .comfy_evidence import detector_path
    for config in configs:
        path = detector_path(config.model_path).resolve()
        if not path.is_file():
            raise ValueError(f'staged_cpu requires local YOLO weight file for '
                             f'{config.name}: {path} (downloads are not started)')
        if config.device not in ('auto', 'cpu'):
            raise ValueError(f'staged_cpu supports CPU YOLO only; detector {config.name} '
                             f'uses device={config.device}')

    if sources:
        if not isinstance(sam_model, dict):
            raise ValueError('staged_cpu SAM sources require sam_model settings')
        if sam_model.get('backend', 'auto') not in ('auto', 'transformers'):
            raise ValueError('staged_cpu supports only Transformers SAM 3.1 CPU backend')
        if sam_model.get('device', 'auto') not in ('auto', 'cpu'):
            raise ValueError('staged_cpu supports CPU SAM only; select device cpu or auto')
        _sam_local_files(sam_model)

    from .comfy_config import unique_names
    unique_names([c.name for c in configs] + [s['name'] for s in (sources or [])])
    return dict(schedule='staged_cpu', low_memory_mode=True, limits=limits,
                store_root=root, mode=cache_mode,
                refresh=[s.strip() for s in str(options.get('cache_refresh', '')).split(',')
                         if s.strip()],
                options=options)


def build_staged_inference(runtime, *, detectors=None, sam_model=None, sources=None):
    """Build the same lazy inference keys as comfy_automatic_cache.cached_evidence."""
    from .comfy_evidence import detector_path, model_identity
    from .comfy_config import unique_names
    configs, models = detectors or ([], {})
    unique_names([c.name for c in configs] + [s['name'] for s in (sources or [])])
    branches = []
    for config in configs:
        path = detector_path(config.model_path).resolve()
        if not path.is_file():
            raise ValueError(f'staged_cpu: local YOLO weight file is missing: {path}')
        rules = {k: v for k, v in config.to_dict().items()
                 if k not in ('name', 'model_path', 'confidence', 'classes')}
        branches.append(dict(
            kind='yolo', name=config.name, confidence=config.confidence,
            classes=config.classes, rules=rules,
            model=dict(local_path=str(path), files={'weights': str(path)},
                       adapter='legacy-yolo-v1', compute={'device': config.device})))
    if sources:
        settings = dict(sam_model)
        if settings.get('device', 'auto') in ('auto', 'cpu'):
            settings['device'] = 'cpu'
        checkpoint = Path(str(settings.get('checkpoint', '')))
        folder = checkpoint.parent if checkpoint.suffix else checkpoint
        files = {}
        if folder.is_dir():
            for p in folder.iterdir():
                if p.is_file() and p.name in (
                        'model.safetensors', 'config.json', 'processor_config.json',
                        'preprocessor_config.json', 'tokenizer_config.json', 'tokenizer.json',
                        'vocab.json', 'merges.txt'):
                    key = 'weights' if p.name == 'model.safetensors' else p.name
                    files[key] = str(p.resolve())
        for source in sources:
            spec = dict(files=files, settings=settings, adapter='legacy-sam-v1',
                        compute={'device': settings.get('device', 'auto')})
            branches.append(dict(source, kind='sam', model=spec))
    # The pinned identity matches cached_evidence/frame path; local_path lets the
    # isolated worker load the same local files (identity remains schedule-neutral).
    wd = dict(model_id=getattr(runtime, 'model_id', 'custom-wd'),
              identity=model_identity(runtime))
    directory = getattr(runtime, 'directory', None)
    if directory is not None:
        wd['local_path'] = str(directory)
    return dict(schema_version=1, wd=wd, sources=branches)


def plan_summary(plan, frame_count=0):
    plan = dict(plan or {})
    groups = []
    for group in plan.get('groups', []) or []:
        groups.append(dict(
            group_id=group.get('group_id'), wave=group.get('wave'),
            loader=group.get('loader'), stages=list(group.get('stages', [])),
            sources=list(group.get('sources', [])), keys=len(group.get('keys', [])),
            model_key=group.get('model_key')))
    return dict(
        schema_version=1, schedule='staged_cpu', mode=plan.get('mode'),
        ready=bool(plan.get('ready')), frames=frame_count, variants=plan.get('variants', []),
        groups=groups, reused=len(plan.get('reused', []) or []),
        missing=len(plan.get('missing', []) or []),
        skipped=len(plan.get('skipped', []) or []),
        deferred=len(plan.get('deferred', []) or []),
        shared=list(plan.get('shared', []) or []),
        deferred_regions=len(plan.get('deferred', []) or []),
        estimated_calls=dict(plan.get('estimated_calls', {}) or {}))


def _monitor_summary(monitor_reports):
    reports = [row for row in monitor_reports if isinstance(row, dict)]
    def collect(key):
        values = [row.get('overall', {}).get(key) for row in reports]
        values = [value for value in values if isinstance(value, (int, float))]
        return max(values) if values else None
    available = [row.get('overall', {}).get('min_available_bytes') for row in reports]
    available = [value for value in available if isinstance(value, (int, float))]
    phases = {}
    for row in reports:
        for phase in row.get('phases', []) or []:
            entry = phases.setdefault(phase.get('name'), {'samples': 0, 'elapsed_seconds': 0.0})
            entry['samples'] += int(phase.get('samples', 0))
            entry['elapsed_seconds'] += float(phase.get('elapsed_seconds', 0.0))
    return dict(
        groups=len(reports),
        peak_private_bytes=collect('peak_private_bytes'),
        peak_rss_bytes=collect('peak_rss_bytes'),
        min_available_bytes=min(available) if available else None,
        phases=phases)


def _summary(series, plan, settings, events, status):
    series = dict(series or {})
    group_reports = list(series.get('groups', []) or [])
    counters = dict(series.get('counters', {}) or {})
    cache = {'reused': len(plan.get('reused', []) or []),
             'computed': 0, 'failed': 0, 'waiting': 0, 'missing': 0}
    monitors = []
    groups = []
    known_groups = {group.get('group_id'): group
                    for group in plan_summary(plan).get('groups', [])}
    for group in group_reports:
        report = group.get('report') or {}
        planned = known_groups.get(group.get('group_id'), {})
        for action in report.get('actions', []) or []:
            state = action.get('status', 'missing')
            cache[state] = cache.get(state, 0) + 1
        if isinstance(report.get('monitor'), dict):
            monitors.append(report['monitor'])
        execution = {
            key: report.get(key) for key in
            ('status', 'failure', 'stop_reason', 'diagnosis', 'pid', 'root_pid')
            if report.get(key) is not None
        }
        groups.append(dict(
            group_id=group.get('group_id'), wave=group.get('wave'),
            loader=group.get('loader'), stages=list(planned.get('stages', [])),
            sources=list(planned.get('sources', [])),
            keys=len(group.get('keys', [])),
            complete=bool(report.get('complete')), execution=execution,
            monitor=report.get('monitor') if isinstance(report.get('monitor'), dict) else None))
    issues = list(series.get('issues', []) or [])
    diagnosis = None
    if issues:
        first = issues[0]
        diagnosis = first.get('diagnosis') or first.get('reason') or str(first)
        details = [action.get('detail') for action in first.get('actions', []) or []
                   if action.get('detail')]
        if details and (diagnosis in ('group_failed', 'incomplete') or not first.get('diagnosis')):
            diagnosis = details[0]
    return dict(
        schema_version=1, kind='staged_cpu', status=status, schedule='staged_cpu',
        mode=settings.get('mode'), run_id=series.get('run_id'),
        complete=bool(series.get('complete')) and status == 'complete',
        plan=plan_summary(plan, len(plan.get('frames', []) or [])),
        progress=deepcopy(events), last_stage=(events[-1].get('stage') if events else None),
        groups=groups, monitors=monitors, monitor=monitors,
        memory=_monitor_summary(monitors),
        limits=dict(settings.get('limits') or {}),
        cache=cache, counters=counters, model_calls=counters,
        geometry_attempts=dict(series.get('geometry_attempts', {}) or {}),
        issues=issues, diagnosis=diagnosis)


def _raise_cancelled(message, summary):
    try:
        from comfy import model_management as management
        throw = getattr(management, 'throw_exception_if_processing_interrupted', None)
        if callable(throw):
            throw()
    except ImportError:
        pass
    error = StagedFolderCancelled(message, report=summary)
    raise error


def _output_paths(files, options, output_directory, save_txt, save_json, overwrite,
                  save_settings, root):
    from .Scripts import result_files
    file_settings = result_files.save_settings(
        save_settings, overwrite=overwrite, txt=save_txt, json=save_json)
    destinations = {}
    if save_txt or save_json or file_settings['save_package']:
        directory = file_settings['directory_override'] or output_directory
        if not directory or not str(directory).strip():
            raise ValueError('Output directory must not be empty')
        out = Path(directory).expanduser().resolve()
        used = set()
        paths = files['paths']
        inputs = {Path(path).resolve() for path in paths}
        for path in paths:
            path = Path(path).resolve()
            base = path.relative_to(Path(files['root']).resolve())
            targets = result_files.plan_files(
                out, base, file_settings, txt=save_txt, json=save_json)
            for plan in targets.values():
                if plan.path in used or plan.path in inputs:
                    raise FileExistsError(f'Output paths collide: {plan.path}')
                used.add(plan.path)
            destinations[path] = targets
    return file_settings, destinations, out if (save_txt or save_json or file_settings['save_package']) else None


def run_staged_folder(files, runtime, options, *, detectors=None, sam_model=None,
                      sources=None, sam_batch_size=1, output_directory=None,
                      save_txt=False, save_json=False, overwrite=False, progress=None,
                      postprocessing=None, snapshot=None, save_settings=None, report=None,
                      package_images=None, cancel=None, hooks=None, runner_factory=None,
                      status_callback=None):
    """Execute one Tag Folder call using the staged_cpu persistent schedule."""
    settings = staged_settings(files, runtime, options, detectors=detectors,
                               sam_model=sam_model, sources=sources)
    if settings is None:
        raise ValueError('run_staged_folder requires schedule=staged_cpu')
    options = dict(options or {})
    root = settings['store_root']
    from .Scripts.tag_postprocessing import validate_chain, apply_chain
    chain = validate_chain([] if postprocessing is None else postprocessing)
    file_settings, destinations, out = _output_paths(
        files, options, output_directory, save_txt, save_json, overwrite,
        save_settings, root)
    if snapshot is not None and (save_txt or save_json or file_settings['save_package']):
        from .comfy_workflow_snapshot import publish_folder_snapshot
        used = {plan.path for plans in destinations.values() for plan in plans.values()}
        publish_folder_snapshot(out, snapshot, used)

    paths = [Path(path).resolve() for path in files['paths']]
    frames = []
    for index, path in enumerate(paths, 1):
        relative = path.relative_to(root).as_posix()
        frames.append(dict(id=relative, relative_path=relative,
                           image_sha256=file_digest(path)))
    inference = build_staged_inference(
        runtime, detectors=detectors, sam_model=sam_model, sources=sources)
    variants = {'default': {'inference': inference, 'options': deepcopy(options)}}
    store = ArtifactStore(root)
    events = []

    def emit(event):
        record = dict(event)
        events.append(record)
        if status_callback is not None:
            status_callback(record)

    def effective_cancel():
        return _is_cancelled(cancel)

    runner_kwargs = dict(options=dict(options), limits=settings['limits'],
                         cancel=effective_cancel, hooks=hooks)
    if runner_factory is not None:
        runner = runner_factory(store, variants, **runner_kwargs)
    else:
        from .comfy_persistent_runtime import SeriesRunner
        runner = SeriesRunner(store, variants, **runner_kwargs)

    plan = runner.plan(frames, mode=settings['mode'], refresh=settings['refresh'])
    summary_plan = plan_summary(plan, len(frames))
    emit(dict(stage='plan', total_frames=len(frames), plan=summary_plan))
    if progress is not None:
        progress(0, max(1, len(summary_plan['groups'])))

    original_run_group = getattr(runner, '_run_group', None)
    progress_state = {'done': 0, 'total': max(1, len(summary_plan['groups']))}
    if callable(original_run_group):
        def run_group_with_status(request):
            group = request.get('group', {}) if isinstance(request, dict) else {}
            group_info = dict(
                group_id=group.get('group_id'), wave=group.get('wave'),
                loader=group.get('loader'), keys=len(group.get('keys', [])),
                stages=list(group.get('stages', [])))
            if effective_cancel():
                return dict(
                    schema_version=1, group_id=group.get('group_id'), ok=False,
                    complete=False, status='stopped', failure=None,
                    stop_reason='cancelled', diagnosis='Cancelled by caller',
                    actions=[], counters={}, geometry_attempts={})
            emit(dict(stage='group_start', group=group_info,
                      progress=dict(progress_state)))
            result = original_run_group(request)
            if isinstance(result, dict):
                result = dict(result)
            else:
                result = {'complete': False, 'detail': str(result)}
            progress_state['done'] += 1
            progress_state['total'] = max(progress_state['total'], progress_state['done'])
            emit(dict(
                stage='group_end', group=group_info,
                complete=bool(result.get('complete')),
                failure=result.get('failure'), stop_reason=result.get('stop_reason'),
                diagnosis=result.get('diagnosis'), pid=result.get('pid'),
                root_pid=result.get('root_pid'),
                monitor=result.get('monitor') if isinstance(result.get('monitor'), dict) else None,
                counters=dict(result.get('counters', {}) or {}),
                progress=dict(progress_state)))
            if progress is not None:
                progress(progress_state['done'], progress_state['total'])
            return result
        runner._run_group = run_group_with_status

    try:
        series = runner.run(frames, mode=settings['mode'], refresh=settings['refresh'],
                            assemble=True)
    except StagedFolderError:
        raise
    except Exception as exc:
        if type(exc).__name__ == 'InterruptProcessingException':
            raise
        summary = _summary({}, plan, settings, events, 'failed')
        summary['diagnosis'] = f'{type(exc).__name__}: {exc}'
        if report is not None:
            report.append(summary)
        raise StagedFolderError(f'staged_cpu failed: {summary["diagnosis"]}',
                                report=summary) from exc
    series = dict(series or {})
    if effective_cancel() or (not series.get('complete') and any(
            (issue.get('reason') == 'cancelled') for issue in series.get('issues', []) or [])):
        summary = _summary(series, plan, settings, events, 'cancelled')
        if summary.get('diagnosis') is None:
            summary['diagnosis'] = 'cancelled'
        if report is not None:
            report.append(summary)
        _raise_cancelled('staged_cpu Tag Folder cancelled; completed artifacts are kept '
                         'for continuation', summary)
    if not series.get('complete'):
        summary = _summary(series, plan, settings, events, 'incomplete')
        if summary.get('diagnosis') is None:
            planned = summary.get('plan', {})
            if settings.get('mode') == 'reuse_only':
                summary['diagnosis'] = (
                    'reuse_only cache has no reusable artifacts for the selected frames '
                    f"(missing={planned.get('missing', 0)}, "
                    f"deferred={planned.get('deferred', 0)}); run with cache_mode=reuse first")
            else:
                summary['diagnosis'] = (
                    'staged_cpu did not complete: '
                    f"missing={planned.get('missing', 0)}, "
                    f"deferred={planned.get('deferred', 0)}")
        if report is not None:
            report.append(summary)
        raise StagedFolderError(
            'staged_cpu Tag Folder incomplete: '
            + (summary.get('diagnosis') or json.dumps(summary.get('issues', []), ensure_ascii=False))
            + f'. Completed artifacts remain in {store.root}', report=summary)

    summary = _summary(series, plan, settings, events, 'complete')
    if report is not None:
        report.append(summary)

    from .comfy_evidence import apply_filters, filter_tag_sets, merge_tag_sets, outputs
    from .Scripts.persistent_evidence import load_evidence
    from .comfy_processing import json_result
    from .Scripts import result_files

    batch_size = options.get('image_batch_size', 4)
    from .comfy_ensemble import Ensemble
    if isinstance(runtime, Ensemble):
        batch_size = runtime.schedule['work_batch']
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('image_batch_size must be positive')

    evidence_refs = series.get('evidence', {}) or {}
    tags, details = [], []
    try:
        for start in range(0, len(paths), batch_size):
            if effective_cancel():
                summary['status'] = 'cancelled'
                _raise_cancelled('staged_cpu Tag Folder cancelled before export', summary)
            if progress is not None:
                progress(start, len(paths))
            chunk = paths[start:start + batch_size]
            chunk_frames = frames[start:start + batch_size]
            frames_data, model_identity_value = [], None
            for offset, (path, frame_ref) in enumerate(zip(chunk, chunk_frames)):
                ref = (evidence_refs.get(frame_ref['id']) or {}).get('default')
                if not ref:
                    raise StagedFolderError(
                        f'staged_cpu missing evidence for {frame_ref["relative_path"]}',
                        report=summary)
                evidence = load_evidence(store, ref)
                data = evidence.data()
                if model_identity_value is None:
                    model_identity_value = data['model']
                elif data['model'] != model_identity_value:
                    raise StagedFolderError('staged_cpu cannot mix different evidence models',
                                            report=summary)
                frame_data = data['frames'][0]
                frame_data['image_index'] = start + offset
                frame_data['image_path'] = str(path)
                frame_data['relative_path'] = frame_ref['relative_path']
                frames_data.append(frame_data)
            raw = Bundle.pack('evidence', dict(model=model_identity_value,
                                               frames=frames_data))
            results = (merge_tag_sets(apply_chain(filter_tag_sets(raw, options), chain))
                       if chain else apply_filters(raw, options))
            texts, encoded = outputs(results)
            records = [json.loads(row) for row in encoded]
            package = None
            if package_images is not None or file_settings['save_package']:
                from .Scripts.result_package import ResultPackage
                data = results.data()
                for path, frame in zip(chunk, data['frames'], strict=True):
                    frame['dataset_relative_path'] = path.relative_to(root).as_posix()
                package = ResultPackage.from_results(data)
                if package_images is not None:
                    package_images.extend(package.data()['images'])
            for offset, (path, text, record) in enumerate(zip(chunk, texts, records)):
                record['image_index'] = start + offset
                encoded_row = json_result(record)
                result_files.write_files(
                    destinations.get(path, {}), text, encoded_row, report,
                    package=package, index=offset, settings=file_settings)
                tags.append(text)
                details.append(encoded_row)
    except StagedFolderError as exc:
        if summary.get('status') == 'complete':
            summary['status'] = 'failed'
            summary['diagnosis'] = str(exc)
        raise
    except Exception as exc:
        if type(exc).__name__ == 'InterruptProcessingException':
            raise
        summary['status'] = 'failed'
        summary['diagnosis'] = f'{type(exc).__name__}: {exc}'
        raise StagedFolderError(f'staged_cpu export failed: {summary["diagnosis"]}',
                                report=summary) from exc
    if progress is not None:
        progress(len(paths), len(paths))
    return tags, details
