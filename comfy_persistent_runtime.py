"""Lazy persistent WD/YOLO/SAM stages; shared by UI and the standalone API."""
import base64
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from io import BytesIO
import os
from pathlib import Path
from uuid import uuid4

from .Scripts.artifact_store import ArtifactStore, StoreError, sha256
from .Scripts.inference_plan import (Stage, execute, model_identity, pixel_identity, plan,
                                     plan_groups, stage_loader, LeaseHeartbeat)


def normalize_inference(config):
    if not isinstance(config,dict) or config.get('schema_version',1) != 1:
        raise StoreError('Unsupported inference config')
    data = deepcopy(config)
    if not data.get('wd'):
        raise StoreError('Inference Settings requires a WD model specification')
    sources = data.setdefault('sources', [])
    names = [s['name'] for s in sources]
    if len(set(names)) != len(names) or 'full' in names:
        raise StoreError('Source names must be unique and not full')
    for source in sources:
        if source.get('kind') not in ('yolo','sam') or not source.get('model'):
            raise StoreError('Each source needs kind yolo/sam and a lazy model specification')
        from .Scripts.sam_config import finite_number,RegionViewConfig
        if 'wd_view' in source.get('rules', {}):
            from .Scripts.sam_config import wd_config
            wd_config(source['rules']['wd_view'])
        finite_number(source.setdefault('confidence',.25 if source['kind']=='yolo' else .5),'confidence',maximum=1)
        RegionViewConfig(mode=source.setdefault('view_mode','bbox'),padding_value=source.setdefault('padding_px',0),
                         padding_unit=source.get('padding_unit','px'),background_rgb=tuple(source.get('background_rgb',[255,255,255])))
        if source['kind']=='sam':
            source.setdefault('mask_threshold',.5);source.setdefault('min_mask_area_px',1);source.setdefault('max_regions',64)
            source.setdefault('rules',{})
            from .comfy_config import validate_config
            # The persistent view accepts fractional padding. The legacy SAM
            # preset validates pixel-only integers; segmentation ignores the view.
            validate_config(dict(schema_version=1,sam_sources=[dict(source,padding_px=0)]))
        else:
            source.setdefault('classes',[0])
            if source['classes'] is not None and (not isinstance(source['classes'],list) or any(type(c) is not int or c<0 for c in source['classes'])):
                raise StoreError('YOLO classes must be nonnegative integer IDs or null')
    for spec in [data['wd']]+[s['model'] for s in sources]:
        spec.pop('_resolved_identity',None)
    return data


def geometry_inputs(source):
    excluded = {'name','model','rules','view_mode','padding_px','padding_unit','background_rgb'}
    return {k:v for k,v in source.items() if k not in excluded}


def _png(image):
    buffer = BytesIO(); image.save(buffer,format='PNG'); return buffer.getvalue()


class _SamGroupSession:
    """One SAM worker/model instance shared by all actions of a single group."""

    def __init__(self, emit=None):
        self.emit = emit
        self.worker = None
        self.identity = None

    @staticmethod
    def _identity(config):
        return (config.checkpoint, config.device, config.allow_download,
                config.backend, config.model_id, config.revision)

    def factory(self, python, config, **kwargs):
        key = self._identity(config)
        if self.worker is None:
            if self.emit is not None:
                self.emit('load', 'sam')
            from .Scripts.sam3_adapter import SamWorker
            self.worker = SamWorker(python, config, **kwargs)
            self.identity = key
        elif self.identity != key:
            raise StoreError('SAM group mixed incompatible worker settings')
        # The model stays loaded; only source validation config changes per action.
        self.worker.config = config
        return nullcontext(self.worker)

    def close(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            close = getattr(worker, 'close', None)
            if callable(close):
                close()
            else:
                worker.__exit__(None, None, None)


def _identity_change_detail(kind, spec, expected, current):
    """Explicit expected/current diagnostics for a mid-series file change."""
    expected_files = (expected or {}).get('files') or {}
    current_files = (current or {}).get('files') or {}
    changed = [name for name in sorted(set(expected_files) | set(current_files))
               if expected_files.get(name) != current_files.get(name)]
    parts = [f"{kind} files no longer match the identity verified for this series call"]
    if expected_files.get('weights') is not None:
        parts.append(f"expected weights_sha256 {expected_files['weights']}, "
                     f"current {current_files.get('weights')}")
    elif expected is None:
        parts.append("expected no local files, current identity present")
    elif current is None:
        parts.append("expected identity present, current no local files")
    if changed:
        parts.append("changed files: " + ", ".join(changed))
    model_id = spec.get('model_id') or spec.get('local_path') or ''
    return f"{parts[0]} ({model_id}): " + "; ".join(parts[1:])


def identity_anchor(inference, digest_cache=None):
    """Verified file identity snapshot for one variant, taken once per series call."""
    calculator = PersistentCalculator(None, inference, digest_cache=digest_cache)
    try:
        return dict(wd=calculator.inference['wd'].get('identity'),
                    sources=[s['model'].get('identity') for s in calculator.inference['sources']])
    finally:
        calculator.close()


class PersistentCalculator:
    def __init__(self, store, inference, *, options=None, hooks=None, digest_cache=None,
                 identity_anchor=None):
        self.store, self.inference = store, normalize_inference(inference)
        # Hash local resources once per request, retaining no model object during planning.
        for spec in [self.inference['wd']]+[s['model'] for s in self.inference['sources']]:
            identity=model_identity(spec, digest_cache=digest_cache)
            if identity is not None:
                spec['identity']=identity
                spec['_resolved_identity']=True
        self.digest_cache = digest_cache
        self.identity_anchor = identity_anchor
        if identity_anchor is not None:
            self.verify_identity()
        self.options, self.hooks = options or {}, hooks or {}
        self.wd = None
        self.models = {}
        self.images = {}
        self.crops = {}
        self._phase_loaded = set()
        self.counters = dict(wd_load=0, wd_inference=0, yolo_load=0, yolo_inference=0, sam_inference=0)

    def verify_identity(self):
        """Re-derive file identities bypassing the pin; compare to the series anchor.

        Unchanged files are only stat-validated through the digest cache; a
        content change raises an explicit controlled failure instead of
        silently reusing the cached plan or accepting different weights.
        """
        if self.identity_anchor is None:
            return
        anchor = self.identity_anchor
        expected, current = anchor.get('wd'), model_identity(
            self.inference['wd'], digest_cache=self.digest_cache, respect_pin=False)
        if (current is None) != (expected is None) or (
                current is not None and current != expected):
            raise StoreError(_identity_change_detail(
                'WD', self.inference['wd'], expected, current))
        anchor_sources = anchor.get('sources') or []
        for source, expected_identity in zip(self.inference['sources'], anchor_sources):
            current_identity = model_identity(
                source['model'], digest_cache=self.digest_cache, respect_pin=False)
            if (current_identity is None) != (expected_identity is None) or (
                    current_identity is not None and current_identity != expected_identity):
                raise StoreError(_identity_change_detail(
                    f"Source {source['name']}", source['model'], expected_identity, current_identity))

    def _emit_phase(self, phase, model=None):
        callback = self.hooks.get('phase')
        if callable(callback):
            callback(phase, model)

    def _emit_load_once(self, kind):
        if kind not in self._phase_loaded:
            self._phase_loaded.add(kind)
            self._emit_phase('load', kind)

    def _interrupt(self):
        callback = self.hooks.get('interrupt')
        if callable(callback):
            callback()
            return
        from .comfy_evidence import interrupt
        interrupt()

    def _wd_scores(self, images):
        self._interrupt()
        if 'wd' in self.hooks:
            self._emit_load_once('wd')
            self._emit_phase('inference', 'wd')
            self.counters['wd_inference'] += len(images)
            return self.hooks['wd'](images)
        from .Scripts.tagger_resources import load_tagger, load_tagger_low_ram
        from .Scripts.region_tagging import RegionTagger
        import torch
        if self.wd is None:
            self._emit_phase('load', 'wd')
            spec = self.inference['wd']
            path = spec.get('local_path')
            if not path:
                weight = next((v for k,v in spec.get('files', {}).items() if 'weight' in k), None)
                path = str(Path(weight).parent) if weight else None
            loader = load_tagger_low_ram if self.options.get('schedule') == 'staged_cpu' else load_tagger
            model, labels, transform, _ = loader(spec.get('model_id','vit'), Path(path).parent if path else Path('models/taggers'),
                                                 allow_download=False, local_path=Path(path) if path else None)
            device = spec.get('compute', {}).get('device', 'cpu')
            self.wd = RegionTagger(model.eval(), transform, labels, torch.device(device))
            self.counters['wd_load'] += 1
            self._phase_loaded.add('wd')
        self._emit_phase('inference', 'wd')
        self.wd.model.to(self.wd.device)
        try:
            self.counters['wd_inference'] += len(images)
            results = self.wd.score_batch(images)
            self._interrupt()
            for row in results:
                row.pop('caption',None); row.pop('taglist',None)
                for category in ('general','character','ratings'):
                    row[category]={tag:float(score) for tag,score in row[category].items()}
            return results
        finally:
            self.wd.model.to('cpu')

    def _geometry(self, action, deps):
        source = next(s for s in self.inference['sources'] if s['name'] == action['source'])
        image = self.images[action['image_id']]
        return self._geometry_with_source(action, source, image)

    def _geometry_with_source(self, action, source, image):
        self._interrupt()
        if source['kind']=='sam' and self.options.get('low_memory_mode',True):
            if self.wd is not None:
                self.wd=None
                import gc
                gc.collect()
            if 'before_sam' in self.hooks:
                self.hooks['before_sam']()
        if source['kind'] in self.hooks:
            kind = source['kind']
            self._emit_load_once(kind)
            self._emit_phase('inference', kind)
            self.counters[kind + '_inference'] += 1
            return self.hooks[kind](image, source)
        if source['kind'] == 'sam':
            from .comfy_processing import segment_frames
            import numpy as np
            from PIL import Image
            model = source['model']
            settings = model['settings']
            sam_source = {k:v for k,v in source.items() if k not in ('kind','model')}
            sam_source.setdefault('rules', {})
            sam_source['padding_px'] = 0  # applied later by prepare_region_view
            self._emit_phase('inference', 'sam')
            factory = self.hooks.get('sam_worker_factory')
            if factory is not None:
                record = segment_frames([image],settings,[sam_source],1,
                                        worker_factory=factory)[0]
            else:
                record = segment_frames([image],settings,[sam_source],1)[0]
            rows, blobs = [], {}
            for i, row in enumerate(record['regions'][source['name']]):
                row = {k:v for k,v in row.items() if k != 'mask'}
                with Image.fromarray(np.asarray(record['regions'][source['name']][i]['mask'],dtype=np.uint8)*255) as mask:
                    name = f'mask-{i}'
                    blobs[name] = _png(mask)
                rows.append(dict(row, mask_blob=self.store.put_blob(blobs[name])))
            self.counters['sam_inference'] += 1
            return dict(payload={'regions':rows}, blobs=blobs)
        from .Scripts.model import load_yolo_model
        from .Scripts.regions import rectangle_geometry
        spec = source['model']
        path = spec.get('local_path') or next(v for k,v in spec['files'].items() if 'weight' in k)
        if path not in self.models:
            self._emit_phase('load', 'yolo')
            self.models[path] = load_yolo_model(path,Path(path).parent,allow_download=False)
            self.counters['yolo_load'] += 1
        self._emit_phase('inference', 'yolo')
        model = self.models[path]
        device = spec.get('compute',{}).get('device','cpu')
        if device == 'auto' and self.options.get('schedule') == 'staged_cpu':
            device = 'cpu'
        try:
            results = model(image,conf=source.get('confidence',.25),classes=source.get('classes'),
                            device=device,verbose=False)
            rows = []
            for result in results:
                if getattr(result,'boxes',None) is None:
                    continue
                for box in result.boxes:
                    geometry = rectangle_geometry(action['image_id'],source['name'],len(rows),image.size,box.xyxy[0].tolist())
                    rows.append(dict(region_id=len(rows),bbox=geometry['bbox'],
                                     class_id=int(box.cls[0]),confidence=float(box.conf[0])))
            self.counters['yolo_inference'] += 1
            return {'regions':rows}
        finally:
            model.to('cpu')

    def _score(self, action, deps):
        image = self.images[action['image_id']] if action['stage'] == 'wd_full' else self.crops[action['computation_key']]
        return self._wd_scores([image])[0]

    def _execute_crops(self,calculation_plan,run_id):
        report=dict(schema_version=1,run_id=run_id,actions=[])
        pending=[]
        batch_size=self.options.get('region_batch_size',8)
        if type(batch_size) is not int or batch_size<1:
            raise StoreError('region_batch_size must be a positive integer')
        def flush():
            if not pending:return
            try:
                with ExitStack() as stack:
                    leases=[stack.enter_context(LeaseHeartbeat(self.store,claim)) for _,claim in pending]
                    rows=self._wd_scores([self.crops[action['computation_key']] for action,_ in pending])
                    if len(rows)!=len(pending):raise StoreError('WD returned wrong batch length')
                    for (action,claim),raw,lease in zip(pending,rows,leases):
                        if lease.error:raise lease.error
                        ref=self.store.publish(claim,'wd_crop',raw,run_id=run_id)
                        report['actions'].append(dict(action,status='computed',reason='cache_miss',artifact_id=ref,parent_refs=[]))
            except Exception as exc:
                completed={a['computation_key'] for a in report['actions'] if a.get('artifact_id')}
                for action,claim in pending:
                    if action['computation_key'] in completed:continue
                    try:self.store.release(claim)
                    except StoreError:pass
                    report['actions'].append(dict(action,status='failed',reason=type(exc).__name__,detail=str(exc)))
            finally:pending.clear()
        for action in calculation_plan['actions']:
            key=action['computation_key']
            force=action['reason'] in ('refresh_selected','dependency_refreshed')
            hit=self.store.lookup(key)
            if not force and hit['status']=='reused':
                report['actions'].append(dict(action,**{k:v for k,v in hit.items() if k!='computation_key'}))
            elif calculation_plan['mode']=='reuse_only' or action['reason']=='unresolved_identity':
                report['actions'].append(dict(action,status=hit['status'],reason=action['reason']))
            else:
                claim=self.store.claim(key,refresh=force)
                if claim['status']=='claimed':
                    pending.append((action,claim))
                    if len(pending)>=batch_size:flush()
                else:
                    report['actions'].append(dict(action,**{k:v for k,v in claim.items() if k!='computation_key'}))
        flush()
        report['complete']=all(a['status'] in ('computed','reused') for a in report['actions'])
        return report

    def _stages(self, image):
        identity = pixel_identity(image)
        self.images[identity] = image
        stages = [Stage('wd_full',dict(pixels=identity),image_id=identity,model=self.inference['wd'])]
        metadata = {}
        pending = []
        from PIL import Image
        from .Scripts.regions import prepare_region_view
        from .Scripts.sam_config import RegionViewConfig
        for source in self.inference['sources']:
            stage = Stage(source['kind']+'_geometry',dict(pixels=identity,geometry=geometry_inputs(source)),
                          image_id=identity,source=source['name'],model=source['model'])
            stages.append(stage)
            hit = self.store.lookup(stage.key)
            if hit['status'] != 'reused':
                pending.append(dict(stage='wd_regions',source=source['name'],status='missing',reason='geometry_not_available',image_id=identity))
                continue
            record = self.store.load(hit['artifact_id'])
            local = []
            for index, row in enumerate(record['payload']['regions']):
                mask = None
                if row.get('mask_blob'):
                    import numpy as np
                    with Image.open(BytesIO(self.store.get_blob(row['mask_blob']))) as asset:
                        mask = np.array(asset) != 0
                view = RegionViewConfig(mode=source.get('view_mode','bbox'),padding_value=source.get('padding_px',0),
                                        padding_unit=source.get('padding_unit','px'),background_rgb=tuple(source.get('background_rgb',[255,255,255])))
                box = row['bbox']
                if source.get('rules', {}).get('wd_view'):
                    from .Scripts.sam_config import wd_config
                    from .Scripts.regions import pixel_box
                    view = wd_config(source['rules']['wd_view'], source['view_mode'])
                    box = pixel_box(box)
                crop, crop_meta = prepare_region_view(image,dict(image_size=list(image.size),bbox=box),view,mask)
                policy = crop_meta['fingerprint'] if view.edge_policy == 'redistribute' else 1
                crop_stage = Stage('wd_crop',dict(pixels=pixel_identity(crop),crop_policy=policy), image_id=identity,
                                   model=self.inference['wd'])
                previous = self.crops.pop(crop_stage.key,None)
                if previous is not None:
                    previous.close()
                self.crops[crop_stage.key] = crop
                stages.append(crop_stage)
                local.append((index,row,crop_meta,crop_stage.key))
            metadata[source['name']] = (stage.key,local)
        return stages, metadata, pending

    def plan_image(self, image, *, mode='reuse', refresh=()):
        stages, _, pending = self._stages(image)
        result = plan(self.store,stages,mode=mode,refresh=refresh)
        result['pending_regions'] = pending
        result['ready'] = result['ready'] and not pending
        return result

    def compute_image(self, image, *, mode='reuse', refresh=(), relative_path=None, run_id=None):
        from .comfy_evidence import digest, geometry_config
        from .Scripts.configs import DetectorConfig
        executors = {'wd_full':self._score,'wd_crop':self._score,
                     'yolo_geometry':self._geometry,'sam_geometry':self._geometry}
        stages, _, _ = self._stages(image)
        # Publish geometry independently first; discover exact crop pixels without another model call.
        first_stages=[s for s in stages if s.stage != 'wd_crop']
        # Geometry has no WD dependency. Finish SAM (and release its process)
        # before allocating WD weights, including on later dataset images.
        first_stages.sort(key=lambda stage: stage.stage=='wd_full')
        first = execute(self.store,plan(self.store,first_stages,mode=mode,refresh=refresh),executors,run_id=run_id)
        if not first['complete']:
            return None, first
        stages, metadata, pending = self._stages(image)
        crop_refresh = []
        if mode=='refresh':
            if 'wd_crop' in refresh or 'wd_full' in refresh or not refresh:
                crop_refresh=[s.key for s in stages if s.stage=='wd_crop']
            else:
                crop_refresh=[key for source,(_,rows) in metadata.items() if source in refresh
                              for _,_,_,key in rows]
        second = self._execute_crops(plan(self.store,[s for s in stages if s.stage=='wd_crop'],
                         mode='refresh' if crop_refresh else ('reuse_only' if mode=='reuse_only' else 'reuse'),refresh=crop_refresh),run_id=first['run_id'])
        report = dict(first,actions=first['actions']+second['actions'],complete=second['complete'])
        if pending or not second['complete']:
            return None, report
        identity = pixel_identity(image)
        full_ref = self.store.lookup(stages[0].key)['artifact_id']
        full = self.store.load(full_ref)['payload']
        settings, detectors, sam_geometry, yolo_geometry = [], {}, [], []
        for source in self.inference['sources']:
            config = DetectorConfig(source['name'],'sam3' if source['kind']=='sam' else source['model'].get('local_path','persistent-yolo'),
                                    **source.get('rules',{}))
            if source['kind']=='yolo':
                config.confidence=source.get('confidence',.25); config.classes=source.get('classes',[0])
                yolo_geometry.append(dict(geometry_config(config),model_identity=model_identity(source['model'])))
            else:
                sam_geometry.append(dict({k:v for k,v in source.items() if k not in ('rules','model','kind')},
                                         model_identity=model_identity(source['model'])))
            settings.append(config.to_dict())
            rows=[]
            for i,row,view,key in metadata[source['name']][1]:
                scores = self.store.load(self.store.lookup(key)['artifact_id'])['payload']
                out = dict(row,region_id=i,view=view,**scores)
                if row.get('mask_blob'):
                    out['mask_png']=base64.b64encode(self.store.get_blob(row['mask_blob'])).decode()
                rows.append(out)
            detectors[source['name']]=rows
        categories={c:sorted(full[c]) for c in ('general','character','ratings')}
        model=dict(model_id=self.inference['wd'].get('model_id','custom-wd'),identity=model_identity(self.inference['wd']),
                   categories=categories,labels_count=sum(map(len,categories.values())),labels_sha256=digest(categories))
        frame=dict(image_id=digest([__import__('hashlib').sha256(image.tobytes()).hexdigest(),list(image.size)]),
                   pixel_identity=identity,image_size=list(image.size),image_png=base64.b64encode(_png(image)).decode(),
                   full_image=full,detectors=detectors,source_settings=settings,
                   geometry=dict(yolo=yolo_geometry,sam=sam_geometry,
                                 sam_model={s['name']:dict(identity=model_identity(s['model']),settings=s['model'].get('settings'))
                                            for s in self.inference['sources'] if s['kind']=='sam'} or None),image_index=0)
        if relative_path:
            frame.update(relative_path=relative_path,image_path=str(self.store.resolve_dataset_path(relative_path)))
        from .Scripts.evidence import Bundle
        from .Scripts.persistent_evidence import save_evidence
        evidence=Bundle.pack('evidence',dict(model=model,frames=[frame]))
        dependencies=list(dict.fromkeys(a['artifact_id'] for a in report['actions'] if a.get('artifact_id')))
        ref=save_evidence(self.store,evidence,run_id=first['run_id'],dependencies=dependencies)
        report['evidence_ref']=ref
        report['counters']=deepcopy(self.counters)
        return evidence,report

    def close(self):
        for crop in self.crops.values():
            crop.close()
        self.crops.clear()
        if self.wd:
            self.wd.model.to('cpu')
        for model in self.models.values():
            model.to('cpu')


_ZERO_COUNTERS = dict(wd_load=0, wd_inference=0, yolo_load=0, yolo_inference=0, sam_inference=0)


@contextmanager
def open_selected_frame(store, frame):
    """Verify exact dataset path and file hash before decoding one frame."""
    relative = frame.get('relative_path') or frame.get('id')
    checksum = frame.get('image_sha256')
    if (not isinstance(relative, str) or not isinstance(checksum, str)
            or len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum)):
        raise StoreError('Invalid selected frame reference')
    path = store.resolve_dataset_path(relative)
    if (path.relative_to(store.dataset_root).as_posix() != relative
            or path.is_relative_to(store.root)):
        raise StoreError('Selected frame must be an exact dataset path outside the artifact store')
    content = path.read_bytes()
    if sha256(content) != checksum:
        raise StoreError('Selected frame no longer matches the snapshot')
    from .Scripts.workflow_api import normalized_image
    with normalized_image(BytesIO(content)) as image:
        yield image


def normalize_series_variants(variants):
    """Return ordered (name, normalized inference, options) triples."""
    if isinstance(variants, dict):
        rows = list(variants.items())
    elif isinstance(variants, (list, tuple)):
        rows = []
        for item in variants:
            if not isinstance(item, dict) or not isinstance(item.get('name'), str):
                raise StoreError('Each series variant needs a name')
            rows.append((item['name'], item))
    else:
        raise StoreError('Series variants must be a mapping or list')
    result, names = [], set()
    for name, value in rows:
        if not isinstance(name, str) or not name or name in names:
            raise StoreError('Variant names must be unique nonempty text')
        names.add(name)
        if not isinstance(value, dict):
            raise StoreError('Invalid variant specification')
        if 'inference' in value:
            inference, options = value['inference'], value.get('options') or {}
        else:
            inference, options = value, {}
        result.append((name, normalize_inference(inference), deepcopy(options)))
    if not result:
        raise StoreError('At least one variant is required')
    return result


def _frame_reference(frame):
    if not isinstance(frame, dict):
        raise StoreError('Invalid frame reference')
    relative = frame.get('relative_path') or frame.get('id')
    checksum = frame.get('image_sha256')
    frame_id = frame.get('id', relative)
    if (not isinstance(frame_id, str) or not frame_id or not isinstance(relative, str)
            or not isinstance(checksum, str)):
        raise StoreError('Frame needs id, relative_path/id and image_sha256')
    return dict(id=frame_id, relative_path=relative, image_sha256=checksum)


def _stage_descriptor(store, stage, frame_id, calculator, crop_info):
    if stage.stage == 'wd_full':
        return dict(kind='wd_full', frame_id=frame_id)
    if stage.stage in ('yolo_geometry', 'sam_geometry'):
        source = next((s for s in calculator.inference['sources']
                       if s['name'] == stage.source), None)
        if source is None:
            raise StoreError('Geometry stage has unknown source: ' + str(stage.source))
        return dict(kind='geometry', frame_id=frame_id, source_spec=deepcopy(source))
    if stage.stage == 'wd_crop':
        source_name, geometry_key, region_index, source_spec = crop_info[stage.key]
        hit = store.lookup(geometry_key)
        if hit['status'] != 'reused':
            raise StoreError('Crop descriptor needs reusable geometry')
        return dict(kind='crop', frame_id=frame_id, source=source_name,
                    geometry_key=geometry_key, geometry_ref=hit['artifact_id'],
                    region_index=region_index, source_spec=deepcopy(source_spec))
    raise StoreError('Unknown series stage: ' + str(stage.stage))


def _scan_series(store, frames, variants, *, open_frame, mode, refresh, carry,
                 digest_cache=None, identity_anchors=None):
    refs = [_frame_reference(frame) for frame in frames]
    if not refs:
        raise StoreError('At least one frame is required')
    if len({frame['id'] for frame in refs}) != len(refs):
        raise StoreError('Frame ids must be unique')
    if isinstance(refresh, str) or isinstance(carry, str):
        raise StoreError('refresh/carry must be sequences')
    order, stages_by_key, uses, descriptors = [], {}, {}, {}
    deferred_map = {}
    anchors = dict(identity_anchors or {})
    calculators = {name: PersistentCalculator(store, inference, options=options,
                                              digest_cache=digest_cache,
                                              identity_anchor=anchors.get(name))
                   for name, inference, options in variants}
    try:
        for frame in refs:
            frame_id = frame['id']
            with open_frame(frame) as image:
                identity = pixel_identity(image)
                for variant_name, inference, options in variants:
                    calculator = calculators[variant_name]
                    calculator.verify_identity()
                    stages, metadata, pending = calculator._stages(image)
                    crop_info = {}
                    for source_name, (geometry_key, local) in metadata.items():
                        source = next(s for s in calculator.inference['sources']
                                      if s['name'] == source_name)
                        for index, row, crop_meta, crop_key in local:
                            crop_info[crop_key] = (source_name, geometry_key, index,
                                                   deepcopy(source))
                    for stage in stages:
                        key = stage.key
                        if key not in stages_by_key:
                            stages_by_key[key] = stage
                            order.append(key)
                            uses[key] = []
                            descriptors[key] = _stage_descriptor(
                                store, stage, frame_id, calculator, crop_info)
                        consumer = {'frame': frame_id, 'variant': variant_name}
                        if consumer not in uses[key]:
                            uses[key].append(consumer)
                    for row in pending:
                        source_name = row['source']
                        geometry_stage = next(
                            (s for s in stages if s.source == source_name
                             and s.stage in ('yolo_geometry', 'sam_geometry')), None)
                        geometry_key = geometry_stage.key if geometry_stage else None
                        deferred_key = (frame_id, source_name, geometry_key)
                        entry = deferred_map.get(deferred_key)
                        if entry is None:
                            entry = deferred_map[deferred_key] = dict(
                                stage='wd_crop', source=source_name, image_id=identity,
                                frame_id=frame_id, geometry_key=geometry_key,
                                reason='geometry_not_available', variants=[])
                        if variant_name not in entry['variants']:
                            entry['variants'].append(variant_name)
                    for crop in calculator.crops.values():
                        crop.close()
                    calculator.crops.clear()
                    calculator.images.clear()
    finally:
        for calculator in calculators.values():
            calculator.close()
    ordered = [stages_by_key[key] for key in order]
    result = plan_groups(store, ordered, mode=mode, refresh=refresh, carry=carry,
                         deferred=list(deferred_map.values()), uses=uses)
    for action in result['actions']:
        key = action['computation_key']
        descriptor = descriptors.get(key)
        if descriptor is not None:
            action['frame_id'] = descriptor['frame_id']
            action['dispatch'] = descriptor
    result['frames'] = refs
    result['variants'] = [name for name, _, _ in variants]
    result['uses'] = uses
    return result


def build_group_request(store, plan_document, group, *, frames=None, options=None):
    """Build a JSON-safe request for one model group, carrying only refs/specs."""
    if isinstance(group, str):
        group = next((row for row in plan_document.get('groups', [])
                      if row.get('group_id') == group), None)
        if group is None:
            raise StoreError('Unknown group id')
    if not isinstance(group, dict) or not isinstance(group.get('keys'), list):
        raise StoreError('Invalid group')
    actions_by_key = {action['computation_key']: action
                      for action in plan_document.get('actions', [])}
    actions = []
    for key in group['keys']:
        if key not in actions_by_key:
            raise StoreError('Group references an action missing from the plan')
        action = deepcopy(actions_by_key[key])
        action['force'] = action.get('status') == 'invalidated'
        actions.append(action)
    frame_rows = frames if frames is not None else plan_document.get('frames', [])
    if isinstance(frame_rows, dict):
        frame_map = {frame_id: _frame_reference(dict(ref, id=ref.get('id', frame_id)))
                     for frame_id, ref in frame_rows.items()}
    else:
        frame_map = {frame['id']: _frame_reference(frame) for frame in frame_rows}
    needed = {action.get('frame_id') for action in actions}
    missing = sorted(frame for frame in needed if frame not in frame_map)
    if missing:
        raise StoreError('Group action references missing frames: ' + ', '.join(missing))
    return dict(schema_version=1, dataset_root=str(store.dataset_root),
                store_path=str(store.root), group=deepcopy(group), frames=frame_map,
                actions=actions, options=deepcopy(options or {}))


def _verify_stage_action(action):
    if action.get('stage') not in ('wd_full', 'yolo_geometry', 'sam_geometry'):
        raise StoreError('Unsupported group action stage')
    model = action.get('model')
    if not isinstance(model, dict):
        raise StoreError('Group action requires a model specification')
    stage = Stage(action['stage'], action.get('inputs') or {},
                  dependencies=tuple(action.get('dependencies') or ()),
                  source=action.get('source'), image_id=action.get('image_id'),
                  model=model, version=action.get('version', 1))
    if stage.key != action.get('computation_key'):
        raise StoreError('Action key does not match inputs/model')


def _dependency_refs(store, action):
    refs = []
    for dependency in action.get('dependencies') or ():
        hit = store.lookup(dependency)
        if hit['status'] != 'reused':
            raise StoreError('Dependency is not available: ' + dependency)
        refs.append(hit['artifact_id'])
    return refs


def _prepare_crop(store, image, action):
    descriptor = action.get('dispatch') or {}
    if descriptor.get('kind') != 'crop':
        raise StoreError('Crop action needs a crop descriptor')
    hit = store.lookup(descriptor.get('geometry_key'))
    if hit['status'] != 'reused':
        raise StoreError('Crop geometry is not available')
    if descriptor.get('geometry_ref') and descriptor['geometry_ref'] != hit['artifact_id']:
        raise StoreError('Crop geometry reference changed')
    rows = store.load(hit['artifact_id'])['payload'].get('regions')
    index = descriptor.get('region_index')
    if not isinstance(rows, list) or type(index) is not int or not (0 <= index < len(rows)):
        raise StoreError('Crop region index is unavailable')
    source = descriptor.get('source_spec')
    if not isinstance(source, dict):
        raise StoreError('Crop action needs a source specification')
    import numpy as np
    from PIL import Image
    from .Scripts.regions import prepare_region_view, pixel_box
    from .Scripts.sam_config import RegionViewConfig, wd_config
    row = rows[index]
    view = RegionViewConfig(mode=source.get('view_mode', 'bbox'),
                            padding_value=source.get('padding_px', 0),
                            padding_unit=source.get('padding_unit', 'px'),
                            background_rgb=tuple(source.get('background_rgb', [255, 255, 255])))
    box = row.get('bbox')
    mask = None
    if row.get('mask_blob'):
        with Image.open(BytesIO(store.get_blob(row['mask_blob']))) as asset:
            mask = np.array(asset) != 0
    if source.get('rules', {}).get('wd_view'):
        view = wd_config(source['rules']['wd_view'], source.get('view_mode', 'bbox'))
        box = pixel_box(box)
    crop, metadata = prepare_region_view(
        image, dict(image_size=list(image.size), bbox=box), view, mask)
    policy = metadata['fingerprint'] if view.edge_policy == 'redistribute' else 1
    stage = Stage('wd_crop', dict(pixels=pixel_identity(crop), crop_policy=policy),
                  image_id=action.get('image_id'), model=action['model'])
    return crop, stage.key


def _is_disk_full(exc):
    seen, current = set(), exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError):
            if getattr(current, 'errno', None) in (28, 122) or getattr(current, 'winerror', None) == 112:
                return True
            text = str(current).lower()
            if any(marker in text for marker in (
                    'no space left', 'disk full', 'not enough space', 'not enough disk')):
                return True
        current = current.__cause__ or current.__context__
    return False


def run_group_request(request, *, hooks=None, store=None, progress=None):
    """Execute one planned model group; model instance is shared only inside it.

    Every action is re-verified from refs/inputs before publication. Frames are
    decoded one at a time and crops are prepared in bounded batches. Only
    completed artifacts are published; failed claims are released.
    """
    if not isinstance(request, dict) or request.get('schema_version') != 1:
        raise StoreError('Unsupported stage group request')
    if store is None:
        store = ArtifactStore(request['dataset_root'], request.get('store_path'))
    group = request.get('group')
    actions = request.get('actions')
    if (not isinstance(group, dict) or not isinstance(actions, list) or not actions
            or not isinstance(group.get('keys'), list)):
        raise StoreError('Invalid stage group request')
    loader = group.get('loader')
    if loader not in ('yolo', 'sam', 'wd'):
        raise StoreError('Invalid group loader')
    keys = group['keys']
    if len(keys) != len(set(keys)) or set(keys) != {a.get('computation_key') for a in actions}:
        raise StoreError('Group keys and actions mismatch')
    for action in actions:
        if stage_loader(action.get('stage')) != loader:
            raise StoreError('Group contains an action of another loader')
    frames = request.get('frames')
    if not isinstance(frames, dict):
        raise StoreError('Group request requires frame references')
    run_id = request.get('run_id')
    claim_owner = request.get('claim_owner')

    def emit(phase, model=None):
        if progress is not None:
            try:
                progress(phase, model)
            except Exception:
                pass

    emit('prepare', loader)
    report_rows = {}
    pending = []
    for action in actions:
        key = action['computation_key']
        if not action.get('force'):
            hit = store.lookup(key)
            if hit['status'] == 'reused':
                report_rows[key] = dict(computation_key=key, stage=action['stage'],
                                        status='reused', reason='compatible',
                                        artifact_id=hit['artifact_id'], parent_refs=[])
                continue
        pending.append(action)
    counters = dict(_ZERO_COUNTERS)
    geometry_attempts = {}
    if not pending:
        return dict(schema_version=1, group_id=group.get('group_id'), pid=os.getpid(),
                    ok=True, complete=True, failure=None,
                    actions=[report_rows[key] for key in keys if key in report_rows],
                    counters=counters, geometry_attempts=geometry_attempts)
    if loader == 'wd':
        model = pending[0].get('model')
        if not isinstance(model, dict):
            raise StoreError('WD group requires a model specification')
        inference = dict(schema_version=1, wd=deepcopy(model), sources=[])
    else:
        inference = dict(schema_version=1,
                         wd={'identity': {'weights_sha256': 'stage-group-unused-wd'}},
                         sources=[])
    options = dict(request.get('options') or {})
    inner_hooks = dict(hooks or {})
    if progress is not None:
        inner_hooks['phase'] = emit
    sam_session = None
    if loader == 'sam' and 'sam' not in inner_hooks:
        sam_session = _SamGroupSession(emit)
        inner_hooks['sam_worker_factory'] = sam_session.factory
    calculator = None
    fatal_failure = None

    def failure_row(action, exc):
        nonlocal fatal_failure
        failure = 'disk_full' if _is_disk_full(exc) else None
        if failure is not None:
            fatal_failure = failure
        return dict(computation_key=action['computation_key'], stage=action['stage'],
                    status='failed', reason=failure or type(exc).__name__,
                    detail=str(exc), failure=failure, parent_refs=[])

    try:
        calculator = PersistentCalculator(store, inference, options=options, hooks=inner_hooks)
        batch_size = calculator.options.get('region_batch_size', 8)
        if type(batch_size) is not int or batch_size < 1:
            raise StoreError('region_batch_size must be a positive integer')
        pending_by_frame = {}
        for action in pending:
            frame_id = action.get('frame_id') or (action.get('dispatch') or {}).get('frame_id')
            if not isinstance(frame_id, str) or frame_id not in frames:
                raise StoreError('Action references an unselected frame')
            pending_by_frame.setdefault(frame_id, []).append(action)
        for frame_id in frames:
            if fatal_failure:
                break
            frame_actions = pending_by_frame.get(frame_id)
            if not frame_actions:
                continue
            emit('prepare', None)
            with open_selected_frame(store, frames[frame_id]) as image:
                if loader == 'wd':
                    full_actions = [a for a in frame_actions if a['stage'] == 'wd_full']
                    crop_actions = [a for a in frame_actions if a['stage'] == 'wd_crop']
                    for action in full_actions:
                        key = action['computation_key']
                        _verify_stage_action(action)
                        claim = store.claim(key, refresh=bool(action.get('force')),
                                            owner=claim_owner)
                        if claim['status'] == 'reused':
                            report_rows[key] = dict(computation_key=key, stage='wd_full',
                                                    status='reused', reason='compatible',
                                                    artifact_id=claim['artifact_id'],
                                                    parent_refs=[])
                            continue
                        if claim['status'] == 'waiting':
                            report_rows[key] = dict(computation_key=key, stage='wd_full',
                                                    status='waiting', reason='active_owner',
                                                    parent_refs=[])
                            continue
                        try:
                            with LeaseHeartbeat(store, claim) as lease:
                                raw = calculator._wd_scores([image])[0]
                                if lease.error:
                                    raise lease.error
                                ref = store.publish(claim, 'wd_full', raw, run_id=run_id)
                            report_rows[key] = dict(computation_key=key, stage='wd_full',
                                                    status='computed', reason='cache_miss',
                                                    artifact_id=ref, parent_refs=[])
                        except Exception as exc:
                            try:
                                store.release(claim)
                            except StoreError:
                                pass
                            report_rows[key] = failure_row(action, exc)
                            if fatal_failure:
                                break
                    if fatal_failure:
                        break
                    for start in range(0, len(crop_actions), batch_size):
                        if fatal_failure:
                            break
                        batch = crop_actions[start:start + batch_size]
                        claims = []
                        for action in batch:
                            key = action['computation_key']
                            if key in report_rows:
                                continue
                            claim = store.claim(key, refresh=bool(action.get('force')),
                                                owner=claim_owner)
                            if claim['status'] == 'reused':
                                report_rows[key] = dict(computation_key=key, stage='wd_crop',
                                                        status='reused', reason='compatible',
                                                        artifact_id=claim['artifact_id'],
                                                        parent_refs=[])
                            elif claim['status'] == 'waiting':
                                report_rows[key] = dict(computation_key=key, stage='wd_crop',
                                                        status='waiting', reason='active_owner',
                                                        parent_refs=[])
                            else:
                                claims.append((action, claim))
                        if not claims:
                            continue
                        published = set()
                        try:
                            with ExitStack() as stack:
                                leases = [stack.enter_context(LeaseHeartbeat(store, claim))
                                          for _, claim in claims]
                                crops = []
                                for action, claim in claims:
                                    crop, computed_key = _prepare_crop(store, image, action)
                                    stack.enter_context(crop)
                                    if computed_key != action['computation_key']:
                                        raise StoreError(
                                            'Crop pixels/geometry do not match planned key')
                                    crops.append((action, claim, crop))
                                rows = calculator._wd_scores([crop for _, _, crop in crops])
                                if len(rows) != len(crops):
                                    raise StoreError('WD returned wrong batch length')
                                for (action, claim, crop), raw, lease in zip(
                                        crops, rows, leases):
                                    if lease.error:
                                        raise lease.error
                                    key = action['computation_key']
                                    ref = store.publish(
                                        claim, 'wd_crop', raw,
                                        dependencies=_dependency_refs(store, action),
                                        run_id=run_id)
                                    published.add(key)
                                    report_rows[key] = dict(
                                        computation_key=key, stage='wd_crop',
                                        status='computed', reason='cache_miss',
                                        artifact_id=ref, parent_refs=[])
                        except Exception as exc:
                            for action, claim in claims:
                                key = action['computation_key']
                                if key in published:
                                    continue
                                try:
                                    store.release(claim)
                                except StoreError:
                                    pass
                                report_rows[key] = failure_row(action, exc)
                else:
                    for action in frame_actions:
                        if fatal_failure:
                            break
                        key = action['computation_key']
                        _verify_stage_action(action)
                        descriptor = action.get('dispatch') or {}
                        source = descriptor.get('source_spec')
                        if not isinstance(source, dict) or source.get('kind') != loader:
                            raise StoreError('Geometry action source does not match loader')
                        claim = store.claim(key, refresh=bool(action.get('force')),
                                            owner=claim_owner)
                        if claim['status'] == 'reused':
                            report_rows[key] = dict(
                                computation_key=key, stage=action['stage'],
                                status='reused', reason='compatible',
                                artifact_id=claim['artifact_id'], parent_refs=[])
                            continue
                        if claim['status'] == 'waiting':
                            report_rows[key] = dict(
                                computation_key=key, stage=action['stage'],
                                status='waiting', reason='active_owner', parent_refs=[])
                            continue
                        geometry_attempts[action['source']] = (
                            geometry_attempts.get(action['source'], 0) + 1)
                        try:
                            with LeaseHeartbeat(store, claim) as lease:
                                value = calculator._geometry_with_source(
                                    action, source, image)
                                if lease.error:
                                    raise lease.error
                                dependency_refs = _dependency_refs(store, action)
                                ref = store.publish(
                                    claim, action['stage'],
                                    value.get('payload', value),
                                    dependencies=dependency_refs + value.get(
                                        'artifact_dependencies', []),
                                    blobs=value.get('blobs'), run_id=run_id)
                            report_rows[key] = dict(
                                computation_key=key, stage=action['stage'],
                                status='computed', reason='cache_miss',
                                artifact_id=ref, parent_refs=dependency_refs)
                        except Exception as exc:
                            try:
                                store.release(claim)
                            except StoreError:
                                pass
                            report_rows[key] = failure_row(action, exc)
        counters = deepcopy(calculator.counters)
        emit('prepare', loader)
    finally:
        if calculator is not None:
            calculator.close()
        if sam_session is not None:
            sam_session.close()
    ordered = [report_rows.get(key, dict(computation_key=key, status='missing',
                                         reason='not_processed', parent_refs=[]))
               for key in keys]
    complete = all(row.get('status') in ('reused', 'computed') for row in ordered)
    return dict(schema_version=1, group_id=group.get('group_id'), pid=os.getpid(),
                ok=bool(complete and not fatal_failure), complete=complete,
                failure=fatal_failure, actions=ordered, counters=counters,
                geometry_attempts=geometry_attempts)


class SeriesRunner:
    """Shared streaming planner/executor over one ArtifactStore and frame refs."""

    def __init__(self, store, variants, *, open_frame=None, hooks=None,
                 group_runner=None, options=None, limits=None, python=None,
                 worker_module='Scripts.stage_worker', cwd=None, env=None,
                 timeout=None, cancel=None, monitor_factory=None, temp_root=None,
                 digest_cache=None, identity_anchors=None):
        self.store = store
        self.variants = normalize_series_variants(variants)
        self.open_frame = open_frame or (lambda frame: open_selected_frame(store, frame))
        self.hooks = hooks
        self.group_runner = group_runner
        self.digest_cache = digest_cache
        self.identity_anchors = dict(identity_anchors or {})
        self.options = dict(options or {})
        if (self.options.get('schedule') != 'staged_cpu'
                and any(variant_options.get('schedule') == 'staged_cpu'
                        for _, _, variant_options in self.variants)):
            self.options['schedule'] = 'staged_cpu'
        self.limits = limits
        self.python = python
        self.worker_module = worker_module
        self.cwd = cwd
        self.env = env
        self.timeout = timeout
        self.cancel = cancel
        self.monitor_factory = monitor_factory
        self.temp_root = temp_root
        self._process_runner = None

    def plan(self, frames, *, mode='reuse', refresh=(), carry=()):
        if mode not in ('reuse', 'reuse_only', 'refresh'):
            raise StoreError('Unknown inference mode')
        return _scan_series(self.store, frames, self.variants, open_frame=self.open_frame,
                            mode=mode, refresh=refresh, carry=carry,
                            digest_cache=self.digest_cache,
                            identity_anchors=self.identity_anchors)

    def _request(self, plan_document, group):
        return build_group_request(self.store, plan_document, group, options=self.options)

    def _run_group(self, request):
        if self.group_runner is not None:
            return self.group_runner(request)
        if self.hooks is not None:
            return run_group_request(request, store=self.store, hooks=self.hooks)
        if self._process_runner is None:
            from .Scripts.low_ram_runner import ProcessGroupRunner
            self._process_runner = ProcessGroupRunner(
                self.store, limits=self.limits, python=self.python,
                worker_module=self.worker_module, cwd=self.cwd, env=self.env,
                timeout=self.timeout, cancel=self.cancel,
                monitor_factory=self.monitor_factory, temp_root=self.temp_root)
        return self._process_runner.run(request)

    def run(self, frames, *, mode='reuse', refresh=(), run_id=None, assemble=True):
        if mode not in ('reuse', 'reuse_only', 'refresh'):
            raise StoreError('Unknown inference mode')
        run_id = run_id or uuid4().hex
        first = self.plan(frames, mode=mode, refresh=refresh)
        carry = {action['computation_key'] for action in first['actions']
                 if action['status'] == 'invalidated'
                 and action.get('reason') in ('refresh_selected', 'dependency_refreshed')}
        counters = dict(_ZERO_COUNTERS)
        geometry_attempts = {}
        group_reports, issues = [], []
        plan_now = first
        executed = set()
        while plan_now['groups']:
            group = plan_now['groups'][0]
            if group['loader'] == 'wd' and plan_now['deferred']:
                break
            if group['group_id'] in executed:
                issues.append({'group_id': group['group_id'], 'reason': 'no_progress'})
                break
            executed.add(group['group_id'])
            request = self._request(plan_now, group)
            report = self._run_group(request)
            group_reports.append(dict(group_id=group['group_id'], wave=group['wave'],
                                      loader=group['loader'], model_key=group['model_key'],
                                      keys=list(group['keys']), report=report))
            for name, value in (report.get('counters') or {}).items():
                counters[name] = counters.get(name, 0) + value
            for source, value in (report.get('geometry_attempts') or {}).items():
                geometry_attempts[source] = geometry_attempts.get(source, 0) + value
            if not report.get('complete'):
                issue = {'group_id': group['group_id'],
                         'reason': report.get('failure') or report.get('stop_reason')
                         or 'group_failed',
                         'actions': [row for row in report.get('actions', [])
                                     if row.get('status') not in ('reused', 'computed')]}
                for field in ('diagnosis', 'status', 'failure', 'stop_reason'):
                    if report.get(field) is not None:
                        issue[field] = report.get(field)
                issues.append(issue)
                break
            for key in group['keys']:
                carry.discard(key)
            plan_now = self.plan(frames, mode='reuse', refresh=(), carry=carry)
        complete = not issues and plan_now['ready']
        result = dict(schema_version=1, mode=mode, run_id=run_id, plan=plan_now,
                      groups=group_reports, counters=counters,
                      geometry_attempts=geometry_attempts, issues=issues, complete=complete)
        if assemble:
            evidence, assembly = {}, {}
            for frame in plan_now['frames']:
                frame_id = frame['id']
                evidence[frame_id], assembly[frame_id] = {}, {}
                with self.open_frame(frame) as image:
                    for variant_name, inference, options in self.variants:
                        calculator = PersistentCalculator(self.store, inference, options=options,
                                                          digest_cache=self.digest_cache,
                                                          identity_anchor=self.identity_anchors.get(variant_name))
                        try:
                            raw, report = calculator.compute_image(
                                image, mode='reuse_only', run_id=run_id,
                                relative_path=frame.get('relative_path'))
                        finally:
                            calculator.close()
                        evidence[frame_id][variant_name] = (
                            report.get('evidence_ref') if raw is not None else None)
                        assembly[frame_id][variant_name] = report
            result['evidence'] = evidence
            result['assembly'] = assembly
        return result
