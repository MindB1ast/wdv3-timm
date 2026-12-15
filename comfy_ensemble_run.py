"""Scheduled collection. Only the coordinator writes frame geometry and merged scores."""
from base64 import b64decode
from contextlib import ExitStack
from io import BytesIO

import numpy as np
from PIL import Image

from .Scripts.artifact_store import ArtifactStore, StoreError
from .Scripts.cascade import compile_plan, region_uid
from .Scripts.cascade_geometry import map_detection, validate_tree
from .Scripts.configs import DetectorConfig
from .Scripts.evidence import Bundle
from .Scripts.model_schedule import Scheduler, Job
from .Scripts.regions import prepare_region_view
from .Scripts.sam_config import RegionViewConfig
from .comfy_cascade import DetectorAdapters
from .comfy_ensemble import SingleWD, normalize, reduce_scores
from .comfy_evidence import digest, interrupt, png
from .comfy_processing import frame_digest


class Cache:
    def __init__(self, options, root, scheduler):
        self.mode = options.get('cache_mode','off')
        self.selection = {s.strip() for s in options.get('cache_refresh','').split(',') if s.strip()}
        self.scheduler = scheduler
        self.store = None
        if self.mode != 'off':
            from .comfy_automatic_cache import cache_dataset_root
            root = options.get('cache_dataset_root','').strip() or root
            if not root:
                raise StoreError('Ensemble: specify cache_dataset_root or disable cache')
            self.store = ArtifactStore(cache_dataset_root(root))

    def get(self, key, name, *selectors):
        force = self.mode=='refresh' and (not self.selection or
                not self.selection.isdisjoint((key,name,*selectors)))
        if self.store and not force:
            hit = self.store.lookup(key)
            if hit['status']=='reused':
                self.scheduler.log('hit',name=name,key=key)
                return self.store.load(hit['artifact_id'])['payload']
        self.scheduler.log('miss',name=name,key=key)
        if self.mode=='reuse_only':
            raise StoreError(f'reuse_only: missing {name} {key}')

    def put(self, key, stage, value):
        if not self.store:
            return
        claim = self.store.claim(key,refresh=self.mode=='refresh')
        if claim['status']=='reused':
            return
        if claim['status']=='waiting':
            raise StoreError(f'Another process is publishing {key}')
        try:
            self.store.publish(claim,stage,value)
        except BaseException:
            self.store.release(claim)
            raise


def decode_mask(row):
    with Image.open(BytesIO(b64decode(row['mask_png']))) as image:
        return np.asarray(image)!=0


def encode_detection(row):
    result = dict(row)
    if 'mask' in result:
        with Image.fromarray(result.pop('mask').astype(np.uint8)*255) as mask:
            result['mask_png'] = png(mask)
    return result


def batches(items, size):
    for start in range(0,len(items),size):
        interrupt()
        yield items[start:start+size]


def detector_job(group, runtime, scheduler, cache, raw):
    stage = group[0][0]
    device = (stage.detector if stage.kind=='yolo' else stage.sam_model).get('device','auto')
    name = stage.kind+':'+stage.stage_id
    policy = scheduler.policy

    def run(divisor):
        size = max(1,policy[stage.kind+'_batch']//divisor)
        adapter = DetectorAdapters(runtime,dict(sam_batch_size=size,scheduled=True,
            on_load=lambda: scheduler.log('loaded',name=name,kind=stage.kind)))
        try:
            for current, tasks in group:
                remaining = [(key,*task) for key,task in tasks.items() if key not in raw]
                for chunk in batches(remaining,size):
                    with ExitStack() as stack:
                        images = [stack.enter_context(image.crop(box)) for _,image,box in chunk]
                        scheduler.log('batch',name=current.stage_id,size=len(images),kind=current.kind)
                        results = adapter(images,current)
                        for (key,_,_),rows in zip(chunk,results,strict=True):
                            value = [encode_detection(row) for row in rows]
                            cache.put(key,'ensemble_detection',value)
                            raw[key] = value
        finally:
            adapter.finish_detection()
            adapter.models.clear()
    return Job(name,id(group),policy['detector_mb'],device!='cpu',run)


def detect(plan, frames, details, runtime, scheduler, cache, supplied):
    pending = list(plan.stages)
    done = set()
    identity = DetectorAdapters(runtime,{})
    while pending:
        ready = [s for s in pending if not s.parent_stage or s.parent_stage in done]
        groups, raw, links, queued = {}, {}, [], set()
        for stage in ready:
            sid = stage.stage_id
            prepared = supplied is not None and not stage.parent_stage and stage.kind=='sam'
            spec = None
            tasks = {}
            for index,(image,detail) in enumerate(zip(frames,details)):
                rows = detail['detectors'][sid] = []
                parents = detail['detectors'][stage.parent_stage] if stage.parent_stage else [None]
                if not parents:
                    detail['cascade']['report'].append(dict(stage=sid,status='skipped',reason='no_parents'))
                for parent in parents:
                    box = parent['bbox'] if parent else [0,0,*image.size]
                    if prepared:
                        key = (index,sid)
                        raw[key] = [encode_detection(dict(r,confidence=r['segmentation_score']))
                                    for r in supplied[index]['regions'][sid]]
                    else:
                        if spec is None:
                            spec = identity.identity(stage)
                        key = digest(['det-v1',detail['pixels'],box,spec])
                        if key not in queued:
                            queued.add(key)
                            hit = cache.get(key,sid,stage.kind)
                            if hit is None:
                                tasks[key] = (image,box)
                            else:
                                raw[key] = hit
                    links.append((stage,detail,rows,parent,box,key))
            if tasks:
                model = stage.sam_model if stage.kind=='sam' else [
                    stage.detector['model_path'],stage.detector.get('device')]
                groups.setdefault(digest([stage.kind,model]),[]).append((stage,tasks))
        scheduler.run(detector_job(g,runtime,scheduler,cache,raw) for g in groups.values())
        for stage,detail,rows,parent,box,key in links:
            valid = []
            sid = stage.stage_id
            for i,item in enumerate(raw[key]):
                detection = dict(item)
                if 'mask_png' in item:
                    detection['mask'] = decode_mask(item)
                    del detection['mask_png']
                try:
                    valid.append(map_detection(detail['image_id'],sid,parent,i,detail['image_size'],box,detection))
                except ValueError:
                    continue
            valid.sort(key=lambda r:(-float(r.get('confidence',0)),r['bbox'],r['local_detection_index']))
            left = plan.max_regions_per_image-sum(map(len,detail['detectors'].values()))
            kept = valid[:min(left,plan.max_regions_per_parent)]
            for i,row in enumerate(kept):
                row.update(region_id=len(rows),local_detection_index=i,
                           region_uid=region_uid(detail['image_id'],sid,row['parent_region_uid'],i),
                           tag_enabled=stage.tag_enabled,tag_route=stage.tag_route,stage_path=sid.split('/'))
                rows.append(row)
            detail['cascade']['report'].append(dict(stage=sid,found=len(valid),kept=len(kept),
                parent_region_uid=parent['region_uid'] if parent else None,discarded=len(raw[key])-len(valid),
                truncated=len(valid)-len(kept),status='truncated' if len(valid)>len(kept) else
                'complete' if kept else 'empty'))
        done.update(s.stage_id for s in ready)
        pending = [s for s in pending if s.stage_id not in done]


def wd_job(member, scorer, tasks, scheduler, cache, raw):
    name = 'wd:'+member.id

    def run(divisor):
        interrupt()
        with scorer.scorer() as score:
            scheduler.log('loaded',name=name,kind='wd')
            for kind in ('full','region'):
                size = max(1,scheduler.policy[kind+'_batch']//divisor)
                items = [(key,image) for key,(scope,image) in tasks.items() if scope==kind and key not in raw]
                for chunk in batches(items,size):
                    scheduler.log('batch',name=name,kind=kind,size=len(chunk))
                    results = score([image for _,image in chunk])
                    for (key,_),result in zip(chunk,results,strict=True):
                        value = normalize(result)
                        cache.put(key,'ensemble_wd',value)
                        raw[key] = value
    return Job(name,id(member.runtime),member.memory_mb,str(member.runtime.device)!='cpu',run)


def score_views(views, runtime, scheduler, cache, metadata):
    raw, groups, refs = {}, {}, []
    for source,image,row in views:
        keys = {}
        pixels = frame_digest(image)
        for member,entry in zip(runtime.members,metadata['members']):
            if not member.accepts(source):
                continue
            model = digest(entry['model'])
            key = keys[member.id] = digest(['wd-v1',model,pixels,image.size])
            if key in raw or (model in groups and key in groups[model][1]):
                continue
            hit = cache.get(key,member.id,'wd_full' if source is None else 'wd_crop',source)
            if hit is None:
                tasks = groups.setdefault(model,(member,{}))[1]
                tasks[key] = ('full' if source is None else 'region',image)
            else:
                raw[key] = hit
        refs.append((row,keys))
    scheduler.run(wd_job(m,SingleWD(m.runtime),tasks,scheduler,cache,raw) for m,tasks in groups.values())
    if metadata != runtime.persistent_identity:
        raise ValueError('WD resources changed during scoring')
    for row,keys in refs:
        scores = {name:raw[key] for name,key in keys.items()}
        row.update(reduce_scores(scores,runtime.members,runtime.policies),
                   member_scores=scores,member_keys=keys,combination_id=digest([metadata['combination_id'],keys]))


def collect(frames,runtime,*,options,detectors,sam_model,sources,sam_regions,image_paths,dataset_root,progress):
    from .comfy_nested import build_plan
    from .comfy_config import validate_config
    validate_config(dict(schema_version=1,options=options))
    if sam_regions is not None:
        if len(sam_regions)!=len(frames) or any(frame_digest(image)!=record['digest'] or
                list(image.size)!=record['size'] for image,record in zip(frames,sam_regions)):
            raise ValueError('SAM regions belong to a different input')
        sam_model = sam_regions[0]['model_settings']
    plan = None
    configs = []
    if sources or (detectors and detectors[0]):
        data,roots = build_plan(detectors,sam_model,sources)
        plan = compile_plan(data)
        configs = [s.detector if s.kind=='yolo' else DetectorConfig(s.stage_id,'sam3',**s.sam_source['rules']).to_dict()
                   for s in plan.stages]
    runtime.validate_sources([c['name'] for c in configs])
    for member in runtime.members:
        if getattr(member.runtime,'_network',None) is not None:
            member.runtime.release_weights()
    metadata = runtime.persistent_identity
    output = []
    scheduler = Scheduler(runtime.schedule,[])
    cache = Cache(options,dataset_root,scheduler)
    for chunk in batches(list(enumerate(frames)),runtime.schedule['work_batch']):
        scheduler.events = []
        scheduler.log('work',size=len(chunk),requested=runtime.schedule['mode'])
        details = []
        images = []
        for index,image in chunk:
            if progress:
                progress(index,len(frames))
            pixels = digest([image.size,frame_digest(image)])
            detail = dict(image_id=digest([str(image_paths[index]) if image_paths else index,pixels]),
                image_size=list(image.size),image_png=png(image),pixels=pixels,geometry={},full_image={},
                detectors={},source_settings=configs)
            if image_paths:
                detail['image_path'] = str(image_paths[index])
            if plan:
                detail['cascade'] = dict(schema_version=1,plan=data,roots=roots,nested_rules=True,routed=False,report=[])
            images.append(image)
            details.append(detail)
        if plan:
            detect(plan,images,details,runtime,scheduler,cache,
                   [sam_regions[i] for i,_ in chunk] if sam_regions else None)
        with ExitStack() as stack:
            views = []
            for image,detail in zip(images,details):
                views.append((None,image,detail['full_image']))
                for stage in plan.stages if plan else ():
                    for row in detail['detectors'][stage.stage_id]:
                        mask = row.pop('mask',None)
                        if mask is not None:
                            with Image.fromarray(mask.astype(np.uint8)*255) as saved:
                                row['mask_png'] = png(saved)
                        crop,row['view'] = prepare_region_view(image,dict(image_size=list(image.size),bbox=row['bbox']),
                                                               RegionViewConfig(**stage.wd_view),mask)
                        stack.enter_context(crop)
                        if stage.tag_enabled:
                            views.append((stage.stage_id,crop,row))
                        else:
                            row.update(general={},character={},ratings={})
                validate_tree(detail)
            score_views(views,runtime,scheduler,cache,metadata)
        for detail in details:
            detail.pop('pixels')
            detail['ensemble'] = dict(policies=runtime.policies,schedule=runtime.schedule,events=scheduler.events,
                                      members=[m.settings() for m in runtime.members])
        output.extend(details)
    return Bundle.pack('evidence',dict(model=metadata,frames=output))
