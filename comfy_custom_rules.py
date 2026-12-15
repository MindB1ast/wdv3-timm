"""Execute a rule against one frame. Reads finish before the first write."""
from collections import defaultdict
from copy import deepcopy
from .Scripts import custom_rules as cr
from .Scripts.configs import DetectorConfig
from .Scripts.evidence import Bundle
from .Scripts.tag_utils import TagMatcher, format_result, rule_matcher, source_owners


def snapshot(record):
    return {k:deepcopy(record[k]) for k in (*cr.CATEGORIES,'origin_candidates','provenance') if k in record}


def rank(item):
    score = item['score']
    return (-(score if score is not None else -1),item['origin_source'],item['origin_region_uid'],item['path'])


def candidates(record, category, tag, name, uid):
    existing = record.get('origin_candidates',{}).get(category,{}).get(tag)
    if existing:
        return deepcopy(existing)
    return [dict(score=record[category][tag],origin_source=name,origin_region_uid=uid,
                 path=[uid], provenance=deepcopy(record.get('provenance',{}).get(tag)))]


class Step:
    def __init__(self,frame,rule,final=None):
        from .comfy_evidence import _full_only_matchers
        self.frame, self.rule = frame, rule
        self.areas = cr.Areas(frame)
        self.areas.check_sources(rule)
        self.configs = {c['name']:DetectorConfig.from_dict(c) for c in frame.get('settings',{}).get('sources',[])}
        self.full_only = _full_only_matchers(self.configs.values())
        self.phase = rule['phase']
        self.action = rule['action']
        self.tags = rule['tags']
        self.matcher = TagMatcher(self.tags['literal'],self.tags['regex'])
        self.work = {uid:row.get('aggregate',row) if self.phase != 'local' else row
                     for uid,row in self.areas.records.items()}
        if final is not None:
            self.work['caption'] = final
        self.changes = defaultdict(list)

    def read(self,uid,area):
        row = self.areas.records[uid]
        if self.phase != 'local' and area['reading_set']=='own':
            return row['own_snapshot']
        return self.work[uid]

    def event(self,source,target,category,tag,before,after,reason,**extra):
        self.frame.setdefault('rule_history',[]).append(dict(rule_id=self.rule['id'],phase=self.phase,
            action=self.action,source=source,target=target,category=category,tag=tag,before=before,
            after=after,score=after if after is not None else before,reason=reason,
            snapshot=self.rule['source']['reading_set'],**extra))

    def reject(self,uid,cat,tag,origin):
        name = self.areas.names.get(uid)
        config = self.configs.get(name)
        if config:
            if tag in rule_matcher(config,'remove_tags_from_region'):
                return 'remove_from_regions'
            allowed = rule_matcher(config,'allowed_tags')
            if allowed and tag not in allowed:
                return 'not_in_allowed_tags'
        if (config or origin != 'full') and tag in self.full_only[cat]:
            return 'composition_full_only'
        owners = source_owners(self.configs.values(),[tag]).get(tag)
        if owners and origin not in owners:
            return 'owned_by_other_sources'
        if self.phase == 'caption':
            options = self.frame.get('settings',{}).get('options',{})
            if tag in TagMatcher(options.get('remove_tags',''),options.get('remove_tags_regex',[])):
                return 'global_remove'
            if origin == 'full' and any(self.frame['detectors'][c.name] and tag in
                    rule_matcher(c,'remove_tags_from_full') for c in self.configs.values()):
                return 'remove_from_full'
            policy = self.configs.get(origin)
            if policy and tag in rule_matcher(policy,'exclude_from_region') and not any(
                    tag in self.areas.records['full']['own_snapshot'][k] for k in cr.CATEGORIES):
                return 'requires_full_confirmation'

    def run(self,depth=None):
        for anchor in self.areas.select(self.rule['anchors']):
            row = self.areas.records[anchor]
            if depth is not None and row.get('depth',0) != depth:
                continue
            try:
                self.plan(anchor)
            except cr.MissingParent:
                self.event(anchor,None,None,None,None,None,'missing_parent')
        for key,changes in sorted(self.changes.items()):
            self.commit(*key,changes)

    def plan(self,anchor):
        source,target = self.rule['source'],self.rule['target']
        sources = self.areas.select(source,anchor)
        if target['relation']=='caption':
            destinations = ['caption']
        elif target['relation']=='contribution':
            destinations = [anchor]
        else:
            destinations = self.areas.select(target,anchor)
        for uid in destinations:
            for cat in cr.CATEGORIES:
                if self.tags['category'] in (cat,'both'):
                    self.select(anchor,uid,cat,sources)

    def select(self,anchor,uid,cat,sources):
        target = self.work[uid][cat]
        source = self.rule['source']
        inputs = {k:self.read(k,source) for k in sources}
        names = set(target).union(*(r[cat] for r in inputs.values()))
        if self.action=='add_literal':
            names.update(self.tags['literal'])
        for tag in sorted(names):
            if self.tags['mode']!='all' and tag not in self.matcher:
                continue
            if not cr.matches(self.rule.get('condition'),self.areas,anchor,self.read,cat,tag,self.rule['id']):
                continue
            providers = [k for k,r in inputs.items() if tag in r[cat]]
            present = tag in self.matcher if source['relation']=='literal' else bool(providers)
            if self.action=='threshold':
                remove = tag in target and not cr.above(target[tag],self.rule['score'],self.rule['id'])
            else:
                remove = (self.action=='subtract' and present or
                          self.action in ('intersect','replace_selected') and not present)
            key = (uid,cat,tag)
            if remove:
                if tag in target or self.action=='replace_selected' or (
                        self.phase=='aggregate' and self.action=='subtract' and
                        self.rule['target']['relation']=='parent'):
                    self.changes[key].extend((src,None) for src in providers or [anchor])
                continue
            if self.action in ('threshold','subtract','intersect'):
                continue
            if self.action=='add_literal':
                if tag not in self.tags['literal']:
                    continue
                score = self.rule['score']
                manual = dict(source='manual_rule',assigned_score=score)
                providers = [anchor]
                inputs = {anchor:{cat:{tag:score},'provenance':{tag:manual}}}
            for src in providers:
                if self.action=='move' and src==uid:
                    continue
                group = candidates(inputs[src],cat,tag,self.areas.names[src],src)
                for item in group:
                    reason = self.reject(uid,cat,tag,item['origin_source'])
                    if reason:
                        self.event(src,uid,cat,tag,target.get(tag),target.get(tag),reason,
                                   rejected_score=item['score'])
                        continue
                    if item['path'][-1] != uid:
                        item['path'].append(uid)
                    self.changes[key].append((src,item))
                    if self.action=='move':
                        self.changes[src,cat,tag].append((src,None))

    def commit(self,uid,cat,tag,changes):
        record = self.work[uid]
        scores = record[cat]
        before = scores.get(tag)
        incoming = [item for _,item in changes if item is not None]
        origins = record.setdefault('origin_candidates',{'general':{},'character':{}})[cat]
        provenance = record.setdefault('provenance',{})
        if len(incoming)!=len(changes):
            if self.rule['target']['relation']=='contribution':
                self.frame.setdefault('_excluded_origins',{}).setdefault(uid,{}).setdefault(cat,[]).append(tag)
            if self.phase=='aggregate' and self.action=='subtract' and self.rule['target']['relation']=='parent':
                self.areas.records[uid].setdefault('_rule_removals',{}).setdefault(cat,{})[tag] = self.rule['id']
            scores.pop(tag,None)
            origins.pop(tag,None)
            if not any(tag in record[k] for k in cr.CATEGORIES):
                provenance.pop(tag,None)
            status = 'rejected'
        else:
            excluded = self.frame.get('_excluded_origins',{}).get(uid,{}).get(cat,[])
            if tag in excluded:
                excluded.remove(tag)
            self.areas.records.get(uid,{}).get('_rule_removals',{}).get(cat,{}).pop(tag,None)
            previous = candidates(record,cat,tag,self.areas.names.get(uid,'caption'),uid) if tag in scores else []
            policy = self.rule['score_policy']
            winner = min(incoming,key=rank)
            if previous and (policy=='keep_target' or policy=='max' and rank(previous[0]) < rank(winner)):
                winner = previous[0]
            group = [winner]
            for item in sorted(previous+incoming,key=rank):
                if item not in group:
                    group.append(item)
            origins[tag] = group
            scores[tag] = winner['score']
            provenance[tag] = dict(winner['provenance'] or dict(source=winner['origin_source'],
                model_score=winner['score']),origin_source=winner['origin_source'],
                origin_region_uid=winner['origin_region_uid'],path=winner['path'])
            status = 'accepted'
        record.setdefault('decisions',{}).setdefault(cat,{})[tag] = dict(status=status,
            score=scores.get(tag,before),reason='custom_rule',rule_id=self.rule['id'])
        format_result(record,record.get('caption'))
        self.event(sorted({s for s,_ in changes}),uid,cat,tag,before,scores.get(tag),status,
                   target_kind=self.rule['target']['relation'])


def run(frame,phase,depth=None,final=None):
    for rule in frame.get('rule_plan',[]):
        if 'recipe' in rule:
            continue
        if rule['phase'] != phase:
            continue
        if phase=='caption' and (rule['target']['relation']=='caption') != (final is not None):
            continue
        Step(frame,rule,final).run(depth)


def install(tag_sets,chain,*,attached=False,mixed=False):
    if tag_sets.kind!='tag_sets':
        raise ValueError('Apply Tag Rules needs tag_sets')
    data = tag_sets.data()
    if not mixed:
        chain = cr.rules(chain)
    custom = [op for op in chain if op['operation']=='custom_rule']
    for rule in chain:
        if 'recipe' in rule and rule['enabled']:
            raise ValueError(f"rule_id={rule['id']}: recipe: подключите копию к Region Tag Rules до локальной фильтрации")
    for frame in data['frames']:
        if 'rule_base' in frame:
            base = frame['rule_base']
            frame.clear()
            frame.update(deepcopy(base))
        else:
            base = deepcopy(frame)
        plan = []
        settings = frame.get('settings',{})
        for config in settings.get('sources',[]):
            for rule in cr.rules(config.get('custom_rules',[])):
                rule['anchors'] = dict(rule['anchors'],relation='regions',sources=[config['name']])
                plan.append(rule)
        options = cr.rules(settings.get('options',{}).get('custom_rules',[]))
        for rule in options:
            if 'recipe' in rule:
                raise ValueError(f"rule_id={rule['id']}: recipe: требуется Region Tag Rules")
        plan.extend(options)
        cr.unique_ids([*plan,*custom])
        active = [r for r in [*plan,*custom] if r['enabled']]
        if not active and len(custom)==len(chain):
            continue
        frame['rule_plan'] = [r for r in active if 'recipe' not in r]
        frame['rule_base'] = base
        for rule in active:
            if 'recipe' in rule:
                name = rule['anchors']['sources'][0]
                frame.setdefault('rule_history',[]).append(dict(rule_id=rule['id'],phase=rule['phase'],
                    action=rule['action'],source=name,target=rule['target']['relation'],snapshot='basic',
                    reason=rule['recipe']['field'],before=None,after=rule['recipe']['value']))
        areas = cr.Areas(frame)
        for rule in active:
            areas.check_sources(rule)
        if not frame['rule_plan'] and len(custom)==len(chain):
            frame.pop('rule_base')
            continue
        # Preserve the order of local operations even when a preset interleaves
        # existing redundancy filters with custom rules.
        for operation in [*plan,*chain]:
            if operation['operation']!='custom_rule':
                from .Scripts.tag_postprocessing import apply_chain
                local = Bundle.pack('tag_sets',dict(frames=[frame],model=data.get('model',{}),postprocessing=[]))
                updated = apply_chain(local,[operation])['frames'][0]
                frame.clear()
                frame.update(updated)
                areas = cr.Areas(frame)
            elif operation['enabled'] and operation['phase']=='local' and 'recipe' not in operation:
                Step(frame,operation).run()
        for row in areas.records.values():
            row['own_snapshot'] = snapshot(row)
        frame['pending_rules'] = [r['id'] for r in frame['rule_plan'] if r['phase']!='local']
    if not attached:
        previous = data.get('postprocessing',[])
        if 'rule_offset' not in data:
            data['rule_offset'] = len(previous)
        data['postprocessing'] = previous[:data['rule_offset']] + chain
    return Bundle.pack('tag_sets',data)


def reset_aggregate(frame):
    frame['rule_history'] = [e for e in frame.get('rule_history',[]) if e['phase']=='local' or e['snapshot']=='basic']
    frame['full_image']['aggregate'] = aggregate_copy(frame['full_image'])


def aggregate_copy(row):
    record = snapshot(row)
    record.update(ratings=deepcopy(row.get('ratings',{})),decisions={k:{} for k in cr.CATEGORIES})
    for cat in cr.CATEGORIES:
        for tag,score in record[cat].items():
            record['decisions'][cat][tag] = dict(status='accepted',score=score,reason='accepted')
    return format_result(record,row.get('caption'))


def contribution(frame):
    """Split routed candidates by original owner before applying caption restrictions."""
    areas = cr.Areas(frame)
    virtual = {k:v for k,v in frame.items() if k not in ('cascade','rule_plan','rule_base')}
    full = virtual['full_image'] = deepcopy(frame['full_image']['aggregate'])
    full['raw_scores'] = frame['full_image'].get('raw_scores',{})
    virtual['detectors'] = {}
    for name,rows in frame['detectors'].items():
        virtual['detectors'][name] = [dict(general={},character={},ratings={},region_id=-1,
            decisions={'general':{},'character':{}})] if rows else []
    for uid,row in sorted(areas.records.items()):
        if row.get('parent_region_uid') and row.get('tag_route')=='merge_to_parent':
            continue
        aggregate = row['aggregate']
        for cat in cr.CATEGORIES:
            for tag in aggregate[cat]:
                group = candidates(aggregate,cat,tag,areas.names[uid],uid)
                if uid=='full' and all(item['origin_source']!='full' for item in group):
                    full[cat].pop(tag,None)
                    full['decisions'][cat].pop(tag,None)
                for item in group:
                    name = item['origin_source']
                    origin = item['origin_region_uid']
                    if tag in frame.get('_excluded_origins',{}).get(origin,{}).get(cat,[]):
                        continue
                    if name=='full':
                        if uid!='full' and tag not in full[cat]:
                            full[cat][tag] = item['score']
                            full['decisions'][cat][tag] = dict(status='accepted',score=item['score'],reason='routed')
                        continue
                    record = dict(general={},character={},ratings={},region_id=areas.records[origin]['region_id'],
                                  decisions={'general':{},'character':{}},provenance={})
                    record[cat][tag] = item['score']
                    record['decisions'][cat][tag] = dict(status='accepted',reason='routed',score=item['score'],
                                                         origin_region_uid=origin,path=item['path'])
                    record['provenance'][tag] = dict(item['provenance'] or dict(source=name+':'+origin,
                        model_score=item['score']),origin_source=name,origin_region_uid=origin,path=item['path'])
                    virtual['detectors'][name].append(record)
    return virtual


def merge(data):
    from .comfy_cascade_tags import route_cascade_tags
    from .comfy_evidence import merge_tag_sets
    output = []
    for frame in data['frames']:
        if not frame.get('rule_plan'):
            output.extend(merge_tag_sets(Bundle.pack('tag_sets',dict(data,frames=[frame])))['frames'])
            continue
        if frame.get('cascade'):
            if not frame['cascade'].get('routed'):
                routed = route_cascade_tags(Bundle.pack('tag_sets',dict(data,frames=[frame])))
                frame = routed.data()['frames'][0]
        else:
            reset_aggregate(frame)
            for rows in frame['detectors'].values():
                for row in rows:
                    row['aggregate'] = aggregate_copy(row)
            run(frame,'aggregate')
        frame.pop('rule_base',None)
        working = deepcopy(frame)
        run(working,'caption')
        virtual = contribution(working)
        merged = merge_tag_sets(Bundle.pack('tag_sets',dict(data,frames=[virtual]))).data()['frames'][0]
        frame.update(merged_tags=merged['merged_tags'],decisions=merged['decisions'],stage='results',
                     pending_rules=[],rule_history=working.get('rule_history',[]))
        run(frame,'caption',final=frame['merged_tags'])
        for event in frame['rule_history']:
            if event.get('target_kind')=='caption':
                for decision in frame['decisions']:
                    if (decision['category'],decision['tag'])==(event['category'],event['tag']) and event['after'] is None:
                        decision.update(status='rejected',reason='custom_rule',rule_id=event['rule_id'])
        if data.get('postprocessing'):
            frame['settings']['postprocessing'] = data['postprocessing']
        output.append(frame)
    return Bundle.pack('results',dict(data,frames=output))
