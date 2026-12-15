"""Model-independent score reduction and the single WD inference boundary."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import fsum, isfinite
from .Scripts.tag_names import canonical_tag
from .Scripts.region_tagging import RegionTagger
from .comfy_evidence import digest, model_identity

CATEGORIES = ('general', 'character', 'ratings')
METHODS = ('max', 'weighted_mean', 'selected')
SCOPES = ('all', 'full', 'regions')


class SingleWD:
    def __init__(self, runtime):
        self.runtime = runtime
        self.identity = model_identity(runtime)

    @contextmanager
    def scorer(self):
        wd = self.runtime
        network = None
        try:
            network = wd.model
            network.to(wd.device)
            yield RegionTagger(network, wd.transform, wd.labels, wd.device).score_batch
        finally:
            if hasattr(wd, 'release_weights'):
                network = None
                wd.release_weights()
            elif network is not None:
                network.to('cpu')


@dataclass(frozen=True)
class Member:
    id: str
    runtime: object
    scope: str = 'all'
    sources: tuple = ()
    weight: float = 1.
    memory_mb: int = 0

    def __post_init__(self):
        if not isinstance(self.id,str) or not self.id.strip() or self.id != self.id.strip():
            raise ValueError('member_id: expected nonempty ID')
        if self.scope not in SCOPES or not isinstance(self.sources,(list,tuple)) or any(
                not isinstance(s,str) or not s.strip() for s in self.sources):
            raise ValueError(f'{self.id}: invalid scope/sources')
        if self.scope == 'full' and self.sources:
            raise ValueError(f'{self.id}: full scope does not accept region sources')
        if type(self.weight) not in (int,float) or not isfinite(self.weight) or self.weight < 0:
            raise ValueError(f'{self.id}: invalid weight')
        if type(self.memory_mb) is not int or self.memory_mb < 0:
            raise ValueError(f'{self.id}: invalid memory_mb')
        if isinstance(self.runtime, Ensemble):
            raise ValueError('Use single WD models as members')

    def accepts(self, source):
        if source is None:
            return self.scope != 'regions'
        return self.scope != 'full' and (not self.sources or source in self.sources)

    def settings(self):
        return dict(id=self.id,scope=self.scope,sources=sorted(set(self.sources)),weight=self.weight)


class Ensemble:
    def __init__(self, members, policies=None, schedule=None):
        from .Scripts.model_schedule import settings
        self.members = tuple(sorted(members,key=lambda m:m.id))
        ids = {m.id for m in self.members}
        if not ids or len(ids)!=len(self.members):
            raise ValueError('Ensemble needs unique member IDs and at least one member')
        self.policies = {cat:dict(method='max') for cat in CATEGORIES}
        for cat, spec in (policies or {}).items():
            if cat not in CATEGORIES or not isinstance(spec,dict) or spec.get('method') not in METHODS:
                raise ValueError(f'{cat}: unknown ensemble method')
            self.policies[cat] = dict(method=spec['method'])
            if spec['method']=='selected':
                if spec.get('member') not in ids:
                    raise ValueError(f'{cat}: selected member not found')
                self.policies[cat]['member'] = spec['member']
        self.schedule = settings(schedule)
        self.model_id = 'wd-ensemble-v1'

    def validate_sources(self, names):
        for m in self.members:
            unknown = set(m.sources)-set(names)
            if unknown:
                raise ValueError(f'{m.id}: unknown sources: {sorted(unknown)}')

    @property
    def persistent_identity(self):
        members = [dict(m.settings(),model=model_identity(m.runtime)) for m in self.members]
        return dict(model_id=self.model_id,members=members,policies=self.policies,
                    combination_id=digest([members,self.policies]))

    def config(self):
        members=[]
        for member in self.members:
            runtime=member.runtime
            if hasattr(runtime,'example_id'):
                members.append(dict(member.settings(),memory_mb=member.memory_mb,loader=dict(example=runtime.example_id)))
                continue
            if not hasattr(runtime,'directory'):
                raise ValueError(f'{member.id}: saving requires a portable WD loader')
            members.append(dict(member.settings(),memory_mb=member.memory_mb,
                loader=dict(model=runtime.model_id,device=str(runtime.device),
                            local_model_path=str(runtime.directory),download_missing=False)))
        return dict(schema_version=1,members=members,policies=self.policies,schedule=self.schedule)


def from_config(value, *, load=False):
    if not isinstance(value,dict) or type(value.get('schema_version')) is not int or value['schema_version']!=1:
        raise ValueError('ensemble: expected schema_version=1')
    members=[]
    for spec in value.get('members',[]):
        fields=dict(spec)
        loader=fields.pop('loader',None)
        if isinstance(loader,dict) and set(loader)=={'example'} and loader['example'] in ('A','B'):
            runtime = example_model(loader['example']) if load else None
            members.append(Member(runtime=runtime,**fields))
            continue
        if (not isinstance(loader,dict) or not isinstance(loader.get('model'),str) or not loader['model']
                or not isinstance(loader.get('device'),str)
                or loader['device'].split(':')[0] not in ('cpu','auto','cuda')):
            raise ValueError('ensemble: invalid loader')
        runtime=None
        if load:
            from .comfy_nodes import WDModelLoader
            runtime=WDModelLoader().load(**loader)[0]
        members.append(Member(runtime=runtime,**fields))
    return Ensemble(members,value.get('policies'),value.get('schedule'))


def example_model(name):
    """Tiny, deterministic CPU logits for the shipped offline workflow."""
    import torch
    from .comfy_nodes import WDRuntime
    from .Scripts.wdv3_timm import LabelData

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            scores = [.75,.25,.875] if name=='A' else [.125,.875,.25]
            self.register_buffer('logits',torch.logit(torch.tensor(scores)))

        def forward(self,batch):
            return self.logits.expand(len(batch),-1)

    class FixedTransform:
        def __call__(self,image):
            return torch.zeros(3,4,4)

        def __repr__(self):
            return 'ensemble-example-zeros-v1'

    labels = LabelData(['smile','hat','safe'],[2],[0,1],[])
    wd = WDRuntime(Fixed(),FixedTransform(),labels,torch.device('cpu'),'example-'+name)
    wd.example_id = name
    return wd


def normalize(row):
    result={}
    for cat in CATEGORIES:
        scores=result[cat]={}
        for tag,raw in row[cat].items():
            name=canonical_tag(tag)
            value=float(raw)
            if not name or not 0 <= value <= 1:
                raise ValueError(f'Invalid WD score: {cat}/{tag}')
            scores[name]=max(scores.get(name,0.),value)
    return result


def reduce_scores(raw, members, policies):
    """Keep distinct categories and never fill missing entries with zero."""
    result={}
    for cat in CATEGORIES:
        policy=policies[cat]
        method=policy['method']
        scores=result[cat]={}
        if method=='selected':
            scores.update(raw.get(policy['member'],{}).get(cat,{}))
            continue
        weights={}
        for member in members:
            values=raw.get(member.id,{}).get(cat,{})
            if method=='max':
                for tag,score in values.items():
                    scores[tag]=max(scores.get(tag,0.),score)
            elif member.weight:
                for tag,score in values.items():
                    weights.setdefault(tag,[]).append((member.weight,score))
        for tag,pairs in weights.items():
            scale=max(w for w,_ in pairs)
            scores[tag]=fsum(w/scale*v for w,v in pairs)/fsum(w/scale for w,_ in pairs)
    return result
