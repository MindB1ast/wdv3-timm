"""Bounded execution of independent model groups. A wave is a resource barrier."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock


DEFAULTS = dict(mode='sequential',work_batch=2,yolo_batch=1,sam_batch=1,full_batch=1,
                region_batch=4,max_concurrent=2,ram_mb=0,vram_mb=0,reserve_mb=512,
                detector_mb=0,fallback=True)


def settings(value=None):
    value={} if value is None else value
    if not isinstance(value,dict) or set(value)-DEFAULTS.keys():
        raise ValueError('Unknown model schedule settings')
    result={**DEFAULTS,**value}
    if result['mode'] not in ('sequential','parallel','auto') or type(result['fallback']) is not bool:
        raise ValueError('Invalid model schedule mode/fallback')
    for name,v in result.items():
        if name not in ('mode','fallback') and (type(v) is not int or v < (0 if name.endswith('_mb') else 1)):
            raise ValueError(f'Invalid schedule {name}')
    return result


def available():
    try:
        import psutil
        ram=psutil.virtual_memory().available//2**20
    except (ImportError,OSError):
        ram=0
    import torch
    try:
        vram=torch.cuda.mem_get_info()[0]//2**20 if torch.cuda.is_available() else 0
    except (RuntimeError,OSError):
        vram=0
    return ram,vram


@dataclass
class Job:
    name: str
    resource: object
    memory: int
    gpu: bool
    run: object


class Scheduler:
    def __init__(self, policy, events, probe=available):
        self.policy=settings(policy)
        self.events=events
        self.probe=probe
        self.lock=Lock()
        self.active=0

    def log(self, event, **info):
        with self.lock:
            self.active += int(event=='start')-int(event=='release')
            self.events.append(dict(event=event,active=self.active,**info))

    def wave(self,jobs):
        p=self.policy
        if p['mode']=='sequential':
            return jobs[:1]
        free=self.probe()
        ram,vram=(max(0,min(limit or size,size)-p['reserve_mb'])
                  for limit,size in zip((p['ram_mb'],p['vram_mb']),free))
        self.log('budget',ram_mb=ram,vram_mb=vram)
        wave=[]
        for job in jobs:
            if not job.memory or job.memory>ram or (job.gpu and job.memory>vram):
                if not wave:
                    return [job]
                break
            if any(other.resource==job.resource for other in wave):
                break
            wave.append(job)
            ram-=job.memory
            if job.gpu:
                vram-=job.memory
            if len(wave)>=p['max_concurrent']:
                break
        return wave

    def execute(self,job,retry=False):
        import torch
        self.log('start',name=job.name,retry=retry)
        try:
            with torch.inference_mode():
                job.run(2 if retry else 1)
        except BaseException as exc:
            self.log('error',name=job.name,error=str(exc))
            if not retry and self.policy['fallback'] and isinstance(exc,(MemoryError,torch.OutOfMemoryError)):
                return False
            if hasattr(exc,'add_note'):
                exc.add_note(f'WDV3 {job.name}, mode={self.policy["mode"]}, retry={retry}')
            raise
        finally:
            self.log('release',name=job.name)
        return True

    def run(self,jobs):
        jobs=list(jobs)
        while jobs:
            wave=self.wave(jobs)
            jobs=jobs[len(wave):]
            self.log('wave',mode='parallel' if len(wave)>1 else 'sequential',jobs=[j.name for j in wave])
            if len(wave)==1:
                success=[self.execute(wave[0])]
            else:
                with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                    success=list(pool.map(self.execute,wave))
            for job,done in zip(wave,success):
                if not done:
                    self.log('fallback',mode='sequential',name=job.name)
                    self.execute(job,True)
