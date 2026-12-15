import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch
from PIL import Image
import torch

from audit.test_comfy_nodes import runtime,nodes
from audit.test_comfy_processing import source, FakeSAM, fake_worker
from audit.test_nested_detectors import nested,stack,detect
from wdv3_comfy_test.comfy_ensemble import Ensemble,Member,SingleWD,normalize,reduce_scores,example_model
from wdv3_comfy_test.comfy_ensemble_run import DetectorAdapters
from wdv3_comfy_test.comfy_automatic_cache import cached_evidence
from wdv3_comfy_test.comfy_evidence import collect,apply_filters,model_identity
from wdv3_comfy_test.comfy_processing import tag_folder
from wdv3_comfy_test.Scripts.model_schedule import Scheduler,Job


def member(name,**kwargs):
    wd = runtime()
    wd.model_id = name
    return Member(name,wd,**kwargs)


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(dir='temp')
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.image = Image.new('RGB',(20,12),'red')
        self.addCleanup(self.image.close)
        self.options = dict(cache_mode='reuse',cache_dataset_root=str(self.root))

    def run_wd(self,wd,**kwargs):
        return cached_evidence([self.image],wd,options=self.options,**kwargs)['frames'][0]

    def test_single(self):
        wd = runtime()
        original = collect([self.image],wd)
        with SingleWD(wd).scorer() as score:
            row = score([self.image])[0]
        self.assertEqual(model_identity(wd),SingleWD(wd).identity)
        self.assertEqual(normalize(row),normalize(original['frames'][0]['full_image']))
        new = cached_evidence([self.image],Ensemble([Member('A',wd)]))
        self.assertEqual(apply_filters(original)['frames'][0]['merged_tags'],
                         apply_filters(new)['frames'][0]['merged_tags'])
        self.assertTrue(all(torch.equal(t,wd.model.batches[0]) for t in wd.model.batches))

    def test_reduction(self):
        raw = dict(A=normalize(dict(general={'blue eyes':.62},character={},ratings={'safe':.9})),
                   B=normalize(dict(general={'blue_eyes':.18,'hat':.6},character={'blue_eyes':.2},ratings={})))
        for weight,expected in [(1,.4),(0,.62)]:
            wd = Ensemble([member('B',weight=weight),member('A')],
                          dict(general=dict(method='weighted_mean'),ratings=dict(method='selected',member='B')))
            result = reduce_scores(raw,wd.members,wd.policies)
            self.assertEqual(result['general']['blue_eyes'],expected)
            self.assertEqual(result['character'],{'blue_eyes':.2})
            self.assertEqual(result['ratings'],{})
            self.assertEqual(result['general'].get('hat'),.6 if weight else None)
        for weight in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):
                member('A',weight=weight)
        with self.assertRaises(ValueError):
            Ensemble([member('A'),member('A')])
        with self.assertRaises(ValueError):
            self.run_wd(Ensemble([member('A',sources=['typo'])]))

    def test_persistent_reduction_and_failure(self):
        a,b = member('A'),member('B')
        b.runtime.model.fail = True
        with self.assertRaisesRegex(RuntimeError,'inference failed'):
            self.run_wd(Ensemble([a,b]))
        self.options['cache_mode']='reuse_only'
        with self.assertRaisesRegex(ValueError,'reuse_only'):
            self.run_wd(Ensemble([a,b]))
        self.options['cache_mode']='reuse'
        c = member('C')
        first = self.run_wd(Ensemble([a,c]))['full_image']
        self.assertEqual([len(x.runtime.model.batches) for x in (a,b,c)],[1,1,1])
        self.options['cache_mode']='reuse_only'
        wd = Ensemble([member('A',weight=4),member('C')],dict(general=dict(method='weighted_mean')),dict(mode='auto'))
        with patch.object(SingleWD,'scorer',side_effect=AssertionError):
            second = self.run_wd(wd)['full_image']
        self.assertEqual(first['member_scores'],second['member_scores'])
        self.assertNotEqual(first['combination_id'],second['combination_id'])

    def test_nested_and_flat(self):
        for children in (False,True):
            parent = source()
            if children:
                parent['rules']['children']=nested.child_settings(stack('face'),dict(checkpoint='child',device='cpu'),
                                                                 [dict(source(),name='detail')])
            wd = Ensemble([member('A',scope='full'),member('B',scope='regions',sources=['sam_person'])])
            kwargs = dict(detectors=stack('body'),sources=[parent],sam_model=dict(checkpoint='parent',device='cpu'))
            self.options['cache_mode']='reuse'
            calls=[]
            def infer(adapter,images,stage):
                calls.append((stage.stage_id,stage.sam_model))
                return [detect([image],stage)[0] for image in images]
            with patch.object(DetectorAdapters,'__call__',infer):
                frame=self.run_wd(wd,**kwargs)
            self.assertEqual(set(frame['full_image']['member_scores']),{'A'})
            self.assertEqual(set(frame['detectors']['sam_person'][0]['member_scores']),{'B'})
            self.assertFalse(frame['detectors']['body'][0]['member_scores'])
            if children:
                self.assertEqual(frame['detectors']['sam_person/face'][0]['detector_input_bbox'],[0,0,10,12])
                self.assertEqual([s['checkpoint'] for _,s in calls if s],['child'])
            self.options['cache_mode']='reuse_only'
            with patch.object(DetectorAdapters,'__call__',side_effect=AssertionError), \
                    patch.object(SingleWD,'scorer',side_effect=AssertionError):
                replay=self.run_wd(wd,**kwargs)
            self.assertEqual(frame['detectors'],replay['detectors'])
            self.assertFalse(any(e['event']=='start' for e in replay['ensemble']['events']))

    def test_events_and_batches(self):
        paths = [self.root/f'{i}.png' for i in range(4)]
        for i,path in enumerate(paths):
            Image.new('RGB',(20,12),(i,0,0)).save(path)
        a,b = member('A'),member('B')
        wd = Ensemble([a,b],schedule=dict(work_batch=3,full_batch=2,yolo_batch=2,region_batch=3))
        def infer(adapter,images,stage):
            return [detect([image],stage)[0] for image in images]
        with patch.object(DetectorAdapters,'__call__',infer):
            tags,results = tag_folder(dict(root=self.root,paths=paths),wd,dict(low_memory_mode=False),detectors=stack('body'))
        self.assertEqual(len(tags),4)
        events = json.loads(results[0])['ensemble']['events']
        self.assertEqual(max(e['active'] for e in events),1)
        self.assertEqual([e['name'] for e in events if e['event']=='start'],['yolo:body','wd:A','wd:B'])
        self.assertEqual([e['size'] for e in events if e['event']=='batch' and e['kind']=='yolo'],[2,1])
        self.assertEqual([len(t) for t in a.runtime.model.batches],[2,1,3,1,1])
        self.assertEqual(json.loads(results[-1])['ensemble']['events'][0]['size'],1)

    def test_limits_fallback_and_cancellation(self):
        for mode in ('auto','parallel'):
            events=[]
            scheduler=Scheduler(dict(mode=mode,reserve_mb=10,max_concurrent=2),events,lambda:(100,60))
            barrier=Barrier(2,timeout=5)
            jobs=[Job(i,i,20,True,lambda _:barrier.wait()) for i in range(2)]
            scheduler.run(jobs)
            self.assertEqual(max(e['active'] for e in events),2)
            for cost in (0,40):
                jobs[1].memory=cost
                self.assertEqual(len(scheduler.wave(jobs)),1)
            attempts=[]
            def oom(divisor):
                attempts.append(divisor)
                if divisor==1:
                    raise torch.OutOfMemoryError()
            scheduler.run([Job('error',1,0,False,oom)])
            self.assertEqual(attempts,[1,2])
            with self.assertRaises(KeyboardInterrupt):
                scheduler.run([Job('stop',1,0,False,lambda _: (_ for _ in ()).throw(KeyboardInterrupt()))])
            self.assertEqual(scheduler.active,0)

    def test_sam_batch_cleanup(self):
        backend=FakeSAM()
        wd=Ensemble([member('A')],schedule=dict(work_batch=3,sam_batch=2))
        images=torch.stack([torch.full((12,20,3),v) for v in (.1,.2,.3)])
        with patch('wdv3_comfy_test.Scripts.sam3_adapter.SamWorker',fake_worker(backend)):
            result=nodes.WDTagger().tag(images,wd,sam_model=dict(checkpoint='fake',device='cpu'),sources=[source()])
        self.assertEqual(backend.batches,[2,1])
        self.assertTrue(backend.offloaded)
        self.assertEqual(len(result['result'][2]),3)
        events=json.loads(result['result'][1][0])['ensemble']['events']
        self.assertEqual([e['name'] for e in events if e['event']=='loaded'],['sam:sam_person','wd:A'])

    def test_parallel_replay(self):
        previous=None
        for mode,cache in [('sequential','refresh'),('parallel','refresh'),('auto','reuse_only')]:
            wd=Ensemble([Member(n,example_model(n),memory_mb=1) for n in ('A','B')],schedule=dict(mode=mode))
            self.options['cache_mode']=cache
            with patch.object(DetectorAdapters,'__call__',lambda obj,images,stage:detect(images,stage)):
                frame=self.run_wd(wd,detectors=stack('body'))
            events=frame['ensemble']['events']
            if previous:
                self.assertEqual((frame['full_image'],frame['detectors']),previous)
            previous=(frame['full_image'],frame['detectors'])
            if mode=='auto':
                self.assertTrue(any(e['event']=='hit' for e in events))
                self.assertFalse(any(e['event']=='start' for e in events))
            print('PASS',mode,[e['event'] for e in events])

    def test_oom_reduces_batch_and_releases(self):
        from unittest.mock import Mock
        a=member('A')
        a.runtime.release_weights=Mock()
        sizes=[]
        forward=a.runtime.model.forward
        def limited(batch):
            sizes.append(len(batch))
            if len(batch)>1:
                raise torch.OutOfMemoryError()
            return forward(batch)
        wd=Ensemble([a],schedule=dict(full_batch=2))
        with patch.object(a.runtime.model,'forward',limited),Image.new('RGB',(20,12),'blue') as image:
            data=cached_evidence([self.image,image],wd)
        self.assertEqual(sizes,[2,1,1])
        self.assertEqual(a.runtime.release_weights.call_count,2)
        self.assertIn('fallback',[e['event'] for e in data['frames'][0]['ensemble']['events']])
        with patch.object(a.runtime.model,'forward',side_effect=KeyboardInterrupt),self.assertRaises(KeyboardInterrupt):
            self.run_wd(wd)
        self.assertEqual(a.runtime.release_weights.call_count,3)
