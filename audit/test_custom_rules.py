import json
import unittest
from copy import deepcopy

from audit.test_cascade_tags import pipeline, tags, fixture, Bundle
from wdv3_comfy_test.Scripts import custom_rules as cr
from wdv3_comfy_test.Scripts.tag_postprocessing import validate_chain, apply_chain


def area(relation, *sources, **options):
    return dict(relation=relation, sources=list(sources), **options)


def rule(action='copy', source='self', target='parent', phase='aggregate', **options):
    return dict(dict(operation='custom_rule', schema_version=1, id='face-rule', phase=phase,
                     anchors=area('regions','face'), source=area(source), target=area(target),
                     tags=dict(category='general', mode='all'), action=action), **options)


def tree():
    def row(uid, parent=None, **scores):
        return dict(region_id=0, region_uid=uid, parent_region_uid=parent, depth=int(bool(parent)),
                    general=scores, character={}, ratings={'safe':.9}, raw_scores={'general':scores.copy()},
                    decisions={'general':{},'character':{}},bbox=[0,0,10,10])
    return dict(image_id='a', full_image=row('full'), detectors={
        'body':[row('a',shirt=.8),row('b',hat=.8)], 'face':[row('x','a',blue_eyes=.9),row('y','b',smile=.8)],
        'other':[row('z')], 'empty':[]})


class Contract(unittest.TestCase):
    def test_roundtrip(self):
        leaf = dict(test='tag_present',area=area('parent'),tag='blue eyes')
        chain = validate_chain([rule(condition={'all':[{'any':[leaf]}, {'not':leaf}]}),rule(id='second')])
        self.assertEqual(chain, validate_chain(json.loads(json.dumps(chain))))
        self.assertEqual([r['id'] for r in chain],['face-rule','second'])
        for field,value in [('schema_version',2),('phase','caption'),('target',None),
                            ('tags',dict(mode='selected', category='both', regex='['))]:
            with self.assertRaisesRegex(ValueError,'face-rule.*'+('target' if field=='phase' else field)):
                validate_chain([rule(**{field:value})])
        with self.assertRaisesRegex(ValueError,'face-rule.*id'):
            validate_chain([rule(),rule()])

    def test_links(self):
        first, second = tree(), tree()
        second['image_id']='b'
        second['detectors']['face'][0]['parent_region_uid']='b'
        for frame,parent in [(first,'a'),(second,'b')]:
            index = cr.Areas(frame)
            self.assertEqual(index.select(area('parent'),'x'),[parent])
            self.assertEqual(index.select(area('self'),'x'),['x'])
            self.assertEqual(index.select(area('full'),'x'),['full'])
            self.assertEqual(index.select(area('descendants','face',depth=1),'b'),
                             ['y'] if parent=='a' else ['x','y'])
            self.assertFalse(index.select(area('children'),'z'))
            with self.assertRaises(cr.MissingParent):
                index.select(area('parent'),'z')

    def test_conditions(self):
        index = cr.Areas(tree())
        def check(anchor,test,**kw):
            c = cr.validate(rule(condition=dict(test=test,area=area('children'),quantifier='all',**kw)))['condition']
            return cr.matches(c,index,anchor,lambda uid,_: index.records[uid],'general','blue_eyes','test')
        self.assertTrue(check('a','tag_present',tag='blue eyes'))
        self.assertTrue(check('b','tag_absent'))
        self.assertTrue(check('a','score_above',score=.89))
        self.assertFalse(check('a','score_above',score=.9))
        self.assertFalse(check('z','tag_absent'))
        self.assertFalse(check('z','regions_exist'))
        self.assertTrue(check('b','regions_exist'))
        matcher = cr.TagMatcher('smile','.*_eyes')
        self.assertIn('smile',matcher)
        self.assertIn('blue_eyes',matcher)
        self.assertNotIn('blue_eyes_extra',matcher)


class Integration(unittest.TestCase):
    def test_interleaved_local_operations(self):
        from wdv3_comfy_test.Scripts.rule_example import example
        base=pipeline.filter_tag_sets(example())
        add=rule('add_literal','literal','self','local',score=.8,
                 tags=dict(mode='selected',category='general',literal='special'))
        remove=dict(operation='conditional_remove',scope='regions',sources=['face'],
                    rules=[dict(id='drop',all_of=['special'],remove=['smile'])])
        for chain,expected in [([add,remove],False),([remove,add],True)]:
            local=apply_chain(base,chain)
            self.assertEqual(local,apply_chain(local,chain))
            face=local['frames'][0]['detectors']['face'][0]
            self.assertEqual('smile' in face['own_snapshot']['general'],expected)

    def test_basic_edge_cases(self):
        from wdv3_comfy_test.Scripts.tag_recipes import copy_field
        from wdv3_comfy_test.Scripts.rule_example import example
        for field,values in [
                ('full_image_only_tags',dict(full_image_only_tags=None)),
                ('full_image_only_tags',dict(full_image_only_tags=[])),
                ('allowed_tags',dict(allowed_tags=[])),
                ('add_to_regions',dict(add_tags_to_region={'smile':.95},remove_tags_from_region=['smile'])),
                ('only_from_source',dict(only_from_source=['shirt'],allowed_tags=['smile'])),
                ('remove_from_full',dict(remove_tags_from_full=['scene']))]:
            neutral,copy=copy_field(values,field,'demo')
            self.assertFalse(copy['enabled'])
            copy['enabled']=True
            results=[]
            for settings in (values,dict(neutral,custom_rules=[copy])):
                data=example(settings).data()
                frame=data['frames'][0]
                if field=='remove_from_full':
                    frame['detectors']['face']=[]
                    frame['detectors']['eyes']=[]
                else:
                    frame['detectors']['face'][0]['general']['1girl']=.9
                result=pipeline.apply_filters(Bundle.pack('evidence',data))['frames'][0]
                results.append((result['merged_tags'],result['detectors']['face']))
            self.assertEqual(*results)
            if field=='remove_from_full':
                self.assertIn('scene',results[0][0]['general'])

    def test_nested_cache_and_overrides(self):
        from audit.test_nested_detectors import stack, nested, detect, cascade, runtime, config
        from unittest.mock import patch
        from PIL import Image
        from wdv3_comfy_test.Scripts.configs import DetectorConfig
        wd=runtime()
        original=stack('body',nested.child_settings(stack('face')))
        r=rule('add_literal','literal','parent',score=.77,tags=dict(category='general',mode='selected',literal='special'))
        face=DetectorConfig('face','face.pt',custom_rules=[r])
        changed=stack('body',nested.child_settings(([face],{})))
        restored=config.config_values(json.loads(json.dumps(config.config_data(detectors=changed))))[1]
        with patch.object(cascade,'DetectorAdapters',return_value=detect),Image.new('RGB',(20,12),'white') as image:
            data=pipeline.collect([image],wd,detectors=original)
            reused=pipeline.collect([image],wd,detectors=restored,options={'cache_mode':'reuse_only'})
            self.assertEqual(reused['frames'][0]['detectors'],data['frames'][0]['detectors'])
            for value,configs in [(data,changed[0]),(reused,None)]:
                frame=pipeline.apply_filters(value,configs=configs)['frames'][0]
                self.assertEqual(frame['detectors']['body'][0]['aggregate']['general']['special'],.77)
            changed[0][0].confidence=.98
            with self.assertRaisesRegex(ValueError,'changed'):
                pipeline.apply_filters(data,configs=changed[0])

    def test_sam_and_yolo(self):
        from wdv3_comfy_test.Scripts.rule_example import example
        results=[]
        for kind in ('sam','yolo'):
            data=example(dict(custom_rules=[rule()])).data()
            frame=data['frames'][0]
            stage=frame['cascade']['plan']['stages'][1]
            if kind=='sam':
                settings=stage.pop('detector')
                stage.update(kind=kind,sam_source=dict(prompt='face',rules=dict(custom_rules=settings['custom_rules'])),
                             sam_model={'device':'cpu'})
                frame['source_settings'][1]['model_path']='sam3'
            results.append(pipeline.apply_filters(Bundle.pack('evidence',data))['frames'][0]['merged_tags'])
        self.assertEqual(*results)

    def test_image_folder_and_replay(self):
        from contextlib import ExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from PIL import Image
        import torch
        from audit.run_region_filter_regressions import forbid_inference
        from audit.test_child_subtraction import demo_evidence
        from wdv3_comfy_test import comfy_processing,comfy_nodes,comfy_automatic_cache
        from wdv3_comfy_test.Scripts import model
        raw=demo_evidence()
        chain=[rule(anchors=area('regions','person/face'))]
        options=dict(custom_rules=chain)
        with ExitStack() as guard,TemporaryDirectory() as work:
            forbid_inference(guard,pipeline,model)
            guard.enter_context(patch.object(comfy_automatic_cache,'cached_evidence',return_value=raw))
            root=Path(work)
            image=root/'frame.png'
            Image.new('RGB',(20,12)).save(image)
            batch=comfy_nodes.WDTagger().tag(torch.zeros(1,12,20,3),None,options=options)['result']
            folder=comfy_processing.tag_folder(dict(root=root,paths=[image]),None,options)
            local=apply_chain(pipeline.filter_tag_sets(raw),chain)
            self.assertEqual(local['frames'][0]['pending_rules'],['face-rule'])
            expected=pipeline.merge_tag_sets(local)['frames'][0]
            for output in (batch,folder):
                actual=json.loads(output[1][0])
                self.assertEqual(actual['detectors'],expected['detectors'])
                self.assertEqual(actual['merged_tags'],expected['merged_tags'])
                self.assertEqual(output[0][0],pipeline.formatted_text(expected))


class Operations(unittest.TestCase):
    def execute(self,frame,*chain):
        data = Bundle.pack('tag_sets',dict(frames=[frame],model={},postprocessing=[]))
        return apply_chain(data,list(chain))['frames'][0]

    def test_sets(self):
        for action in ['union','copy','intersect','subtract','replace_selected']:
            for left in (True,False):
                for right in (True,False):
                    frame = tree()
                    body = frame['detectors']['body'][0]
                    face = frame['detectors']['face'][0]
                    if left:
                        body['general']['blue_eyes']=.5
                    if not right:
                        face['general'].clear()
                    body['character']['alice']=.9
                    result = self.execute(frame,rule(action,phase='local',
                        tags=dict(mode='selected',category='general',regex='.*_eyes')))
                    actual = result['detectors']['body'][0]
                    expected = dict(union=left or right,copy=left or right,subtract=left and not right,
                                    intersect=left and right,replace_selected=right)[action]
                    self.assertEqual('blue_eyes' in actual['general'],expected)
                    self.assertEqual(actual['general']['shirt'],.8)
                    for key in ('bbox','raw_scores','ratings','character'):
                        self.assertEqual(actual[key],body[key])

    def test_literal_empty_and_all(self):
        for mode,literal,expected in [('selected','',True),('selected','blue eyes',False),('all','blue eyes',False)]:
            result = self.execute(tree(),rule('subtract','literal','self','local',
                tags=dict(mode=mode,category='general',literal=literal)))
            self.assertEqual('blue_eyes' in result['detectors']['face'][0]['general'],expected)
        frame = self.execute(tree(),rule('intersect','children','self','local'))
        self.assertEqual(frame['detectors']['face'][0]['general'],{})

    def test_move_and_limits(self):
        for blocked in (True,False):
            frame = tree()
            frame['settings']=dict(sources=[dict(name='body',model_path='test',
                remove_tags_from_region=['blue_eyes'] if blocked else [])])
            result = self.execute(frame,rule('move',phase='local'))
            self.assertEqual('blue_eyes' in result['detectors']['face'][0]['general'],blocked)
            self.assertEqual('blue_eyes' in result['detectors']['body'][0]['general'],not blocked)
        manual=rule('add_literal','literal','self','local',score=.5,
                    tags=dict(mode='selected',category='character',literal='alice'))
        result=self.execute(tree(),manual)
        self.assertEqual(result['detectors']['face'][0]['provenance']['alice']['assigned_score'],.5)
        result=self.execute(tree(),manual,rule('threshold','self','self','local',id='limit',score=.5,
            tags=dict(mode='all',category='character')))
        self.assertFalse(result['detectors']['face'][0]['character'])
        frame=tree()
        frame['detectors']['face'][0]['general']['blue_eyes']=None
        with self.assertRaisesRegex(ValueError,'capabilities'):
            self.execute(frame,rule('threshold','self','self','local',score=.1))

    def test_ties_and_policy(self):
        for policy,expected in [('max',.95),('keep_target',.95),('take_source',.8)]:
            frame=tree()
            frame['detectors']['body'][0]['general']['smile']=.95
            for face in frame['detectors']['face']:
                face['parent_region_uid']='a'
                face['general']={'smile':.8}
            one=rule(phase='local',score_policy=policy)
            first=self.execute(frame,one)['detectors']['body'][0]
            frame['detectors']['face'].reverse()
            self.assertEqual(first,self.execute(frame,one)['detectors']['body'][0])
            self.assertEqual(first['general']['smile'],expected)
            self.assertEqual(len(first['origin_candidates']['general']['smile']),3)

    def test_cascade(self):
        base=pipeline.filter_tag_sets(fixture())
        chain=[rule(),rule('subtract','literal','self',id='remove',anchors=area('regions','body'),
                           tags=dict(mode='selected',category='general',literal='skirt'))]
        local=apply_chain(base,chain)
        self.assertEqual(local,apply_chain(local,chain))
        routed=tags.route_cascade_tags(local)
        self.assertEqual(routed,tags.route_cascade_tags(routed))
        result=pipeline.merge_tag_sets(routed)['frames'][0]
        body=result['detectors']['body'][0]
        self.assertIn('skirt',body['own_snapshot']['general'])
        self.assertNotIn('skirt',body['aggregate']['general'])
        self.assertEqual(len(body['aggregate']['origin_candidates']['general']['blue_eyes']),1)
        self.assertEqual(result['merged_tags']['provenance']['blue_eyes']['origin_source'],'eyes')
        self.assertEqual(len(result['merged_tags']['provenance']['blue_eyes']['path']),3)

    def test_contributions(self):
        data=fixture().data()
        for name in ('face','body'):
            data['frames'][0]['detectors'][name][0]['general']['pigeon-toed']=.8
        for stage in data['frames'][0]['cascade']['plan']['stages']:
            stage['tag_route']='separate'
        base=pipeline.filter_tag_sets(Bundle.pack('evidence',data))
        for phase,target,own,merged in [('caption','contribution',True,True),('local','self',False,True),
                                       ('caption','caption',True,False)]:
            op=rule('subtract','literal',target,phase,condition=dict(test='tag_absent',area=area('full')),
                    tags=dict(mode='selected',category='general',literal='pigeon-toed'))
            result=pipeline.merge_tag_sets(apply_chain(base,[op]))['frames'][0]
            self.assertEqual('pigeon-toed' in result['detectors']['face'][0]['general'],own)
            self.assertEqual('pigeon-toed' in result['merged_tags']['general'],merged)
            if merged:
                self.assertEqual(result['merged_tags']['provenance']['pigeon-toed']['origin_source'],'body')

    def test_sibling_removal(self):
        data=fixture().data()
        frame=data['frames'][0]
        stage=next(s for s in frame['cascade']['plan']['stages'] if s['stage_id']=='eyes')
        stage['parent_stage']='body'
        stage['tag_route']='separate'
        eye=frame['detectors']['eyes'][0]
        from wdv3_comfy_test.Scripts.cascade_geometry import region_uid
        parent=frame['detectors']['body'][0]['region_uid']
        eye.update(parent_region_uid=parent, depth=2,
                   region_uid=region_uid(frame['image_id'],'eyes',parent,eye['local_detection_index']),
                   general={'black_skirt':.85})
        op=rule('subtract',anchors=area('regions','eyes'))
        base=pipeline.filter_tag_sets(Bundle.pack('evidence',data))
        custom=tags.route_cascade_tags(apply_chain(base,[op]))
        stage['tag_route']='subtract_from_parent'
        native=tags.route_cascade_tags(pipeline.filter_tag_sets(Bundle.pack('evidence',data)))
        def result(bundle):
            return bundle['frames'][0]['detectors']['body'][0]['aggregate']['general']
        self.assertEqual(result(custom),result(native))
        self.assertNotIn('black_skirt',result(custom))

    def test_snapshot_and_order(self):
        base=pipeline.filter_tag_sets(fixture())
        for reading,expected in [('own',False),('aggregate',True)]:
            op=rule('add_literal','literal','self',score=.8,id='confirmed',
                    anchors=area('regions','body'),tags=dict(mode='selected',category='general',literal='confirmed'),
                    condition=dict(test='tag_present',tag='black_skirt',area=area('self',reading_set=reading)))
            frame=tags.route_cascade_tags(apply_chain(base,[op]))['frames'][0]
            self.assertEqual('confirmed' in frame['detectors']['body'][0]['aggregate']['general'],expected)
        saved=base.to_json()
        with self.assertRaisesRegex(ValueError,'sources'):
            apply_chain(base,[rule(),rule(id='bad',anchors=area('regions','typo'))])
        self.assertEqual(base.to_json(),saved)
        add=rule('add_literal','literal','parent',score=.8,id='restored',
                 tags=dict(mode='selected',category='general',literal='shirt'))
        remove=rule('subtract','literal','parent',tags=add['tags'])
        for chain,expected in [([add,remove],False),([remove,add],True)]:
            row=self.execute(tree(),*[dict(r,phase='local') for r in chain])
            self.assertEqual('shirt' in row['detectors']['body'][0]['general'],expected)

    def test_parent_skip_and_forwarded_contribution(self):
        frame=self.execute(tree(),rule(phase='local',anchors=area('regions','other')))
        self.assertEqual(frame['rule_history'][0]['reason'],'missing_parent')
        base=pipeline.filter_tag_sets(fixture())
        restrict=rule('subtract','self','contribution','caption',
                      tags=dict(category='general',mode='selected',literal='black_skirt'))
        result=pipeline.merge_tag_sets(apply_chain(base,[restrict]))['frames'][0]
        self.assertNotIn('black_skirt',result['merged_tags']['general'])
        self.assertIn('black_skirt',result['detectors']['face'][0]['general'])
        self.assertIn('black_skirt',result['detectors']['body'][0]['aggregate']['general'])
