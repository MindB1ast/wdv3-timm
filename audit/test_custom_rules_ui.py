"""Validate shipped graphs with ComfyUI's API and assert every branch without models."""
import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from audit.test_child_subtraction_ui import WorkflowCase, PACKAGE, ROOT
from audit.run_region_filter_regressions import forbid_inference
from wdv3_comfy_test import comfy_evidence as pipeline, comfy_export, comfy_ui_nodes
from wdv3_comfy_test.Scripts import model
from wdv3_comfy_test.Scripts.cascade import region_uid
from wdv3_comfy_test.Scripts.tag_postprocessing import validate_chain

MANIFEST=json.loads((ROOT/'audit/fixtures/tag_rules.json').read_bytes())


def by_uid(frame):
    return {row['region_uid']:row for rows in frame['detectors'].values() for row in rows}


def signature(frame):
    return (frame['merged_tags'],{uid:(r['general'],r['character'],r['aggregate']['general'],
            r['aggregate']['character']) for uid,r in by_uid(frame).items()})


class RuleGraphs(WorkflowCase):
    def test_composed_conditions(self):
        nodes=PACKAGE.NODE_CLASS_MAPPINGS
        condition=nodes['WDV3TagRuleCondition'].execute
        def cond(test,**links):
            return condition(test,'self','','own','any','smile',.5,**links)[0]
        both=cond('all',left=cond('tag_present'),right=cond('not',left=cond('tag_absent')))
        make=nodes['WDV3CustomTagRule'].execute
        first=make(rule_id='first',anchor_sources='face',literal='pigeon-toed',condition=both)[0]
        chain=make(rule_id='second',previous_rules=first,anchor_sources='face',literal='smile')[0]
        self.assertEqual([r['id'] for r in chain],['first','second'])
        raw=nodes['WDV3TagRuleExample'].execute()[0]
        local=nodes['WDV3ApplyTagRules'].execute(pipeline.filter_tag_sets(raw),chain)[0]
        self.assertEqual(local['frames'][0]['detectors']['face'][0]['general'],{'blue_eyes':.9})
        bad=make(rule_id='typo',anchor_sources='absent')[0]
        with self.assertRaisesRegex(ValueError,'typo.*sources'):
            nodes['WDV3ApplyTagRules'].execute(local,bad)
        self.assertEqual(list(nodes['WDV3LoadConfig'].RETURN_NAMES[3:5]),['sam_model','postprocessing'])

    def execute_graph(self,slug):
        import execution
        import folder_paths
        import nodes
        prompt,viewers=self.prompt_from_example(f'comfyui_wdv3_{slug}.json')
        self.assertLessEqual(set(MANIFEST['workflows'][slug]),{n['class_type'] for n in prompt.values()})
        with ExitStack() as stack:
            work=Path(stack.enter_context(TemporaryDirectory()))
            stack.enter_context(patch.dict(nodes.NODE_CLASS_MAPPINGS,PACKAGE.NODE_CLASS_MAPPINGS))
            stack.enter_context(patch.object(folder_paths,'temp_directory',str(work)))
            stack.enter_context(patch.object(comfy_ui_nodes,'preset_directory',return_value=work))
            forbid_inference(stack,pipeline,model)
            valid=asyncio.run(execution.validate_prompt(slug,prompt,None))
            self.assertTrue(valid[0],valid)
            self.assertFalse(valid[3],valid[3])
            server=SimpleNamespace(client_id=None,send_sync=lambda *args:None)
            executor=execution.PromptExecutor(server,cache_args={'ram':0,'ram_inactive':0})
            executor.execute(prompt,slug,execute_outputs=valid[2])
            self.assertTrue(executor.success,executor.status_messages)
            if slug=='tag_rule_preset':
                saved=json.loads((work/'face_copy_demo.json').read_bytes())
                reference=json.loads((ROOT/'configs/custom_rule_demo.json').read_bytes())
                loaded=comfy_ui_nodes.WDLoadConfig.execute('Saved: face_copy_demo')[4]
                self.assertEqual(loaded,saved['postprocessing'])
                self.assertEqual(loaded[0]['id'],reference['postprocessing'][0]['id'])
                self.assertEqual(validate_chain(loaded),loaded)
            return [executor.history_result['outputs'][key]['wdv3_results'][0]['detail'] for key in viewers]

    def test_actions(self):
        for (action,expected),frame in zip(MANIFEST['actions'].items(),self.execute_graph('custom_tag_rules'),strict=True):
            with self.subTest(action=action):
                self.assertEqual(frame['image_id'],MANIFEST['image_id'])
                regions=by_uid(frame)
                compact=comfy_export.compact_region_result(frame,include_caption=True,include_aggregate=True,include_history=True)
                exported={r['region_uid']:r for r in compact['regions']}
                self.assertEqual(compact['rule_history'],frame['rule_history'])
                for i,names in enumerate(expected):
                    uid=region_uid(frame['image_id'],'body',None,i)
                    row=regions[uid]
                    self.assertEqual(sorted(row['general']),[['blue_eyes','shirt'],['hat']][i])
                    self.assertEqual(sorted(row['aggregate']['general']),names)
                    self.assertEqual(sorted(exported[uid]['aggregate']['general']),[t.replace('_',' ') for t in names])
                    face=regions[region_uid(frame['image_id'],'face',uid,0)]
                    self.assertEqual(('blue_eyes' if not i else 'red_eyes') in face['aggregate']['general'],action!='move')
                text=MANIFEST['caption']
                if action=='copy':
                    text=text.replace('pigeon-toed, ','')
                if action=='intersect':
                    text=text.replace('hat, ','').replace('shirt, ','')
                if action=='add_literal':
                    text=text.replace('hat, ','hat, marker, ')
                self.assertEqual(compact['caption'],text)
                self.assertEqual(frame['merged_tags']['provenance']['blue_eyes']['origin_source'],'eyes')
                print('PASS',action)

    def test_basic(self):
        baseline,*pairs=self.execute_graph('basic_rule_copies')
        self.assertEqual(pipeline.formatted_text(baseline),MANIFEST['caption'])
        self.assertEqual(len(pairs),2*len(MANIFEST['basic']))
        for i,(name,(target,tag,expected)) in enumerate(MANIFEST['basic'].items()):
            with self.subTest(field=name):
                original,copy=pairs[i*2:i*2+2]
                self.assertEqual(signature(original),signature(copy))
                self.assertEqual(copy['rule_history'][0]['reason'],name)
                for frame,accepted in [(baseline,not expected),(copy,expected)]:
                    row=frame['merged_tags'] if target=='caption' else frame['detectors'][target][0]
                    self.assertEqual(tag in row['general'] or tag in row['character'],accepted)
                print('PASS',name)

    def test_preset(self):
        loaded,attached=self.execute_graph('tag_rule_preset')
        self.assertEqual(signature(loaded),signature(attached))
        self.assertEqual(loaded['detectors']['body'][1]['aggregate']['general'],{'hat':.8,'red_eyes':.9})
        print('PASS preset')
