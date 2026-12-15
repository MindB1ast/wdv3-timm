"""ComfyUI execution and fixed expectations for 09 WD Ensemble."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from audit.test_child_subtraction_ui import WorkflowCase, PACKAGE
from wdv3_comfy_test import comfy_ui_nodes
from wdv3_comfy_test.comfy_ensemble import Ensemble, Member, example_model


class EnsembleGraph(WorkflowCase):
    def test_api_replay(self):
        import torch
        from wdv3_comfy_test.comfy_ensemble import SingleWD
        from wdv3_comfy_test.comfy_nodes import WDTagger
        classes=PACKAGE.NODE_CLASS_MAPPINGS
        images=torch.ones(1,16,16,3)
        with TemporaryDirectory() as work:
            options=dict(cache_dataset_root=work,cache_mode='reuse')
            def ensemble(mode):
                return Ensemble([Member(n,example_model(n),memory_mb=1) for n in ('A','B')],schedule=dict(mode=mode))
            before=WDTagger().tag(images,ensemble('sequential'),options=options)['result'][0]
            options['cache_mode']='reuse_only'
            with patch.object(SingleWD,'scorer',side_effect=AssertionError):
                evidence=classes['WDV3CollectEvidence'].execute(images,ensemble('parallel'),options=options)[0]
                result=classes['WDV3ApplyFilters'].execute(evidence)[1]
            self.assertEqual(before,result)
            self.assertEqual([e['event'] for e in evidence['frames'][0]['ensemble']['events']],['work','hit','hit'])
            print('PASS reuse_only',before,'2 hits, 0 loads')

    def test_graph(self):
        import execution
        import folder_paths
        import nodes
        prompt,viewers=self.prompt_from_example('comfyui_wdv3_wd_ensemble.json')
        with TemporaryDirectory() as work, patch.dict(nodes.NODE_CLASS_MAPPINGS,PACKAGE.NODE_CLASS_MAPPINGS), \
                patch.object(folder_paths,'temp_directory',work):
            valid=asyncio.run(execution.validate_prompt('ensemble',prompt,None))
            self.assertTrue(valid[0],valid)
            self.assertFalse(valid[3],valid)
            server=SimpleNamespace(client_id=None,send_sync=lambda *args:None)
            executor=execution.PromptExecutor(server,cache_args={'ram':0,'ram_inactive':0})
            executor.execute(prompt,'ensemble',execute_outputs=valid[2])
            self.assertTrue(executor.success,executor.status_messages)
            outputs=executor.history_result['outputs']
            expected=[('sequential',dict(hat=.875,smile=.75)),('parallel',dict(hat=.5625,smile=.4375)),
                      ('auto',dict(hat=.875))]
            for key,(mode,scores) in zip(viewers,expected,strict=True):
                frame=outputs[key]['wdv3_results'][0]['detail']
                self.assertEqual(frame['ensemble']['schedule']['mode'],mode)
                self.assertEqual(set(frame['merged_tags']['general']),set(scores))
                for tag,score in scores.items():
                    self.assertAlmostEqual(frame['merged_tags']['general'][tag],score,places=6)
                self.assertAlmostEqual(frame['full_image']['ratings']['safe'],.875,places=6)
                events=frame['ensemble']['events']
                waves=[e['mode'] for e in events if e['event']=='wave']
                self.assertEqual(waves,['sequential']*2 if mode=='sequential' else ['parallel'])
                self.assertEqual(sorted(e['name'] for e in events if e['event']=='release'),['wd:A','wd:B'])
                self.assertLessEqual(max(e['active'] for e in events),2)
                self.assertEqual(events[-1]['active'],0)
                print('PASS',mode,scores,waves)

    def test_config(self):
        wd=Ensemble([Member('A',example_model('A')),Member('B',example_model('B'),weight=3)],
                    dict(general=dict(method='selected',member='B')),dict(mode='parallel',work_batch=3))
        with TemporaryDirectory() as work, patch.object(comfy_ui_nodes,'preset_directory',return_value=Path(work)):
            comfy_ui_nodes.WDSaveConfig.execute('ensemble',False,wd_model=wd)
            loaded=comfy_ui_nodes.WDLoadConfig.execute('Saved: ensemble')[11]
            self.assertEqual(loaded.config(),wd.config())
            self.assertEqual(loaded.persistent_identity,wd.persistent_identity)
