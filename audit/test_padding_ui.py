"""Exercise the published graphs via Comfy's executor with pinned geometry and pixels."""
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from audit.test_child_subtraction_ui import WorkflowCase
from audit.test_comfy_nodes import PACKAGE, runtime
from wdv3_comfy_test import comfy_processing, comfy_reports, comfy_cascade


class PaddingWorkflows(WorkflowCase):
    def test_yolo(self):
        self.run_graph('yolo', (240,140))

    def test_sam(self):
        self.run_graph('sam', (360,240))

    def test_background_comparison(self):
        self.run_graph('comparison', (300,200))

    def run_graph(self, kind, expected):
        import execution
        import folder_paths
        import nodes
        classes = PACKAGE.NODE_CLASS_MAPPINGS
        filename = ('comfyui_wdv3_sam_background_comparison.json' if kind == 'comparison'
                    else f'comfyui_wdv3_padding_{kind}.json')
        prompt, viewers = self.prompt_from_example(filename)
        if kind == 'comparison':
            rules = [n['inputs'] for n in prompt.values() if n['class_type']=='WDV3RegionRules']
            self.assertTrue(all(not r['remove_from_regions'] for r in rules))
            rules[3]['remove_from_regions'] = 'shirt'
        mask = np.zeros((200,300), bool)
        mask[:10,:10] = mask[-10:,-10:] = True
        original = mask.copy()
        def segment(frames, settings, sources, *args):
            return [dict(size=[300,200], digest=comfy_processing.frame_digest(frames[0]),
                         sources=sources, regions={'person':[dict(mask=mask, bbox=[0,0,300,200], segmentation_score=.9)]})]
        box = SimpleNamespace(xyxy=torch.tensor([[5.,50.,205.,150.]]))
        detector = Mock(return_value=[SimpleNamespace(boxes=[box])])
        detector.to.return_value = detector
        seen = {}
        def score(images):
            for image in images:
                seen[image.size] = image.tobytes()
            return [dict(general={'shirt':.9},character={},ratings={}) for _ in images]

        with TemporaryDirectory() as work, patch.dict(nodes.NODE_CLASS_MAPPINGS,classes), \
                patch.dict(os.environ, YOLO_CONFIG_DIR=work), \
                patch.object(folder_paths,'input_directory',work), patch.object(folder_paths,'temp_directory',work), \
                patch.object(classes['WDV3ModelLoader'],'load',return_value=(runtime(),'fixture')), \
                patch('wdv3_comfy_test.Scripts.model.load_yolo_model',return_value=detector), \
                patch.object(comfy_processing,'segment_frames',side_effect=segment) as segmentation, \
                patch.object(comfy_cascade.RegionTagger,'score_batch',side_effect=score), \
                patch.object(comfy_reports,'preview_report',wraps=comfy_reports.preview_report) as preview:
            with Image.new('RGB',(300,200),'red') as image:
                image.save(Path(work)/'fixture.png')
            valid = asyncio.run(execution.validate_prompt(kind,prompt,None))
            self.assertTrue(valid[0],valid)
            server = SimpleNamespace(client_id=None,send_sync=lambda *args:None)
            executor = execution.PromptExecutor(server,cache_args={'ram':0,'ram_inactive':0})
            executor.execute(prompt,kind,execute_outputs=valid[2])
            self.assertTrue(executor.success,executor.status_messages)
            if kind == 'comparison':
                self.assertEqual(segmentation.call_count,1)
                colors = [(255,255,255),(0,0,0),(128,128,128),(0,0,255)]
                for viewer,rgb in zip(viewers,colors,strict=True):
                    row = executor.history_result['outputs'][viewer]['wdv3_results'][0]
                    region = row['detail']['detectors']['person'][0]
                    self.assertEqual(region['bbox'],[0,0,300,200])
                    self.assertEqual(region['raw_scores']['general']['shirt'],.9)
                    self.assertEqual('shirt' in region['general'],rgb != (0,0,255))
                    with Image.open(Path(work)/row['region_masks']['person:0']['filename']) as saved:
                        np.testing.assert_array_equal(np.array(saved)>0,original)
                    with Image.open(Path(work)/region['wd_input']['filename']) as crop:
                        self.assertEqual(crop.size,expected)
                        self.assertTrue((np.asarray(crop)[original]==(255,0,0)).all())
                        self.assertTrue((np.asarray(crop)[~original]==rgb).all())
                return
            viewer, = viewers
            row = executor.history_result['outputs'][viewer]['wdv3_results'][0]
            region = row['detail']['detectors']['person'][0]
            self.assertEqual(region['view']['target_size'],list(expected))
            with Image.open(Path(work)/region['wd_input']['filename']) as crop:
                self.assertEqual(crop.tobytes(),seen[expected])
                if kind == 'sam':
                    self.assertEqual(crop.getpixel((0,0)),(0,0,255))
                    self.assertEqual(crop.getpixel((180,120)),(0,0,255))
                    self.assertEqual(crop.getpixel((31,21)),(255,0,0))
                    with Image.open(Path(work)/row['region_masks']['person:0']['filename']) as saved:
                        np.testing.assert_array_equal(np.array(saved)>0,original)
                    np.testing.assert_array_equal(mask,original)
                else:
                    self.assertEqual(region['view']['window'],[0,30,240,170])
                    self.assertEqual(crop.getcolors(),[(240*140,(255,0,0))])
            report = preview.call_args.args[0]
            path = Path(comfy_reports.export_report(report,work)['json'])
            record = json.loads(path.read_bytes())['frames'][0]['detectors']['person'][0]
            self.assertNotEqual(record['crop_asset'],record['wd_input_asset'])
            with Image.open(path.parent/record['wd_input_asset']) as exported:
                self.assertEqual(exported.tobytes(),seen[expected])
            incomplete = report.data()
            incomplete['frames'][0].pop('image_png')
            legacy = comfy_reports.Bundle.pack('report',incomplete)
            detail = comfy_reports.preview_report(legacy,work)[0][0]['detail']
            self.assertIn('недоступен',detail['detectors']['person'][0]['wd_input_error'])
