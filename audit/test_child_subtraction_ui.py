"""Execute the shipped three-branch workflow with fixed detection boxes and WD scores."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from audit.test_comfy_nodes import PACKAGE, ROOT, runtime
from wdv3_comfy_test import comfy_cascade


class WorkflowCase(unittest.TestCase):
    def prompt_from_example(self, filename):
        graph = json.loads((ROOT / 'examples' / filename).read_bytes())
        links = {link[0]: link for link in graph['links']}
        classes = PACKAGE.NODE_CLASS_MAPPINGS
        prompt = {}
        viewers = []
        for node in graph['nodes']:
            kind = node['type']
            key = str(node['id'])
            if kind == 'LoadImage':
                inputs = {'image': 'fixture.png'}
            else:
                sockets = {slot['name'] for slot in node['inputs']}
                if kind in ('WDV3ResultSaveSettings','WDV3SaveRegionResults'):
                    sockets.add('coordinate_profiles')
                if kind=='WDV3SaveConfig':
                    sockets.add('wd_model')
                if kind=='WDV3RegionRules':
                    sockets.add('custom_rules')  # Optional port absent on legacy graphs.
                schema = classes[kind].INPUT_TYPES()
                widgets = [name for group in ('required', 'optional')
                           for name in schema.get(group, {}) if name not in sockets]
                values = list(node['widgets_values'])
                if kind == 'WDV3RegionRules' and len(values) < len(widgets):
                    self.assertEqual(widgets[len(values):], ['wd_view_enabled','padding_unit','padding_value','background_color'])
                    widgets = widgets[:len(values)]
                if kind == 'WDV3Options' and len(values) < len(widgets):
                    self.assertEqual(widgets[len(values):], ['schedule','reserve_mib','tree_limit_mib','poll_seconds'])
                    values += ['frame', 768, 4608, 0.25]
                inputs = dict(zip(widgets, values, strict=True))
                for index, slot in enumerate(node['inputs']):
                    if slot['link'] is not None:
                        _, src, out, dst, inp, dtype = links[slot['link']]
                        self.assertEqual((dst, inp, dtype), (node['id'], index, slot['type']))
                        inputs[slot['name']] = [str(src), out]
                if kind in ('WDV3Preview', 'WDV3Inspect'):
                    viewers.append(key)
            prompt[key] = dict(class_type=kind, inputs=inputs)
        return prompt, viewers


class ChildWorkflowTests(WorkflowCase):
    def test_three_viewers(self):
        import execution
        import folder_paths
        import nodes
        classes = PACKAGE.NODE_CLASS_MAPPINGS
        prompt, viewers = self.prompt_from_example('comfyui_wdv3_child_subtraction.json')

        def detect(images, stage):
            box = [0, 0, 10, 12] if not stage.parent_stage else [1, 1, 5, 5]
            return [[dict(bbox=box, confidence=.9)] for _ in images]

        own = {'shirt': .9, 'blue_eyes': .8, 'open_mouth': .7}
        face = {'blue_eyes': .95, 'open_mouth': .85, 'smile': .75}
        def score(images):
            return [dict(general={10: own, 4: face, 20: {'scene': .9}}[image.width],
                         character={}, ratings={}) for image in images]

        with TemporaryDirectory() as work, patch.dict(nodes.NODE_CLASS_MAPPINGS, classes), \
                patch.object(folder_paths, 'input_directory', work), \
                patch.object(folder_paths, 'temp_directory', work), \
                patch.object(classes['WDV3ModelLoader'], 'load', return_value=(runtime(), 'fixture')), \
                patch.object(comfy_cascade, 'DetectorAdapters', return_value=detect), \
                patch.object(comfy_cascade.RegionTagger, 'score_batch', side_effect=score):
            with Image.new('RGB', (20, 12), 'white') as image:
                image.save(Path(work) / 'fixture.png')
            valid = asyncio.run(execution.validate_prompt('subtraction', prompt, None))
            self.assertTrue(valid[0], valid)
            server = SimpleNamespace(client_id=None, send_sync=lambda *args: None)
            executor = execution.PromptExecutor(server, cache_args={'ram': 0, 'ram_inactive': 0})
            executor.execute(prompt, 'subtraction', execute_outputs=valid[2])
            self.assertTrue(executor.success, executor.status_messages)
            for key, expected in zip(viewers, (own, {**own, **face}, {'shirt': .9}), strict=True):
                frame = executor.history_result['outputs'][key]['wdv3_results'][0]['detail']
                parent = frame['detectors']['person'][0]
                child = frame['detectors']['person/face'][0]
                self.assertEqual(parent['general'], own)
                self.assertEqual(parent['aggregate']['general'], expected)
                self.assertEqual(child['aggregate']['general'], face)
                self.assertEqual(child['parent_region_uid'], parent['region_uid'])
