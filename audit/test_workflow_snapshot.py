import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image

from audit.test_comfy_nodes import PACKAGE, runtime

ui = importlib.import_module(PACKAGE.__name__ + '.comfy_ui_nodes')
snapshot = importlib.import_module(PACKAGE.__name__ + '.comfy_workflow_snapshot')
from wdv3_comfy_test.Scripts.configs import DetectorConfig


class SnapshotInputsTests(unittest.TestCase):
    def test_optional_flag_and_current_graph(self):
        node = ui.WDTagFolder
        inputs = node.INPUT_TYPES()
        self.assertFalse(inputs['optional']['save_workflow'][1]['default'])
        self.assertEqual(list(inputs['optional'])[-1], 'save_workflow')
        graph = dict(nodes=[dict(id=1, widgets_values=[.25]), dict(id=2)],
                     links=[[1, 1, 0, 2, 0, 'WDV3_OPTIONS']])
        with patch.object(node, 'hidden', SimpleNamespace(extra_pnginfo={'workflow': graph})), \
                patch.object(ui, 'tag_folder', return_value=([], [])) as tag:
            node.execute({}, None, {}, True, False, 'out', False, 1, save_workflow=True)
            name, text = tag.call_args.kwargs['snapshot']
            self.assertEqual((name, json.loads(text)), ('workflow.json', graph))

    def test_no_metadata_access_for_legacy_or_no_file_output(self):
        class Forbidden:
            @property
            def extra_pnginfo(self):
                raise AssertionError('snapshot not requested')

        node = ui.WDTagFolder
        with patch.object(node, 'hidden', Forbidden()), \
                patch.object(ui, 'tag_folder', return_value=([], [])) as tag:
            node.execute({}, None, {}, True, False, 'out', False, 1)
            self.assertIsNone(tag.call_args.kwargs['snapshot'])
            node.execute({}, None, {}, False, False, 'out', False, 1, save_workflow=True)
            self.assertIsNone(tag.call_args.kwargs['snapshot'])

    def test_api_settings_include_effective_model_rules_and_tree(self):
        nested = importlib.import_module(PACKAGE.__name__ + '.comfy_nested')
        child = DetectorConfig('face', 'face.pt', region_gen_threshold=.25)
        root = DetectorConfig('body', 'body.pt', children=nested.child_settings(([child], {})))
        name, text = snapshot.folder_snapshot({'unrelated': 'not copied'}, runtime(), {'cache_mode': 'reuse_only'},
            detectors=([root], {}), sources=None, sam_model=None,
            postprocessing=[dict(textual_enabled=True)], sam_batch_size=2, save_txt=True, save_json=False)
        data = json.loads(text)
        self.assertEqual(name, 'pipeline-config.json')
        self.assertEqual(data['kind'], 'wdv3_tag_folder_settings')
        self.assertEqual(data['wd_model']['model_id'], 'custom-wd')
        self.assertEqual(data['options']['sam_batch_size'], 2)
        self.assertEqual(data['options']['cache_mode'], 'reuse_only')
        self.assertEqual(data['sources'][1]['parent_stage'], 'body')
        self.assertEqual(data['sources'][1]['detector']['region_gen_threshold'], .25)
        self.assertTrue(data['postprocessing'][0]['textual_enabled'])
        self.assertNotIn('not copied', text)


class SnapshotWriteTests(unittest.TestCase):
    def test_export_two_thresholds_with_same_cache(self):
        model = runtime()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / 'dataset'
            dataset.mkdir()
            paths = [dataset / 'light.png', dataset / 'dark.png']
            for path, color in zip(paths, ('white', 'black'), strict=True):
                with Image.new('RGB', (8, 6), color) as image:
                    image.save(path)
            files = dict(root=dataset, paths=paths)
            ui.tag_folder(files, model, {'cache_mode': 'reuse'})
            objects = dataset / '.wdv3' / 'objects'
            cached = set(objects.iterdir())
            self.assertTrue(cached)
            for value, directory in ((.25, 'face_025'), (.35, 'face_035')):
                out = root / directory
                graph = dict(nodes=[dict(id=2, widgets_values=[value])], links=[])
                item = ('workflow.json', json.dumps(graph))
                options = dict(cache_mode='reuse_only', general_threshold=value)
                with patch.object(model.model, 'forward', side_effect=AssertionError('must use cache')):
                    tags, _ = ui.tag_folder(files, model, options, output_directory=out,
                                            save_txt=True, snapshot=item)
                    saved = out / item[0]
                    self.assertEqual(json.loads(saved.read_bytes()), graph)
                    self.assertEqual(sorted(p.name for p in out.iterdir()),
                                     ['dark.png.txt', 'light.png.txt', 'workflow.json'])
                    self.assertEqual((out / 'light.png.txt').read_text(), tags[0])
                    # Equal JSON with different formatting must not replace the first file.
                    other_encoding = (item[0], json.dumps(graph, indent=2))
                    ui.tag_folder(files, model, options, output_directory=out, save_txt=True,
                                  overwrite=True, snapshot=other_encoding)
                    self.assertEqual(saved.read_text(), item[1])
                    (out / 'light.png.txt').write_text('untouched', encoding='utf-8')
                    for conflict in [('workflow.json', '{"nodes": []}'), ('pipeline-config.json', '{}')]:
                        with self.assertRaisesRegex(FileExistsError, 'workflow.json'):
                            ui.tag_folder(files, model, options, output_directory=out, save_txt=True,
                                          overwrite=True, snapshot=conflict)
                    self.assertEqual((out / 'light.png.txt').read_text(), 'untouched')
            self.assertEqual(set(objects.iterdir()), cached)
            self.assertFalse(list((dataset / '.wdv3').rglob('workflow.json')))

    def test_concurrent_formats_cannot_both_publish(self):
        barrier = Barrier(2)
        with TemporaryDirectory() as temp:
            out = Path(temp)

            def publish(name):
                barrier.wait()
                try:
                    snapshot.publish_folder_snapshot(out, (name, '{}'), set())
                except FileExistsError:
                    return False
                return True

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(publish, snapshot.SNAPSHOT_NAMES))
            self.assertEqual(results.count(True), 1)
            [saved] = list(out.iterdir())
            self.assertEqual(json.loads(saved.read_bytes()), {})
