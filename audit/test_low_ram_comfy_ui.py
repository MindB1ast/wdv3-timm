"""ComfyUI schema/preset/node integration tests for staged_cpu Tag Folder."""

import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]


def setup_comfy_api():
    try:
        from comfy_api.latest import io  # noqa: F401
        return True
    except Exception:
        pass
    candidates = []
    if os.environ.get('COMFY_ROOT'):
        candidates.append(Path(os.environ['COMFY_ROOT']))
    local = os.environ.get('LOCALAPPDATA')
    if local:
        base = Path(local) / 'Comfy-Desktop' / 'ComfyUI-Installs'
        if base.is_dir():
            candidates.extend(sorted(base.glob('*/ComfyUI')))
    for candidate in candidates:
        if not (candidate / 'comfy_api').is_dir():
            continue
        sys.path.insert(0, str(candidate))
        saved_argv = sys.argv
        sys.argv = sys.argv[:1]
        try:
            import comfy.cli_args
            comfy.cli_args.args.cpu = True
            from comfy_api.latest import io  # noqa: F401
            return True
        except Exception:
            sys.argv = saved_argv
            if str(candidate) in sys.path:
                sys.path.remove(str(candidate))
            for name in list(sys.modules):
                if name == 'comfy' or name == 'comfy_api' or name.startswith(('comfy.', 'comfy_api.')):
                    sys.modules.pop(name, None)
    return False


HAS_COMFY_API = setup_comfy_api()
if HAS_COMFY_API:
    spec = importlib.util.spec_from_file_location(
        'wdv3_comfy_test', ROOT / '__init__.py',
        submodule_search_locations=[str(ROOT)])
    PACKAGE = importlib.util.module_from_spec(spec)
    sys.modules['wdv3_comfy_test'] = PACKAGE
    spec.loader.exec_module(PACKAGE)
    ui = sys.modules['wdv3_comfy_test.comfy_ui_nodes']
    processing = sys.modules['wdv3_comfy_test.comfy_processing']
    staged = importlib.import_module('wdv3_comfy_test.comfy_staged_folder')
    preflight = sys.modules['wdv3_comfy_test.comfy_preflight']
    comfy_nodes = sys.modules['wdv3_comfy_test.comfy_nodes']
    LabelData = sys.modules['wdv3_comfy_test.Scripts.wdv3_timm'].LabelData
else:
    LabelData = None


class Fake:
    pass


OLD_OPTIONS = [
    'general_threshold', 'character_threshold', 'image_batch_size', 'region_batch_size',
    'replace_underscores', 'escape_parentheses', 'remove_tags', 'prefix_tags', 'suffix_tags',
    'remove_tags_regex', 'tag_separator', 'sam_batch_size', 'cache_mode',
    'cache_dataset_root', 'cache_refresh', 'low_memory_mode',
]
NEW_OPTIONS = ['schedule', 'reserve_mib', 'tree_limit_mib', 'poll_seconds']


@unittest.skipUnless(HAS_COMFY_API, 'ComfyUI API is not available')
class ComfyUiStagedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.dataset = self.root / 'frames'
        self.dataset.mkdir()
        self.paths = []
        for index, color in enumerate(('white', 'black', 'red')):
            path = self.dataset / f'frame-{index}.png'
            with Image.new('RGB', (8, 6), color) as image:
                image.save(path)
            self.paths.append(path)
        self.files = dict(root=self.dataset, paths=list(self.paths))
        labels = LabelData(['light_tag', 'dark_tag', 'hero_(series)'], [], [0, 1], [2])
        transform = lambda image: None
        transform.profile = SimpleNamespace(
            metadata=lambda: {'fixture': 'rgb-resize4x4-v1'})
        wd_dir = self.root / 'wd'
        wd_dir.mkdir()
        (wd_dir / 'model.safetensors').write_bytes(b'fixture WD weights')
        (wd_dir / 'config.json').write_text('{}', encoding='utf-8')
        (wd_dir / 'selected_tags.csv').write_text(
            'name,category\nlight_tag,0\ndark_tag,0\nhero_(series),4\n', encoding='utf-8')
        self.deferred = comfy_nodes.DeferredWDRuntime(
            labels, transform, torch.device('cpu'), 'fixture-wd', wd_dir, None)

    def hooks(self):
        def wd(images):
            return [{'general': {'light_tag': .9, 'dark_tag': .1},
                     'character': {}, 'ratings': {'safe': .9}} for _ in images]
        return {'wd': wd, 'yolo': lambda image, source: {'regions': []},
                'sam': lambda image, source: {'regions': []},
                'interrupt': lambda: None}

    def output(self):
        return self.root / 'out'

    def options_bundle(self, **overrides):
        values = dict(general_threshold=.35, character_threshold=.75, image_batch_size=2,
                      region_batch_size=8, replace_underscores=True, escape_parentheses=True,
                      remove_tags='', prefix_tags='', suffix_tags='', remove_tags_regex='',
                      tag_separator=', ', sam_batch_size=1, cache_mode='reuse',
                      cache_dataset_root='', cache_refresh='', low_memory_mode=True,
                      schedule='staged_cpu', reserve_mib=128, tree_limit_mib=1024,
                      poll_seconds=0.1)
        values.update(overrides)
        return ui.WDTaggingOptions.execute(**values).result[0]

    def test_settings_schema_keeps_old_positions_and_appends_new_fields(self):
        schema = ui.WDTaggingOptions.INPUT_TYPES()
        ordered = list(schema['required']) + list(schema['optional'])
        self.assertEqual(ordered, OLD_OPTIONS + NEW_OPTIONS)
        schedule = schema['optional']['schedule']
        self.assertEqual(schedule[0], 'COMBO')
        self.assertEqual(schedule[1]['options'], ['frame', 'staged_cpu'])
        self.assertEqual(schedule[1]['default'], 'frame')
        self.assertEqual(schema['optional']['reserve_mib'][1]['default'], 768)
        self.assertEqual(schema['optional']['tree_limit_mib'][1]['default'], 4608)
        self.assertEqual(schema['optional']['poll_seconds'][1]['default'], 0.25)
        for field in ('reserve_mib', 'tree_limit_mib', 'poll_seconds', 'schedule'):
            tooltip = schema['optional'][field][1]['tooltip']
            self.assertIn('staged_cpu', tooltip)
            self.assertIn('VRAM', tooltip)
        self.assertIn('low_memory_mode', schedule[1]['tooltip'])
        # Existing unchanged workflow keeps its 16 widget values and gets new defaults.
        graph = json.loads((ROOT / 'examples' / 'comfyui_wdv3_folder.json').read_text(encoding='utf-8'))
        node = next(n for n in graph['nodes'] if n['type'] == 'WDV3Options')
        values = node['widgets_values']
        self.assertEqual(len(values), 16)
        mapped = dict(zip(OLD_OPTIONS, values, strict=True))
        self.assertEqual(mapped['cache_mode'], 'reuse')
        self.assertEqual(mapped['low_memory_mode'], True)
        self.assertEqual(mapped['general_threshold'], .35)
        # Tag Folder schema positions are untouched; save_workflow stays last.
        folder_optional = list(ui.WDTagFolder.INPUT_TYPES()['optional'])
        self.assertEqual(folder_optional[-1], 'save_workflow')

    def test_preset_roundtrip_preflight_and_incompatible_settings(self):
        options = self.options_bundle()
        data = options.data()
        self.assertEqual(data['schedule'], 'staged_cpu')
        self.assertEqual((data['reserve_mib'], data['tree_limit_mib'], data['poll_seconds']),
                         (128, 1024, 0.1))
        with tempfile.TemporaryDirectory(dir='temp') as work:
            work = Path(work)
            with patch.object(ui, 'preset_directory', return_value=work):
                path = ui.WDSaveConfig.execute('staged', True, options=options).result[0]
            saved = json.loads(Path(path).read_text(encoding='utf-8'))
            self.assertEqual(saved['options']['schedule'], 'staged_cpu')
            self.assertEqual(saved['options']['tree_limit_mib'], 1024)
            with patch.object(ui, 'preset_files', return_value={'Saved: staged': Path(path)}):
                loaded = ui.WDLoadConfig.execute('Saved: staged').result
            restored = loaded[0].data()
            self.assertEqual(restored['schedule'], 'staged_cpu')
            self.assertEqual(restored['reserve_mib'], 128)
            self.assertEqual(restored['poll_seconds'], 0.1)
            old_path = work / 'old.json'
            old_path.write_text(json.dumps({
                'schema_version': 1, 'options': {'cache_mode': 'reuse', 'prefix_tags': 'old'},
                'detectors': [], 'sam_sources': [], 'sam_model': None}), encoding='utf-8')
            with patch.object(ui, 'preset_files', return_value={'Saved: old': old_path}):
                old_loaded = ui.WDLoadConfig.execute('Saved: old').result[0].data()
            self.assertNotIn('schedule', old_loaded)
            from wdv3_comfy_test.Scripts.low_ram_mode import schedule_settings
            self.assertEqual(schedule_settings(old_loaded)['schedule'], 'frame')
            self.assertEqual(old_loaded['low_memory_mode'] if 'low_memory_mode' in old_loaded else True, True)

        # Incompatible combinations are rejected at Tagging Settings/preflight.
        with self.assertRaisesRegex(ValueError, 'low_memory_mode'):
            self.options_bundle(low_memory_mode=False)
        for overrides in ({'schedule': 'bad'}, {'reserve_mib': -1}, {'tree_limit_mib': 0},
                          {'poll_seconds': 0}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.options_bundle(**overrides)
        schema = ui.WDTaggingOptions.INPUT_TYPES()
        bad = preflight.validate_preflight(
            'WDV3Options', schema, {}, values={'schedule': 'staged_cpu',
                                               'low_memory_mode': False})
        self.assertIsInstance(bad, str)
        self.assertIn('low_memory_mode', bad)
        good = preflight.validate_preflight(
            'WDV3Options', schema, {}, values={'schedule': 'staged_cpu',
                                               'low_memory_mode': True,
                                               'reserve_mib': 128, 'tree_limit_mib': 1024,
                                               'poll_seconds': 0.1})
        self.assertIs(not isinstance(good, str) and good is True, True)
        bad_folder = preflight.validate_preflight(
            'WDV3TagFolder', ui.WDTagFolder.INPUT_TYPES(), {},
            values={'options': {'schedule': 'staged_cpu', 'low_memory_mode': False}})
        self.assertIsInstance(bad_folder, str)
        self.assertIn('low_memory_mode', bad_folder)
        good_folder = preflight.validate_preflight(
            'WDV3TagFolder', ui.WDTagFolder.INPUT_TYPES(), {},
            values={'options': {'schedule': 'staged_cpu', 'low_memory_mode': True}})
        self.assertIs(not isinstance(good_folder, str) and good_folder is True, True)

    def test_tag_folder_old_graph_and_staged_ui_report(self):
        # Old frame path still calls tag_folder unchanged and has no staged UI key.
        with patch.object(ui, 'tag_folder', return_value=(['tag'], ['{}'])) as called:
            result = ui.WDTagFolder.execute(
                self.files, self.deferred, {}, True, True, str(self.output()), False, 1)
        self.assertEqual(result.result[0], ['tag'])
        self.assertNotIn('wdv3_staged', result.ui)
        self.assertIn('text', result.ui)

        # Staged path: node returns visible plan/progress/monitor/counters summary.
        hooks = self.hooks()

        def run_with_hooks(*args, **kwargs):
            kwargs['hooks'] = hooks
            return processing.tag_folder(*args, **kwargs)

        options = self.options_bundle(cache_mode='reuse', cache_dataset_root='')
        options_dict = dict(options)
        options_dict.update(reserve_mib=0, tree_limit_mib=2048, poll_seconds=0.02)
        with patch.object(ui, 'tag_folder', side_effect=run_with_hooks):
            result = ui.WDTagFolder.execute(
                self.files, self.deferred, options_dict, True, True,
                str(self.output()), False, 1)
        self.assertEqual(len(result.result[0]), 3)
        summary = result.ui['wdv3_staged'][0]
        self.assertEqual(summary['kind'], 'staged_cpu')
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(summary['plan']['schedule'], 'staged_cpu')
        self.assertTrue(summary['progress'])
        self.assertEqual(summary['cache']['computed'], 3)
        self.assertIn('counters', summary)
        report_ui = json.loads(result.ui['text'][0])
        self.assertTrue(any(row.get('kind') == 'staged_cpu' for row in report_ui))


if __name__ == '__main__':
    unittest.main()
