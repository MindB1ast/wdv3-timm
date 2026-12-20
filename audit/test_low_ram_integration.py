"""Light integration checks for schedule=staged_cpu in Python, workflow API and optimizer."""

from copy import deepcopy
from dataclasses import replace
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if "wdv3_comfy_test" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "wdv3_comfy_test", ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)])
    _package = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _package
    _spec.loader.exec_module(_package)
validate_config = importlib.import_module("wdv3_comfy_test.comfy_config").validate_config

from Scripts import workflow_api as api
from Scripts.artifact_store import ArtifactStore
from Scripts.configs import ScriptOptions
from Scripts.inference_plan import file_digest, policy_snapshot
from Scripts.low_ram_batch import StagedBatchError, run_staged_batch, validate_staged_options
from Scripts.low_ram_mode import normalize_limits, normalize_schedule, schedule_settings
from Scripts.optimizer_executor import CandidateExecutor


def score_hooks():
    calls = {'wd': 0, 'yolo': 0}

    def wd(images):
        calls['wd'] += len(images)
        rows = []
        for image in images:
            value = sum(image.resize((1, 1)).getpixel((0, 0))) % 7
            rows.append({
                'general': {'bow': 0.8 if value % 2 == 0 else 0.2, 'ribbon': 0.2},
                'character': {}, 'ratings': {'safe': 0.9},
            })
        return rows

    def yolo(image, source):
        calls['yolo'] += 1
        width, height = image.size
        return {'regions': [{'bbox': [1, 1, width - 1, height - 1],
                             'class_id': 0, 'confidence': 0.9}]}

    return {'wd': wd, 'yolo': yolo}, calls


def inference_config():
    return {
        'schema_version': 1,
        'wd': {'identity': {'weights_sha256': 'wd-v1'}},
        'sources': [{
            'kind': 'yolo', 'name': 'body', 'confidence': 0.3, 'classes': [0],
            'model': {'identity': {'weights_sha256': 'yolo-v1'}},
        }],
    }


class ScheduleSettingsTests(unittest.TestCase):
    def test_schedule_and_limit_validation(self):
        self.assertEqual(normalize_schedule('frame', False), 'frame')
        self.assertEqual(normalize_schedule('staged_cpu', True), 'staged_cpu')
        with self.assertRaisesRegex(ValueError, 'requires low_memory_mode=true'):
            normalize_schedule('staged_cpu', False)
        with self.assertRaises(ValueError):
            normalize_schedule('other', True)
        self.assertEqual(normalize_limits(800, 4096, 0.1),
                         {'reserve_mib': 800, 'tree_limit_mib': 4096, 'poll_seconds': 0.1})
        for args in ((-1, 1, 1), (0, 0, 1), (0, 1, 0), (True, 1, 1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    normalize_limits(*args)
        self.assertEqual(schedule_settings({'schedule': 'staged_cpu', 'low_memory_mode': True})['limits'],
                         {'reserve_mib': 768, 'tree_limit_mib': 4608, 'poll_seconds': 0.25})
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            schedule_settings({'schedule': 'staged_cpu'}, request={'schedule': 'frame'})

    def test_options_are_validated_and_excluded_from_policy_keys(self):
        config = validate_config({'schema_version': 1, 'options': {
            'schedule': 'staged_cpu', 'low_memory_mode': True,
            'reserve_mib': 800, 'tree_limit_mib': 4000, 'poll_seconds': 0.1,
        }})
        self.assertEqual(config['options']['schedule'], 'staged_cpu')
        with self.assertRaises(ValueError):
            validate_config({'schema_version': 1, 'options': {
                'schedule': 'staged_cpu', 'low_memory_mode': False}})
        with self.assertRaises(ValueError):
            validate_config({'schema_version': 1, 'options': {'schedule': 'bad'}})
        frame = {'schedule': 'frame', 'low_memory_mode': False, 'reserve_mib': 768,
                 'tree_limit_mib': 4608, 'poll_seconds': 0.25}
        staged = {'schedule': 'staged_cpu', 'low_memory_mode': True, 'reserve_mib': 800,
                  'tree_limit_mib': 4000, 'poll_seconds': 0.1}
        self.assertEqual(policy_snapshot(frame), policy_snapshot(staged))


class WorkflowApiStagedTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / 'dataset'
        self.dataset.mkdir()
        for index, color in enumerate(('red', 'blue'), 1):
            with Image.new('RGB', (12, 10), color) as image:
                image.paste('white', (2, 2, 5 + index, 5))
                image.save(self.dataset / f'frame-{index}.png')
        self.files = ['frame-1.png', 'frame-2.png']
        self.store = ArtifactStore(self.dataset, self.root / 'artifacts')
        self.request = dict(
            schema_version=1, dataset_root=str(self.dataset), store_path=str(self.store.root),
            inference=inference_config(), files=self.files, mode='reuse',
            options={'schedule': 'staged_cpu', 'low_memory_mode': True,
                     'general_threshold': 0.35, 'character_threshold': 0.75},
        )

    def test_staged_plan_execute_reuse_and_refusals(self):
        plan = api.plan(self.request)
        self.assertEqual(plan['schedule'], 'staged_cpu')
        self.assertFalse(plan['ready'])
        self.assertEqual([group['loader'] for group in plan['groups']], ['yolo', 'wd'])
        self.assertEqual([entry['relative_path'] for entry in plan['entries']], self.files)

        hooks, calls = score_hooks()
        report = api.execute(dict(self.request, operation_id='first'), hooks=hooks)
        self.assertTrue(report['complete'], report)
        self.assertEqual(report['schedule'], 'staged_cpu')
        self.assertEqual([entry['status'] for entry in report['entries']], ['complete', 'complete'])
        self.assertEqual(calls, {'wd': 4, 'yolo': 2})
        self.assertEqual(report['costs']['model_calls']['yolo_inference'], 2)
        self.assertEqual(report['costs']['model_calls']['wd_inference'], 4)
        refs = [entry['evidence_ref'] for entry in report['entries']]
        self.assertTrue(all(refs))

        ready = api.plan(self.request)
        self.assertTrue(ready['ready'])
        self.assertEqual(ready['groups'], [])
        forbidden = {'wd': Mock(side_effect=AssertionError('inference')),
                     'yolo': Mock(side_effect=AssertionError('detection'))}
        cached = api.execute(dict(self.request, operation_id='second'), hooks=forbidden)
        self.assertTrue(cached['complete'], cached)
        self.assertEqual([entry['evidence_ref'] for entry in cached['entries']], refs)
        self.assertFalse(forbidden['wd'].called or forbidden['yolo'].called)

        empty_store = ArtifactStore(self.dataset, self.root / 'empty')
        missing = api.execute(dict(self.request, store_path=str(empty_store.root),
                                   mode='reuse_only', operation_id='missing'), hooks=forbidden)
        self.assertFalse(missing['complete'])
        self.assertTrue(all(entry['status'] == 'incomplete' for entry in missing['entries']))
        self.assertFalse(forbidden['wd'].called or forbidden['yolo'].called)

        with self.assertRaisesRegex(ValueError, 'low_memory_mode'):
            api.plan(dict(self.request, options={'schedule': 'staged_cpu', 'low_memory_mode': False}))
        with self.assertRaisesRegex(Exception, 'persistent storage'):
            api.plan(dict(self.request, options={'schedule': 'staged_cpu',
                                                 'low_memory_mode': True, 'cache_mode': 'off'}))
        with self.assertRaisesRegex(Exception, 'backend'):
            api.plan(dict(self.request, options={**self.request['options'], 'backend': 'mmap'}))
        cuda = deepcopy(self.request['inference'])
        cuda['wd']['compute'] = {'device': 'cuda'}
        with self.assertRaisesRegex(Exception, 'CPU compute'):
            api.plan(dict(self.request, inference=cuda))
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            api.plan(dict(self.request, schedule='frame'))


class PythonStagedBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        dataset = self.root / 'dataset'
        (dataset / 'images').mkdir(parents=True)
        for index, color in enumerate(('white', 'black'), 1):
            with Image.new('RGB', (12, 10), color) as image:
                image.save(dataset / 'images' / f'image-{index}.png')
        models = self.root / 'models'
        folder = models / 'taggers' / 'animetimm' / 'fixture.dbv4-full'
        folder.mkdir(parents=True)
        (folder / 'model.safetensors').write_bytes(b'fixture weights: hooks only')
        (folder / 'selected_tags.csv').write_text('name,category\nbow,0\nribbon,0\nsafe,9\n')
        (folder / 'config.json').write_text(json.dumps({
            'num_classes': 3, 'pretrained_cfg': {
                'input_size': [3, 32, 32], 'mean': [0.5] * 3,
                'std': [0.5] * 3, 'interpolation': 'bilinear'}},
        ))
        (folder / 'preprocess.json').write_text(json.dumps({'test': [
            {'type': 'resize', 'size': [32, 32]}, {'type': 'maybe_to_tensor'},
            {'type': 'normalize', 'mean': [0.5] * 3, 'std': [0.5] * 3},
        ]}))
        yolo = self.root / 'yolo'
        yolo.mkdir()
        (yolo / 'body.pt').write_bytes(b'fixture detector: hooks only')
        detectors = self.root / 'detectors.json'
        detectors.write_text(json.dumps([{
            'name': 'body', 'model_path': 'body.pt', 'confidence': 0.3,
            'classes': [0], 'add_tags_to_region': {}, 'remove_tags_from_region': []}]))
        self.dataset = dataset
        self.options = ScriptOptions(
            ImageFolder=dataset / 'images', model='animetimm/fixture.dbv4-full',
            model_folder=models / 'taggers', yolo_model_dir=yolo,
            detectors_config=detectors, recursive=True, save_txt=False, output_file=None,
            schedule='staged_cpu', low_memory_mode=True, cache_mode='reuse',
            cache_dataset_root=dataset, reserve_mib=800, tree_limit_mib=4000,
            poll_seconds=0.05, region_batch_size=2,
        )
        self.images = sorted((dataset / 'images').glob('*.png'))

    def test_validation_refusals_happen_before_models(self):
        with self.assertRaisesRegex(ValueError, 'low_memory_mode'):
            validate_staged_options(replace(self.options, low_memory_mode=False))
        with self.assertRaisesRegex(ValueError, 'cache_dataset_root'):
            validate_staged_options(replace(self.options, cache_dataset_root=None))
        with self.assertRaisesRegex(ValueError, 'cache_mode'):
            validate_staged_options(replace(self.options, cache_mode='off'))
        from Scripts.main import BatchTagging
        with self.assertRaisesRegex(ValueError, 'low_memory_mode'):
            BatchTagging(replace(self.options, low_memory_mode=False))
        with self.assertRaisesRegex(ValueError, 'cache_dataset_root'):
            BatchTagging(replace(self.options, cache_dataset_root=None))
        resolved = validate_staged_options(self.options)
        self.assertEqual(resolved['limits']['reserve_mib'], 800)
        self.assertEqual(resolved['limits']['tree_limit_mib'], 4000)

    def test_batchtagging_staged_path_with_fixture_hooks_and_cache(self):
        hooks, calls = score_hooks()
        detailed, merged = run_staged_batch(self.options, self.images, hooks=hooks)
        self.assertEqual(len(detailed), 2)
        self.assertEqual(list(detailed[0]['detectors']), ['body'])
        self.assertEqual(calls, {'wd': 4, 'yolo': 2})
        for result, pair in zip(detailed, merged):
            self.assertIn('bow', pair['merged_tags']['general'])
            self.assertNotIn('ribbon', pair['merged_tags']['general'])
            self.assertEqual(result['full_image']['general']['bow'],
                             result['full_image']['general']['bow'])
        forbidden = {'wd': Mock(side_effect=AssertionError('wd reloaded')),
                     'yolo': Mock(side_effect=AssertionError('yolo reloaded'))}
        repeated, merged_again = run_staged_batch(self.options, self.images, hooks=forbidden)
        self.assertEqual([row['full_image'] for row in repeated],
                         [row['full_image'] for row in detailed])
        self.assertEqual([row['merged_tags'] for row in merged_again],
                         [row['merged_tags'] for row in merged])
        self.assertFalse(forbidden['wd'].called or forbidden['yolo'].called)
        empty_root = self.root / 'empty-dataset'
        (empty_root / 'images').mkdir(parents=True)
        copied = []
        for path in self.images:
            target = empty_root / 'images' / path.name
            target.write_bytes(path.read_bytes())
            copied.append(target)
        missing = replace(self.options, cache_dataset_root=empty_root, cache_mode='reuse_only')
        with self.assertRaises(StagedBatchError):
            run_staged_batch(missing, copied, hooks=forbidden)
        self.assertFalse(forbidden['wd'].called or forbidden['yolo'].called)


class OptimizerStagedTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / 'search'
        self.dataset.mkdir()
        for index, colors in enumerate((('red', 'green'), ('green', 'blue')), 1):
            with Image.new('RGB', (12, 10), colors[0]) as image:
                image.paste(colors[1], (index, 1, 4 + index, 4))
                image.save(self.dataset / f'frame-{index:02d}.png')
        self.frames = [{'id': path.name, 'image_sha256': file_digest(path)}
                       for path in sorted(self.dataset.glob('*.png'))]
        self.store = ArtifactStore(self.dataset, self.root / 'artifacts')
        wd_dir = self.root / 'wd'
        wd_dir.mkdir()
        (wd_dir / 'model.safetensors').write_bytes(b'fixture WD weights')
        (wd_dir / 'selected_tags.csv').write_text('name,category\nbow,0\nribbon,0\nsafe,9\n')
        (wd_dir / 'config.json').write_text(json.dumps({
            'num_classes': 3, 'pretrained_cfg': {'input_size': [3, 32, 32],
                                                 'mean': [.5] * 3, 'std': [.5] * 3,
                                                 'interpolation': 'bilinear'}}))
        yolo = self.root / 'body.pt'
        yolo.write_bytes(b'fixture detector')
        self.wd_dir = wd_dir
        self.yolo = yolo
        profile = {
            'schema_version': 1, 'name': 'series', 'tagger': {'model': 'vit'},
            'full': {'gen_threshold': .6, 'char_threshold': .7},
            'detectors': [{'name': 'body', 'kind': 'yolo',
                           'model_path': yolo.name, 'confidence': .3,
                           'classes': [0], 'enabled': True}],
        }
        self.profiles = {
            'full': {**deepcopy(profile), 'detectors': [
                {**profile['detectors'][0], 'enabled': False}]},
            'regional': profile,
            'repeat': deepcopy(profile),
        }

    def test_series_counts_shared_work_once_and_run_staged_matches(self):
        hooks, calls = score_hooks()
        executor = CandidateExecutor(
            self.store, wd_models={'vit': self.wd_dir},
            yolo_models={self.yolo.name: self.yolo}, hooks=hooks,
            schedule='staged_cpu', low_memory_mode=True, reserve_mib=800,
            tree_limit_mib=4000, poll_seconds=0.05,
        )
        plan = executor.plan_series(self.profiles, self.frames, mode='reuse')
        self.assertFalse(plan['ready'])
        self.assertEqual([g['loader'] for g in plan['groups']], ['yolo', 'wd'])
        runtime = api.runtime_module()
        requests = []
        original = runtime.run_group_request
        def capture(self_runner, request):
            requests.append(deepcopy(request))
            return original(request, store=self_runner.store, hooks=self_runner.hooks)
        with patch.object(runtime.SeriesRunner, '_run_group', capture):
            series = executor.run_series(self.profiles, self.frames, mode='reuse', run_id='series-1')
        self.assertTrue(requests)
        self.assertTrue(all(request['options'].get('schedule') == 'staged_cpu'
                            for request in requests))
        self.assertTrue(series['complete'], series['issues'])
        self.assertEqual(series['costs']['model_calls']['yolo_inference'], 2)
        self.assertEqual(series['costs']['model_calls']['wd_inference'], 4)
        self.assertEqual(calls, {'wd': 4, 'yolo': 2})
        self.assertEqual(series['results']['regional']['frames'],
                         series['results']['repeat']['frames'])
        for name in self.profiles:
            self.assertTrue(series['results'][name]['complete'])

        staged = executor.run_staged(self.profiles['regional'], self.frames, mode='reuse', run_id='one')
        self.assertTrue(staged['complete'], staged['issues'])
        self.assertEqual(staged['schedule'], 'staged_cpu')
        self.assertEqual(staged['costs']['model_calls']['yolo_inference'], 0)
        self.assertEqual(staged['costs']['model_calls']['wd_inference'], 0)
        self.assertEqual(staged['series']['groups'], [])

    def test_run_staged_refuses_frame_executor_and_worker_validates_settings(self):
        executor = CandidateExecutor(self.store, wd_models={'vit': self.wd_dir},
                                     yolo_models={self.yolo.name: self.yolo},
                                     hooks={'wd': lambda images: []})
        with self.assertRaisesRegex(Exception, 'not staged_cpu'):
            executor.run_staged(self.profiles['regional'], self.frames)
        from manager.optimizer_queue import LocalWorker
        worker = LocalWorker(sys.executable, dataset_root=self.dataset,
                             store_path=self.store.root, wd_models={'vit': self.wd_dir},
                             attempt_seconds=10, schedule='staged_cpu', low_memory_mode=True,
                             reserve_mib=800, tree_limit_mib=4000, poll_seconds=0.1)
        self.assertEqual(worker.settings['schedule'], 'staged_cpu')
        self.assertEqual(worker.settings['reserve_mib'], 800)
        self.assertEqual(worker.settings['tree_limit_mib'], 4000)
        self.assertEqual(worker.settings['poll_seconds'], 0.1)
        other = LocalWorker(sys.executable, dataset_root=self.dataset,
                            store_path=self.store.root, wd_models={'vit': self.wd_dir},
                            attempt_seconds=10, schedule='staged_cpu', low_memory_mode=True,
                            reserve_mib=801, tree_limit_mib=4000, poll_seconds=0.1)
        self.assertNotEqual(worker.identity, other.identity)
        with self.assertRaisesRegex(ValueError, 'low_memory_mode'):
            LocalWorker(sys.executable, dataset_root=self.dataset, store_path=self.store.root,
                        wd_models={'vit': self.wd_dir}, attempt_seconds=10,
                        schedule='staged_cpu', low_memory_mode=False)
        with self.assertRaisesRegex(ValueError, 'cpu'):
            LocalWorker(sys.executable, dataset_root=self.dataset, store_path=self.store.root,
                        wd_models={'vit': self.wd_dir}, attempt_seconds=10,
                        schedule='staged_cpu', device='cuda')

    def test_queue_worker_uses_run_staged_for_staged_schedule(self):
        from audit.test_optimizer_data import png
        from audit.test_optimizer_store import plan, versions
        from manager import optimizer_data as data
        from manager.catalog import Catalog
        from manager.optimizer_contract import apply_changes, digest
        from manager.optimizer_queue import LocalWorker, OptimizerQueue
        from manager.optimizer_store import OptimizerStore

        catalog = Catalog(self.root / 'manager')
        store = OptimizerStore(catalog)
        optimizer_data = data.OptimizerData(catalog)
        with catalog.open(True) as db:
            db.executemany('INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)', [
                (image, data.image_identity(png(color))['pixel_sha256'])
                for color, image in enumerate(sorted(data.REVEALED_PILOT_IMAGE_SHA256))
            ])
        queued = []
        for color in (33, 34):
            raw = png(color)
            name = f'queue-frame-{color}.png'
            (self.dataset / name).write_bytes(raw)
            queued.append(dict(id=name, image_sha256=data.image_identity(raw)['image_sha256'],
                               label_status='none'))
        split = optimizer_data.seal_split(
            dict(schema_version=1, frames=queued),
            load_image=lambda frame: (self.dataset / frame).read_bytes(),
        )
        with catalog.open() as db:
            search = data.search_snapshot(db, split)
        payload = plan()
        payload['profile']['tagger'] = {'model': 'vit'}
        for detector in payload['profile']['detectors']:
            detector['enabled'] = False
        payload['snapshot'] = search
        payload['budget'].update(dict(max_candidates=2, max_attempts=2, max_seconds=100, max_cost=0))
        run = store.create_run(payload, split_id=split, versions=versions())['id']
        changes = [{'op': 'set_full_threshold', 'category': 'general', 'value': 0.4}]
        worker = LocalWorker(sys.executable, dataset_root=self.dataset,
                             store_path=self.root / 'queue-store',
                             wd_models={'vit': self.wd_dir}, attempt_seconds=10,
                             schedule='staged_cpu', low_memory_mode=True,
                             reserve_mib=800, tree_limit_mib=4000, poll_seconds=0.1)
        queue = OptimizerQueue(store, worker)
        queue.enqueue(run, [changes])
        reason, request = queue._prepare(run)
        self.assertEqual(reason, 'dispatch')
        self.assertEqual(request['settings']['schedule'], 'staged_cpu')
        self.assertEqual(request['settings']['reserve_mib'], 800)

        class FakeExecutor:
            instances = []

            def __init__(self, store_arg, **settings):
                self.store = store_arg
                self.settings = settings
                self.schedule = settings['schedule']
                self.calls = []
                FakeExecutor.instances.append(self)

            def run_staged(self, profile_arg, frames, *, mode, run_id):
                self.calls.append(('staged', mode, run_id))
                return {
                    'schema_version': 1, 'run_id': run_id, 'complete': True, 'issues': [],
                    'schedule': 'staged_cpu',
                    'frames': {item['id']: {'complete': True, 'evidence_ref': 'ref'}
                               for item in frames},
                    'costs': {'model_calls': {'wd_inference': 1}, 'geometry_attempts': {}},
                }

            def run(self, *args, **kwargs):
                raise AssertionError('frame run used for staged schedule')

        from Scripts import optimizer_queue_worker as worker_module
        with patch('Scripts.optimizer_executor.CandidateExecutor', FakeExecutor):
            result = worker_module._execute(request, digest(request))
        self.assertTrue(result['complete'])
        self.assertEqual(result['schedule'], 'staged_cpu')
        self.assertEqual(len(FakeExecutor.instances), 1)
        self.assertEqual(FakeExecutor.instances[0].calls,
                         [('staged', 'reuse', request['attempt'])])
        self.assertEqual(FakeExecutor.instances[0].settings['schedule'], 'staged_cpu')
        self.assertEqual(FakeExecutor.instances[0].settings['reserve_mib'], 800)
        self.assertEqual(FakeExecutor.instances[0].settings['tree_limit_mib'], 4000)


if __name__ == '__main__':
    unittest.main()
