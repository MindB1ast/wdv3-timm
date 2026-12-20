"""Light tests for staged_cpu Tag Folder, real SamWorker reuse and monitor reports."""

import importlib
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

from audit.test_comfy_nodes import LabelData, runtime
from Scripts import sam3_adapter
from Scripts.artifact_store import ArtifactStore
from Scripts.evidence import Bundle
from Scripts.inference_plan import file_digest
from Scripts.sam_config import SamConfig, SamSourceConfig

comfy_nodes = importlib.import_module('wdv3_comfy_test.comfy_nodes')
processing = importlib.import_module('wdv3_comfy_test.comfy_processing')
staged = importlib.import_module('wdv3_comfy_test.comfy_staged_folder')
runtime_module = importlib.import_module('wdv3_comfy_test.comfy_persistent_runtime')
RegionTagger = importlib.import_module('wdv3_comfy_test.Scripts.region_tagging').RegionTagger


class ComfyStagedFixture(unittest.TestCase):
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
        self.base = runtime()
        self.base.transform.profile = SimpleNamespace(
            metadata=lambda: {'fixture': 'rgb-resize4x4-v1'})
        wd_dir = self.root / 'wd'
        wd_dir.mkdir()
        (wd_dir / 'model.safetensors').write_bytes(b'fixture WD weights')
        (wd_dir / 'config.json').write_text('{}', encoding='utf-8')
        (wd_dir / 'selected_tags.csv').write_text(
            'name,category\nlight_tag,0\ndark_tag,0\nhero_(series),4\n', encoding='utf-8')
        (wd_dir / 'preprocess.json').write_text('{}', encoding='utf-8')
        self.wd_dir = wd_dir
        self.deferred = comfy_nodes.DeferredWDRuntime(
            self.base.labels, self.base.transform, torch.device('cpu'),
            'fixture-wd', wd_dir, None)
        self.models = SimpleNamespace(wd_calls=[], yolo_calls=[], sam_calls=[])

    def hooks(self, *, raising=None, wd_override=None):
        base = self.base
        calls = self.models

        def score(images):
            calls.wd_calls.append(len(images))
            if wd_override is not None:
                return wd_override(images)
            if raising is not None and any(raising(image) for image in images):
                raise RuntimeError('fixture WD failure')
            tagger = RegionTagger(base.model, base.transform, base.labels, torch.device('cpu'))
            rows = tagger.score_batch(images)
            return [{category: {tag: float(score) for tag, score in row[category].items()}
                     for category in ('general', 'character', 'ratings')}
                    for row in rows]

        def yolo(image, source):
            calls.yolo_calls.append((source['name'], image.size))
            return {'regions': [dict(bbox=[1, 1, image.width - 1, image.height - 1],
                                     class_id=0, confidence=.9)]}

        def sam(image, source):
            calls.sam_calls.append((source['name'], image.size))
            return {'regions': [dict(bbox=[2, 2, image.width - 2, image.height - 2],
                                     segmentation_score=.9)]}

        return {'wd': score, 'yolo': yolo, 'sam': sam, 'interrupt': lambda: None}

    def options(self, **extra):
        values = dict(schedule='staged_cpu', low_memory_mode=True, cache_mode='reuse',
                      reserve_mib=0, tree_limit_mib=2048, poll_seconds=0.02,
                      image_batch_size=2)
        values.update(extra)
        return values

    def output(self):
        return self.root / 'out'


class TagFolderStagedTests(ComfyStagedFixture):
    def test_staged_folder_plan_progress_repeat_cache_and_python_tags(self):
        report, progress_events, status_events = [], [], []
        tags, details = processing.tag_folder(
            self.files, self.deferred, self.options(), output_directory=self.output(),
            save_txt=True, save_json=True, report=report, hooks=self.hooks(),
            progress=lambda done, total: progress_events.append((done, total)),
            status_callback=status_events.append)
        self.assertEqual(len(tags), 3)
        self.assertEqual(len(details), 3)
        summary = next(row for row in report if row.get('kind') == 'staged_cpu')
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(summary['schedule'], 'staged_cpu')
        self.assertEqual([g['loader'] for g in summary['plan']['groups']], ['wd'])
        self.assertEqual(summary['cache']['computed'], 3)
        self.assertEqual(summary['counters']['wd_inference'], 3)
        self.assertTrue(any(event.get('stage') == 'plan' for event in summary['progress']))
        self.assertTrue(any(event.get('stage') == 'group_end' for event in summary['progress']))
        self.assertTrue(progress_events)
        self.assertEqual([event['stage'] for event in status_events],
                         ['plan', 'group_start', 'group_end'])
        self.assertEqual(status_events[0]['total_frames'], 3)
        self.assertEqual(status_events[1]['group']['loader'], 'wd')
        self.assertTrue(status_events[2]['complete'])
        self.assertTrue((self.output() / 'frame-0.png.txt').is_file())
        self.assertTrue((self.output() / 'frame-0.png.json').is_file())
        for detail in details:
            parsed = json.loads(detail)
            self.assertIn('merged_tags', parsed)
            self.assertIn('general', parsed['full_image'])

        # Python/frame equivalence: same scores/geometry via legacy frame path (no cache).
        frame_tags, frame_details = processing.tag_folder(
            self.files, self.base, dict(cache_mode='off', image_batch_size=2,
                                        general_threshold=.35, character_threshold=.75),
            output_directory=self.root / 'frame-out', save_txt=True, save_json=True)
        self.assertEqual(tags, frame_tags)
        for staged_detail, frame_detail in zip(details, frame_details, strict=True):
            left, right = json.loads(staged_detail), json.loads(frame_detail)
            self.assertEqual(left['image_index'], right['image_index'])
            self.assertEqual(left['merged_tags']['general'], right['merged_tags']['general'])
            self.assertEqual(left['merged_tags']['caption'], right['merged_tags']['caption'])
            self.assertEqual(left['full_image']['general'], right['full_image']['general'])
            self.assertEqual(left['detectors'], right['detectors'])

        # Full cache + changed rule: zero model calls, no new detection, Python tags match.
        hooks = self.hooks()
        calls = self.models
        calls.wd_calls.clear()
        second_report = []
        new_tags, _ = processing.tag_folder(
            self.files, self.deferred,
            self.options(cache_mode='reuse_only', remove_tags='light_tag', prefix_tags='edited'),
            output_directory=self.root / 'repeat', save_txt=True, save_json=True,
            report=second_report, hooks=hooks)
        self.assertEqual(calls.wd_calls, [])
        self.assertTrue(all('light_tag' not in tag for tag in new_tags))
        self.assertTrue(all(tag.startswith('edited') for tag in new_tags))
        repeated = next(row for row in second_report if row.get('kind') == 'staged_cpu')
        self.assertEqual(repeated['status'], 'complete')
        self.assertEqual(repeated['cache']['computed'], 0)
        self.assertEqual(sum(repeated['counters'].values()), 0)
        self.assertEqual(repeated['plan']['reused'], 3)
        # Python reference for the same cached raw evidence and changed rule.
        expected_tags, _ = processing.tag_folder(
            self.files, self.deferred,
            self.options(cache_mode='reuse_only', remove_tags='light_tag', prefix_tags='edited'),
            output_directory=self.root / 'repeat-python', save_txt=True, save_json=True,
            hooks=self.hooks(wd_override=lambda images: (_ for _ in ()).throw(
                AssertionError('no inference allowed'))))
        self.assertEqual(new_tags, expected_tags)

    def test_staged_preflight_conflicts_fail_before_model_or_output(self):
        hooks = self.hooks()
        cases = [
            (self.options(cache_mode='off'), self.deferred, {}, 'persistent storage'),
            (self.options(low_memory_mode=False), self.deferred, {}, 'low_memory_mode'),
            (self.options(cache_dataset_root=str(self.root / 'missing')), self.deferred, {},
             'cache_dataset_root'),
            (self.options(schedule='staged_cpu'), self.base, {}, 'DeferredWDRuntime'),
            (self.options(reserve_mib=-1), self.deferred, {}, 'reserve_mib'),
            (self.options(tree_limit_mib=0), self.deferred, {}, 'tree_limit_mib'),
            (self.options(poll_seconds=0), self.deferred, {}, 'poll_seconds'),
        ]
        preloaded = comfy_nodes.DeferredWDRuntime(
            self.base.labels, self.base.transform, torch.device('cpu'), 'fixture-wd',
            self.wd_dir, None)
        preloaded._network = object()
        cases.append((self.options(), preloaded, {}, 'preloaded'))
        detector_path = self.root / 'body.pt'
        detector_path.write_bytes(b'fixture detector')
        config = processing_file_detector('body', detector_path, device='cuda')
        cases.append((self.options(), self.deferred, {'detectors': ([config], {})}, 'CPU'))
        config = processing_file_detector('body', detector_path)
        cases.append((self.options(), self.deferred, {'detectors': ([config], {detector_path.name: object()})},
                      'preloaded'))
        config = processing_file_detector('body', self.root / 'missing.pt')
        cases.append((self.options(), self.deferred, {'detectors': ([config], {})}, 'local YOLO'))
        sam_settings = dict(checkpoint=str(self.root / 'missing-sam'), device='cpu',
                            backend='transformers', model_id=None, allow_download=False)
        source = dict(name='parts', prompt='person', confidence=.5, mask_threshold=.5,
                      min_mask_area_px=1, max_regions=4, view_mode='bbox', padding_px=0, rules={})
        cases.append((self.options(), self.deferred, {'sam_settings': sam_settings, 'sources': [source]},
                      'SAM folder'))
        for options, runtime_obj, extra, message in cases:
            with self.subTest(message=message, options=options):
                with self.assertRaisesRegex(ValueError, message):
                    processing.tag_folder(
                        self.files, runtime_obj, options, output_directory=self.output(),
                        save_txt=True, hooks=hooks, **extra)
        self.assertEqual(self.models.wd_calls, [])
        self.assertEqual(self.models.yolo_calls, [])
        self.assertFalse((self.output() / 'frame-0.png.txt').exists())

    def test_cancel_preserves_geometry_and_resume_does_not_repeat_detection(self):
        detector_path = self.root / 'body.pt'
        detector_path.write_bytes(b'fixture detector')
        detector = ([processing_file_detector('body', detector_path)], {})
        calls = {'cancel': 0}

        def cancel():
            calls['cancel'] += 1
            return calls['cancel'] >= 2

        report = []
        with self.assertRaises(staged.StagedFolderCancelled) as caught:
            processing.tag_folder(
                self.files, self.deferred, self.options(cache_mode='reuse'),
                output_directory=self.output(), save_txt=True, save_json=True,
                detectors=detector, hooks=self.hooks(), cancel=cancel, report=report)
        self.assertTrue(caught.exception.report)
        self.assertEqual(caught.exception.report['status'], 'cancelled')
        self.assertIn('cancelled', caught.exception.report['diagnosis'].lower())
        self.assertFalse((self.output() / 'frame-0.png.txt').exists())
        cancelled = next(row for row in report if row.get('kind') == 'staged_cpu')
        self.assertEqual(cancelled['status'], 'cancelled')
        self.assertTrue(any(event.get('stage') == 'group_end'
                            for event in cancelled['progress']))
        # Geometry from the completed first group is in the store; resume reuses it.
        self.models.wd_calls.clear()
        self.models.yolo_calls.clear()
        resumed_report = []
        tags, details = processing.tag_folder(
            self.files, self.deferred, self.options(cache_mode='reuse'),
            output_directory=self.output(), save_txt=True, save_json=True,
            detectors=detector, hooks=self.hooks(), report=resumed_report)
        self.assertEqual(len(tags), 3)
        self.assertTrue((self.output() / 'frame-0.png.txt').is_file())
        summary = next(row for row in resumed_report if row.get('kind') == 'staged_cpu')
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(self.models.yolo_calls, [])
        self.assertEqual(summary['counters']['yolo_inference'], 0)
        self.assertGreater(summary['counters']['wd_inference'], 0)

    def test_failure_diagnostics_keep_completed_frame_and_resume_computes_only_missing(self):
        self.models.wd_calls.clear()

        def fails_on_black(image):
            return image.getpixel((0, 0)) == (0, 0, 0)

        report = []
        with self.assertRaises(staged.StagedFolderError) as caught:
            processing.tag_folder(
                self.files, self.deferred, self.options(),
                output_directory=self.output(), save_txt=True, save_json=True,
                hooks=self.hooks(raising=fails_on_black), report=report)
        self.assertIn('fixture WD failure', str(caught.exception))
        self.assertTrue(caught.exception.report)
        self.assertEqual(caught.exception.report['status'], 'incomplete')
        self.assertIn('fixture WD failure', caught.exception.report['diagnosis'])
        self.assertGreater(caught.exception.report['cache']['computed'], 0)
        self.assertGreater(caught.exception.report['cache']['failed'], 0)
        self.assertFalse((self.output() / 'frame-0.png.txt').exists())
        completed = caught.exception.report['cache']['computed']
        self.models.wd_calls.clear()
        resumed = []
        tags, _ = processing.tag_folder(
            self.files, self.deferred, self.options(),
            output_directory=self.output(), save_txt=True, save_json=True,
            hooks=self.hooks(), report=resumed)
        self.assertEqual(len(tags), 3)
        summary = next(row for row in resumed if row.get('kind') == 'staged_cpu')
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(len(self.models.wd_calls), 3 - completed)
        self.assertEqual(summary['cache']['reused'], completed)

    def process_factory(self, log, extra=None):
        env = {**os.environ, 'PYTHONIOENCODING': 'utf-8',
               'WDV3_TEST_EVENT_LOG': str(log)}
        env.update({key: str(value) for key, value in (extra or {}).items()})

        def factory(store, variants, **kwargs):
            return runtime_module.SeriesRunner(
                store, variants, options=kwargs.get('options'),
                limits=kwargs.get('limits'), cancel=kwargs.get('cancel'), hooks=None,
                worker_module='audit.low_ram_process_worker', python=sys.executable,
                timeout=30, env=env, temp_root=str(self.root))
        return factory

    def test_tag_folder_uses_real_processes_and_reports_monitor(self):
        log = self.root / 'events.jsonl'
        process_factory = self.process_factory(log)
        report = []
        tags, _ = processing.tag_folder(
            self.files, self.deferred, self.options(),
            output_directory=self.output(), save_txt=True, save_json=True,
            runner_factory=process_factory, report=report)
        self.assertEqual(len(tags), 3)
        summary = next(row for row in report if row.get('kind') == 'staged_cpu')
        self.assertEqual(summary['status'], 'complete')
        self.assertTrue(summary['monitors'])
        monitor = summary['monitors'][0]
        self.assertEqual(monitor['status'], 'completed')
        self.assertGreater(monitor['overall']['peak_rss_bytes'], 0)
        self.assertGreater(monitor['samples'], 0)
        self.assertIsNotNone(summary['memory']['peak_private_bytes'])
        self.assertIsNotNone(summary['groups'][0]['execution']['pid'])
        self.assertEqual(summary['last_stage'], 'group_end')
        self.assertTrue(log.exists())
        events_before = log.read_text(encoding='utf-8').count('\n')
        # Full cache in a new process must not start another worker.
        again = []
        processing.tag_folder(
            self.files, self.deferred, self.options(cache_mode='reuse_only'),
            output_directory=self.root / 'again', save_txt=True, save_json=True,
            runner_factory=process_factory, report=again)
        repeated = next(row for row in again if row.get('kind') == 'staged_cpu')
        self.assertEqual(repeated['status'], 'complete')
        self.assertEqual(repeated['plan']['groups'], [])
        self.assertEqual(log.read_text(encoding='utf-8').count('\n'), events_before)

    def test_real_process_cancel_kills_worker_and_keeps_outputs_absent(self):
        import time
        import psutil
        log = self.root / 'cancel-events.jsonl'
        started = time.perf_counter()

        def cancel():
            return time.perf_counter() - started > 0.35

        report = []
        with self.assertRaises(staged.StagedFolderCancelled) as caught:
            processing.tag_folder(
                self.files, self.deferred, self.options(),
                output_directory=self.output(), save_txt=True, save_json=True,
                runner_factory=self.process_factory(
                    log, {'WDV3_TEST_SLEEP_MODE': 'all', 'WDV3_TEST_SLEEP_SECONDS': 0.8}),
                cancel=cancel, report=report)
        self.assertEqual(caught.exception.report['status'], 'cancelled')
        self.assertIn('cancel', caught.exception.report['diagnosis'].lower())
        self.assertEqual(caught.exception.report['last_stage'], 'group_end')
        self.assertFalse((self.output() / 'frame-0.png.txt').exists())
        rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
        starts = [row for row in rows if row['event'] == 'start']
        self.assertTrue(starts)
        for row in starts:
            deadline = time.perf_counter() + 3
            alive = True
            while time.perf_counter() < deadline:
                try:
                    process = psutil.Process(row['pid'])
                    alive = process.is_running() and process.status() != psutil.STATUS_ZOMBIE
                except psutil.NoSuchProcess:
                    alive = False
                if not alive:
                    break
                time.sleep(0.05)
            self.assertFalse(alive)
        summary = next(row for row in report if row.get('kind') == 'staged_cpu')
        self.assertEqual(summary['status'], 'cancelled')
        self.assertIn('cancel', summary['diagnosis'].lower())
        self.assertIsNotNone(summary['groups'][0]['execution']['root_pid'])

    def test_reuse_only_missing_cache_fails_without_models(self):
        report = []
        with self.assertRaises(staged.StagedFolderError) as caught:
            processing.tag_folder(
                self.files, self.deferred, self.options(cache_mode='reuse_only'),
                output_directory=self.output(), save_txt=True, save_json=True,
                report=report, hooks=self.hooks())
        self.assertEqual(self.models.wd_calls, [])
        self.assertEqual(self.models.yolo_calls, [])
        self.assertFalse((self.output() / 'frame-0.png.txt').exists())
        summary = caught.exception.report
        self.assertEqual(summary['status'], 'incomplete')
        self.assertIn('reuse_only', summary['diagnosis'])
        self.assertEqual(summary['plan']['groups'], [])
        self.assertGreater(summary['plan']['missing'], 0)
        self.assertEqual(next(row for row in report if row.get('kind') == 'staged_cpu')['status'],
                         'incomplete')


def processing_file_detector(name, path, device='auto'):
    from wdv3_comfy_test.Scripts.configs import DetectorConfig
    return DetectorConfig(name, str(path), confidence=.3, classes=[0], device=device,
                          download_missing=False)


class SamWorkerReuseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.worker_script = self.root / 'fake_sam_worker.py'
        self.worker_script.write_text(
            "import json, os, sys\n"
            "log = os.environ['WDV3_TEST_SAM_LOG']\n"
            "for line in sys.stdin:\n"
            "    request = json.loads(line)\n"
            "    action = request.get('action')\n"
            "    if action == 'init':\n"
            "        payload = {'provenance': {'backend': 'fixture', 'device': 'cpu'}}\n"
            "    elif action == 'segment':\n"
            "        with open(log, 'a', encoding='utf-8') as stream:\n"
            "            stream.write(json.dumps({'pid': os.getpid(), 'sources': request['sources'],\n"
            "                                     'images': request['images']}) + '\\n')\n"
            "        records = [{'image_id': image['image_id'], 'source_id': source['source_id'],\n"
            "                    'status': 'ok', 'regions': []}\n"
            "                   for image in request['images'] for source in request['sources']]\n"
            "        payload = {'records': records, 'metrics': {}}\n"
            "    elif action in ('load', 'offload'):\n"
            "        payload = {}\n"
            "    else:\n"
            "        payload = {'status': 'error', 'error': 'unknown action'}\n"
            "    if 'status' not in payload:\n"
            "        payload['status'] = 'ok'\n"
            "    payload['protocol_version'] = 1\n"
            "    payload['request_id'] = request.get('request_id')\n"
            "    print(json.dumps(payload), flush=True)\n",
            encoding='utf-8')
        self.log = self.root / 'sam-log.jsonl'
        self.env = patch.dict(os.environ, {'WDV3_TEST_SAM_LOG': str(self.log)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_real_sam_worker_transmits_changed_prompt_thresholds_and_closes(self):
        settings = dict(checkpoint='fixture-sam', device='cpu', backend='transformers',
                        allow_download=False, model_id=None)
        sources = [
            dict(kind='sam', name='eye', prompt='eye', confidence=.4, mask_threshold=.3,
                 min_mask_area_px=2, max_regions=5, view_mode='bbox', padding_px=0, rules={},
                 model={'identity': {'weights_sha256': 'sam-v1'}, 'settings': dict(settings)}),
            dict(kind='sam', name='skirt', prompt='skirt', confidence=.7, mask_threshold=.6,
                 min_mask_area_px=4, max_regions=2, view_mode='bbox', padding_px=0, rules={},
                 model={'identity': {'weights_sha256': 'sam-v1'}, 'settings': dict(settings)}),
        ]
        variant = {'schema_version': 1,
                   'wd': {'identity': {'weights_sha256': 'wd-v1'}}, 'sources': sources}
        dataset = self.root / 'frames'
        dataset.mkdir()
        path = dataset / 'one.png'
        with Image.new('RGB', (8, 6), 'white') as image:
            image.save(path)
        store = ArtifactStore(dataset, self.root / 'artifacts')
        frame = dict(id=path.name, relative_path=path.name, image_sha256=file_digest(path))
        runner = runtime_module.SeriesRunner(store, {'sam': variant})
        plan = runner.plan([frame], mode='reuse')
        group = next(g for g in plan['groups'] if g['loader'] == 'sam')
        self.assertEqual(len(group['keys']), 2)
        request = runtime_module.build_group_request(store, plan, group)
        adapter = importlib.import_module('wdv3_comfy_test.Scripts.sam3_adapter')
        real_worker = adapter.SamWorker
        created = []

        def worker_factory(python, config, **kwargs):
            worker = real_worker(python, config, worker_path=str(self.worker_script), **kwargs)
            created.append(worker)
            return worker

        with patch.object(adapter, 'SamWorker', side_effect=worker_factory):
            report = runtime_module.run_group_request(request, store=store)
        self.assertTrue(report['complete'], report)
        self.assertEqual(len(created), 1)
        worker = created[0]
        self.assertEqual(report['counters']['sam_inference'], 2)
        rows = [json.loads(line) for line in self.log.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({row['pid'] for row in rows}), 1)
        transmitted = [row['sources'][0] for row in rows]
        self.assertEqual({row['prompt'] for row in transmitted}, {'eye', 'skirt'})
        by_prompt = {row['prompt']: row for row in transmitted}
        self.assertEqual((by_prompt['eye']['confidence'], by_prompt['eye']['mask_threshold'],
                          by_prompt['eye']['min_mask_area_px'], by_prompt['eye']['max_regions']),
                         (.4, .3, 2, 5))
        self.assertEqual((by_prompt['skirt']['confidence'], by_prompt['skirt']['mask_threshold'],
                          by_prompt['skirt']['min_mask_area_px'], by_prompt['skirt']['max_regions']),
                         (.7, .6, 4, 2))
        # Session close terminates the real SamWorker child process.
        self.assertIsNone(worker.process)
        pid = rows[0]['pid']
        import psutil
        self.assertFalse(psutil.pid_exists(pid) and psutil.Process(pid).is_running())
        self.assertEqual(worker.config.sources[0].prompt, 'skirt')


if __name__ == '__main__':
    unittest.main()
