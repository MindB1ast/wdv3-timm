"""Light real-process tests for low-RAM group isolation and monitor integration."""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image
import psutil

from Scripts import sam3_adapter, stage_worker
from Scripts.artifact_store import ArtifactStore
from Scripts.inference_plan import file_digest
from Scripts.low_ram_monitor import LowRamLimits, LowRamMonitor, MIB
from Scripts.workflow_api import runtime_module


WORKER = 'audit.low_ram_process_worker'


def pid_alive(pid, timeout=4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            process = psutil.Process(pid)
            if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                time.sleep(0.03)
                continue
        except psutil.Error:
            return False
        return False
    return True


def read_events(path):
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class FakeSamWorker:
    """Light stand-in for the real SAM JSONL worker (no weights)."""

    instances = []
    segments = []

    def __init__(self, python, config, timeout=300.0, **kwargs):
        self.python = python
        self.config = config
        self.timeout = timeout
        self.closed = False
        FakeSamWorker.instances.append(self)

    def segment(self, images, directory):
        FakeSamWorker.segments.append((self, images.copy(), self.config.sources[0].prompt))
        records = []
        for image in images:
            width, height = image['size']
            bbox = [1, 1, width - 1, height - 1]
            filename = f"{image['image_id']}-{self.config.sources[0].source_id}.png"
            with Image.new('L', (width, height), 0) as mask:
                mask.paste(255, (bbox[0], bbox[1], bbox[2], bbox[3]))
                mask.save(Path(directory) / filename)
            records.append({
                'image_id': image['image_id'],
                'source_id': self.config.sources[0].source_id,
                'regions': [dict(bbox=bbox, segmentation_score=.9, mask_path=filename)],
            })
        return records

    def close(self):
        self.closed = True


class FakeRefuseTelemetry:
    def available_bytes(self):
        return 0

    def tree_sample(self, root_pid):
        raise AssertionError('refused before start must not sample the tree')


class ProcessFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        dataset = self.root / 'frames'
        dataset.mkdir()
        for index, first in enumerate(('red', 'green', 'blue'), 1):
            path = dataset / f'frame-{index:02d}.png'
            with Image.new('RGB', (12, 10), first) as image:
                image.paste('white', (2 + index, 2, 5 + index, 5))
                image.save(path)
        self.store = ArtifactStore(dataset, self.root / 'artifacts')
        self.frames = [dict(id=path.name, relative_path=path.name,
                            image_sha256=file_digest(path))
                       for path in sorted(dataset.glob('*.png'))]
        self.wd = {'identity': {'weights_sha256': 'wd-v1'}}
        self.yolo = {'identity': {'weights_sha256': 'yolo-v1'}}
        self.base = dict(schema_version=1, wd=deepcopy(self.wd), sources=[])
        self.regional = dict(
            schema_version=1, wd=deepcopy(self.wd),
            sources=[dict(kind='yolo', name='body', confidence=.3, classes=[0],
                          model=deepcopy(self.yolo))])
        self.runtime = runtime_module()
        self.limits = LowRamLimits(reserve_mib=0, tree_limit_mib=2048, poll_seconds=0.02)

    def env(self, log_path, **extra):
        values = dict(os.environ)
        values['PYTHONIOENCODING'] = 'utf-8'
        if log_path is not None:
            values['WDV3_TEST_EVENT_LOG'] = str(log_path)
        values.update({key: str(value) for key, value in extra.items()})
        return values

    def runner(self, variants, *, log_path=None, timeout=30, cancel=None,
               limits=None, monitor_factory=None, env_extra=None):
        env = self.env(log_path, **(env_extra or {}))
        return self.runtime.SeriesRunner(
            self.store, variants, worker_module=WORKER, python=sys.executable,
            env=env, timeout=timeout, cancel=cancel, limits=limits or self.limits,
            monitor_factory=monitor_factory, temp_root=str(self.root))


class RealProcessGroupTests(ProcessFixture):
    def test_real_processes_phases_counters_no_overlap_and_tree_cleanup(self):
        log = self.root / 'events.jsonl'
        runner = self.runner(
            {'base': self.base, 'regional': self.regional}, log_path=log,
            env_extra={'WDV3_TEST_SLEEP_MODE': 'first', 'WDV3_TEST_SLEEP_SECONDS': 0.8,
                       'WDV3_TEST_LOAD_PAUSE': 0.8})
        result = runner.run(self.frames, mode='reuse', assemble=False)
        self.assertTrue(result['complete'], result['issues'])
        self.assertEqual([row['loader'] for row in result['groups']], ['yolo', 'wd'])
        events = read_events(log)
        starts = [row for row in events if row['event'] == 'start']
        ends = [row for row in events if row['event'] == 'end']
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(ends), 2)
        self.assertEqual(len({row['pid'] for row in starts}), 2)
        self.assertTrue(all(row['pid'] != os.getpid() for row in starts))
        # One group must finish before the next starts.
        self.assertEqual([row['event'] for row in events if row['event'] in ('start', 'end')],
                         ['start', 'end', 'start', 'end'])
        pids = []
        for group in result['groups']:
            report = group['report']
            self.assertTrue(report['ok'])
            self.assertIsNone(report['failure'])
            self.assertIsNone(report['stop_reason'])
            pid = report['pid']
            pids.append(pid)
            monitor = report['monitor']
            self.assertEqual(monitor['pid'], report['root_pid'])
            self.assertEqual(monitor['status'], 'completed')
            self.assertEqual(monitor['returncode'], 0)
            self.assertGreater(monitor['samples'], 0)
            phase_names = {phase['name'] for phase in monitor['phases']}
            self.assertTrue({'prepare', 'load', 'inference'} <= phase_names, monitor['phases'])
            self.assertEqual(monitor['models'][group['loader']]['loads'], 1)
            self.assertGreaterEqual(monitor['models'][group['loader']]['calls'], 1)
            self.assertFalse(pid_alive(pid))
            self.assertFalse(pid_alive(report['root_pid']))
        self.assertEqual(pids, [row['pid'] for row in starts])
        self.assertTrue(any(row['event'] == 'end' and row['complete'] for row in ends))
        self.assertEqual(result['counters']['yolo_inference'], 3)
        self.assertEqual(result['counters']['wd_inference'], 6)

    def test_sam_worker_is_created_once_per_group_with_real_segment_path(self):
        FakeSamWorker.instances = []
        FakeSamWorker.segments = []
        sam_variant = dict(
            schema_version=1, wd=deepcopy(self.wd),
            sources=[dict(kind='sam', name='parts', prompt='person', confidence=.5,
                          mask_threshold=.5, min_mask_area_px=1, max_regions=4,
                          model={'identity': {'weights_sha256': 'sam-v1'},
                                 'settings': {'checkpoint': 'fixture-sam', 'device': 'cpu',
                                              'backend': 'transformers', 'allow_download': False,
                                              'model_id': None}})])
        runner = self.runtime.SeriesRunner(self.store, {'sam': sam_variant})
        plan = runner.plan(self.frames, mode='reuse')
        self.assertEqual([row['loader'] for row in plan['groups']][:1], ['sam'])
        group = plan['groups'][0]
        self.assertEqual(group['loader'], 'sam')
        self.assertEqual(len(group['keys']), 3)
        request = self.runtime.build_group_request(self.store, plan, group)
        phases = []
        with patch.object(sam3_adapter, 'SamWorker', FakeSamWorker):
            report = self.runtime.run_group_request(
                request, store=self.store,
                progress=lambda phase, model=None: phases.append((phase, model)))
        self.assertTrue(report['complete'], report)
        self.assertIsNone(report['failure'])
        self.assertEqual(len(FakeSamWorker.instances), 1)
        worker = FakeSamWorker.instances[0]
        self.assertTrue(worker.closed)
        self.assertEqual(len(FakeSamWorker.segments), 3)
        self.assertEqual({prompt for _, _, prompt in FakeSamWorker.segments}, {'person'})
        self.assertEqual(report['counters']['sam_inference'], 3)
        self.assertEqual(report['geometry_attempts'], {'parts': 3})
        self.assertEqual(sum(1 for phase, model in phases
                             if phase == 'load' and model == 'sam'), 1)
        self.assertEqual(sum(1 for phase, model in phases
                             if phase == 'inference' and model == 'sam'), 3)
        for action in report['actions']:
            self.assertEqual(action['status'], 'computed')
            hit = self.store.lookup(action['computation_key'])
            self.assertEqual(hit['status'], 'reused')
            payload = self.store.load(hit['artifact_id'])['payload']
            self.assertEqual(len(payload['regions']), 1)
            self.assertTrue(payload['regions'][0]['mask_blob'])

    def test_preflight_refusal_does_not_launch_a_process(self):
        log = self.root / 'refused.jsonl'
        limits = LowRamLimits(reserve_mib=10, tree_limit_mib=100, poll_seconds=0.01)
        runner = self.runner(
            {'base': self.base}, log_path=log, limits=limits,
            monitor_factory=lambda lim: LowRamMonitor(lim, telemetry=FakeRefuseTelemetry()))
        result = runner.run(self.frames, mode='reuse', assemble=False)
        self.assertFalse(result['complete'])
        self.assertEqual([issue['reason'] for issue in result['issues']],
                         ['reserve_below_minimum'])
        self.assertIn('reserve_below_minimum', result['issues'][0].get('stop_reason', ''))
        report = result['groups'][0]['report']
        self.assertEqual(report['status'], 'refused')
        self.assertIsNone(report['pid'])
        self.assertEqual(report['monitor']['status'], 'refused')
        self.assertFalse(log.exists())
        self.assertEqual(result['groups'][0]['report']['actions'], [])

    def test_timeout_kills_own_tree_and_resume_has_no_waiting_claims(self):
        log = self.root / 'timeout.jsonl'
        runner = self.runner(
            {'base': self.base}, log_path=log, timeout=2.5,
            env_extra={'WDV3_TEST_SLEEP_MODE': 'first', 'WDV3_TEST_SLEEP_SECONDS': 6,
                       'WDV3_TEST_GRANDCHILD': 1})
        plan = runner.plan(self.frames, mode='reuse')
        keys = list(plan['groups'][0]['keys'])
        result = runner.run(self.frames, mode='reuse', assemble=False)
        self.assertFalse(result['complete'])
        self.assertEqual(result['issues'][0]['reason'], 'timeout')
        group = result['groups'][0]['report']
        self.assertEqual(group['stop_reason'], 'timeout')
        self.assertEqual(group['monitor']['status'], 'stopped')
        events = read_events(log)
        pids = {row['pid'] for row in events if row['event'] == 'start'}
        pids.update(row['child_pid'] for row in events if row['event'] == 'grandchild')
        self.assertEqual(len(pids), 2)  # worker and its own grandchild
        for pid in pids:
            self.assertFalse(pid_alive(pid), f'pid {pid} leaked after timeout')
        for key in keys:
            self.assertEqual(self.store.lookup(key)['status'], 'missing')

        resume_log = self.root / 'timeout-resume.jsonl'
        resumed = self.runner({'base': self.base}, log_path=resume_log).run(
            self.frames, mode='reuse', assemble=False)
        self.assertTrue(resumed['complete'], resumed['issues'])
        self.assertEqual(len([row for row in read_events(resume_log)
                              if row['event'] == 'hook']), 3)

    def test_cancel_preserves_published_artifact_and_resumes_offline(self):
        log = self.root / 'cancel.jsonl'
        runner = self.runner({'base': self.base}, log_path=log, timeout=30)
        plan = runner.plan(self.frames, mode='reuse')
        keys = list(plan['groups'][0]['keys'])

        def cancel_when_second_hook():
            return any(row.get('event') == 'hook' and row.get('index') == 2
                       for row in read_events(log))

        cancelling = self.runner(
            {'base': self.base}, log_path=log, timeout=30,
            cancel=cancel_when_second_hook,
            env_extra={'WDV3_TEST_SLEEP_MODE': 'second', 'WDV3_TEST_SLEEP_SECONDS': 5,
                       'WDV3_TEST_GRANDCHILD': 1})
        result = cancelling.run(self.frames, mode='reuse', assemble=False)
        self.assertFalse(result['complete'])
        self.assertEqual(result['issues'][0]['reason'], 'cancelled')
        report = result['groups'][0]['report']
        self.assertEqual(report['stop_reason'], 'cancelled')
        self.assertEqual(report['monitor']['status'], 'stopped')
        events = read_events(log)
        pids = {row['pid'] for row in events if row['event'] == 'start'}
        pids.update(row['child_pid'] for row in events if row['event'] == 'grandchild')
        for pid in pids:
            self.assertFalse(pid_alive(pid), f'pid {pid} leaked after cancel')
        completed = [key for key in keys if self.store.lookup(key)['status'] == 'reused']
        self.assertEqual(len(completed), 1)
        first_ref = self.store.lookup(completed[0])['artifact_id']
        waiting = [key for key in keys if self.store.lookup(key)['status'] != 'reused']
        self.assertEqual(len(waiting), 2)

        resume_log = self.root / 'cancel-resume.jsonl'
        resumed = self.runner({'base': self.base}, log_path=resume_log).run(
            self.frames, mode='reuse', assemble=False)
        self.assertTrue(resumed['complete'], resumed['issues'])
        self.assertEqual(self.store.lookup(completed[0])['artifact_id'], first_ref)
        self.assertEqual(resumed['groups'][0]['keys'], waiting)
        self.assertEqual(len([row for row in read_events(resume_log)
                              if row['event'] == 'hook']), 2)
        self.assertTrue(all(row['status'] in ('reused', 'computed')
                            for row in resumed['groups'][0]['report']['actions']))

    def test_disk_full_simulation_publishes_only_complete_artifacts_and_resumes(self):
        log = self.root / 'disk-full.jsonl'
        runner = self.runner({'base': self.base}, log_path=log)
        plan = runner.plan(self.frames, mode='reuse')
        keys = list(plan['groups'][0]['keys'])
        failing = self.runner(
            {'base': self.base}, log_path=log,
            env_extra={'WDV3_TEST_DISK_FAIL_AFTER': 1})
        result = failing.run(self.frames, mode='reuse', assemble=False)
        self.assertFalse(result['complete'])
        self.assertEqual(result['issues'][0]['reason'], 'disk_full')
        report = result['groups'][0]['report']
        self.assertEqual(report['failure'], 'disk_full')
        self.assertEqual(report['monitor']['status'], 'completed')
        self.assertEqual(report['returncode'], 3)
        statuses = {key: self.store.lookup(key)['status'] for key in keys}
        self.assertEqual(list(statuses.values()).count('reused'), 1)
        completed_key = next(key for key, value in statuses.items() if value == 'reused')
        completed_ref = self.store.lookup(completed_key)['artifact_id']
        failed_keys = [key for key, value in statuses.items() if value != 'reused']
        for key in failed_keys:
            self.assertEqual(statuses[key], 'missing')
            # The failed/stale claim was released by the worker/parent.
            claim = self.store.claim(key, owner='probe-owner')
            self.assertEqual(claim['status'], 'claimed')
            self.store.release(claim)

        resume_log = self.root / 'disk-full-resume.jsonl'
        resumed = self.runner({'base': self.base}, log_path=resume_log).run(
            self.frames, mode='reuse', assemble=False)
        self.assertTrue(resumed['complete'], resumed['issues'])
        self.assertEqual(self.store.lookup(completed_key)['artifact_id'], completed_ref)
        hooks = [row for row in read_events(resume_log) if row['event'] == 'hook']
        self.assertEqual(len(hooks), 2)  # completed frame was not detected again
        self.assertNotIn(completed_key, resumed['groups'][0]['keys'])

    def test_tampered_frame_path_and_hash_are_rejected_before_model_work(self):
        runner = self.runtime.SeriesRunner(self.store, {'base': self.base})
        plan = runner.plan(self.frames[:1], mode='reuse')
        group = plan['groups'][0]
        request = self.runtime.build_group_request(self.store, plan, group)
        frame_id = self.frames[0]['id']
        tampered = deepcopy(request)
        tampered['frames'][frame_id]['relative_path'] = '../outside.png'
        report = stage_worker.run_request(tampered)
        self.assertFalse(report['complete'])
        self.assertFalse(report['ok'])
        self.assertIn('error', report)
        self.assertEqual(self.store.lookup(group['keys'][0])['status'], 'missing')
        wrong_hash = deepcopy(request)
        wrong_hash['frames'][frame_id]['image_sha256'] = '0' * 64
        report = stage_worker.run_request(wrong_hash)
        self.assertFalse(report['complete'])
        self.assertFalse(report['ok'])
        self.assertEqual(self.store.lookup(group['keys'][0])['status'], 'missing')

    def test_memory_violation_stop_is_reported_and_tree_is_cleaned(self):
        log = self.root / 'memory.jsonl'

        class TriggeredTelemetry:
            def available_bytes(self):
                return 1000 * MIB

            def tree_sample(self, root_pid):
                triggered = any(row.get('event') == 'grandchild'
                                for row in read_events(log))
                value = (2 if triggered else 1) * MIB
                return {'rss_bytes': value, 'private_bytes': value}

        limits = LowRamLimits(reserve_mib=0, tree_limit_mib=1, poll_seconds=0.01)
        runner = self.runner(
            {'base': self.base}, log_path=log, timeout=30, limits=limits,
            monitor_factory=lambda lim: LowRamMonitor(
                lim, platform='win32', telemetry=TriggeredTelemetry()),
            env_extra={'WDV3_TEST_SLEEP_MODE': 'all', 'WDV3_TEST_SLEEP_SECONDS': 5,
                       'WDV3_TEST_GRANDCHILD': 1})
        result = runner.run(self.frames, mode='reuse', assemble=False)
        self.assertFalse(result['complete'])
        self.assertEqual(result['issues'][0]['reason'], 'private_limit_exceeded')
        report = result['groups'][0]['report']
        self.assertEqual(report['stop_reason'], 'private_limit_exceeded')
        events = read_events(log)
        pids = {row['pid'] for row in events if row['event'] == 'start'}
        pids.update(row['child_pid'] for row in events if row['event'] == 'grandchild')
        self.assertEqual(len(pids), 2)
        for pid in pids:
            self.assertFalse(pid_alive(pid), f'pid {pid} leaked after memory stop')


if __name__ == '__main__':
    unittest.main()
