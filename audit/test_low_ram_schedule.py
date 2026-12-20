"""Loader-free group planning and streaming store tests for low-RAM scheduling."""

from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from Scripts.artifact_store import ArtifactStore
from Scripts.inference_plan import (Stage, cascade_stages, file_digest, pixel_identity,
                                    plan, plan_groups)
from Scripts.stage_worker import launch_group_process
from Scripts.workflow_api import runtime_module


def pinned(name):
    return {'identity': {'weights_sha256': name}}


class PlanGroupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        self.store = ArtifactStore(Path(self.temp.name))
        self.wd = pinned('wd-v1')
        self.yolo = pinned('yolo-v1')
        self.sam = pinned('sam-v1')

    def geometry(self, kind, source, model, **geometry):
        defaults = {'yolo': dict(confidence=.25, classes=[0]),
                    'sam': dict(prompt='person', confidence=.5, mask_threshold=.5,
                                min_mask_area_px=1, max_regions=4)}[kind]
        defaults.update(geometry)
        return Stage(kind + '_geometry', {'pixels': 'frame-1', 'geometry': defaults},
                     source=source, image_id='frame-1', model=model)

    def test_identical_keys_deduplicated_and_wd_full_crop_share_stage(self):
        full = Stage('wd_full', {'pixels': 'frame-1'}, image_id='frame-1', model=self.wd)
        crop = Stage('wd_crop', {'pixels': 'crop-1', 'crop_policy': 1},
                     image_id='frame-1', model=self.wd)
        yolo = self.geometry('yolo', 'body', self.yolo)
        sam = self.geometry('sam', 'parts', self.sam)
        stages = [full, yolo, sam, full, crop]
        uses = {full.key: [('frame-1', 'base'), ('frame-1', 'repeat')]}
        result = plan_groups(self.store, stages, uses=uses)
        self.assertFalse(result['ready'])
        self.assertEqual(len(result['actions']), 4)
        self.assertIn(full.key, result['shared'])
        self.assertEqual(result['estimated_calls'],
                         dict(wd_full=1, wd_crop=1, yolo_geometry=1, sam_geometry=1))
        self.assertEqual([g['loader'] for g in result['groups']], ['yolo', 'sam', 'wd'])
        wd_group = result['groups'][-1]
        self.assertEqual(set(wd_group['stages']), {'wd_full', 'wd_crop'})
        self.assertEqual(set(wd_group['keys']), {full.key, crop.key})
        self.assertEqual(wd_group['keys'].count(full.key), 1)
        for group in result['groups']:
            self.assertEqual(len(group['keys']), len(set(group['keys'])))

    def test_confidence_classes_and_prompt_change_keys_but_share_model(self):
        body = self.geometry('yolo', 'body', self.yolo)
        confident = self.geometry('yolo', 'body', self.yolo, confidence=.8)
        classes = self.geometry('yolo', 'body', self.yolo, classes=[1, 2])
        self.assertEqual(len({body.key, confident.key, classes.key}), 3)
        self.assertEqual(plan(self.store, [body])['actions'][0]['computation_key'], body.key)
        self.assertEqual(plan(self.store, [confident])['actions'][0]['computation_key'], confident.key)
        sam = self.geometry('sam', 'parts', self.sam)
        reprompt = self.geometry('sam', 'parts', self.sam, prompt='hair bow')
        self.assertNotEqual(sam.key, reprompt.key)
        other = self.geometry('sam', 'parts', pinned('sam-v2'))
        self.assertNotEqual(other.key, sam.key)
        result = plan_groups(self.store, [body, confident, classes, sam, reprompt, other])
        self.assertFalse(result['ready'])
        groups = result['groups']
        # Same YOLO weights at one level: one group with three distinct keys.
        yolo_groups = [g for g in groups if g['loader'] == 'yolo']
        self.assertEqual(len(yolo_groups), 1)
        self.assertEqual(set(yolo_groups[0]['keys']), {body.key, confident.key, classes.key})
        sam_groups = [g for g in groups if g['loader'] == 'sam']
        self.assertEqual(len(sam_groups), 2)
        grouped_keys = [key for g in sam_groups for key in g['keys']]
        self.assertEqual(set(grouped_keys), {sam.key, reprompt.key, other.key})
        # Changing only a query keeps the same model group as the original query.
        same_model = [g for g in sam_groups if set(g['keys']) >= {sam.key, reprompt.key}]
        self.assertEqual(len(same_model), 1)
        self.assertEqual(result['estimated_calls'],
                         dict(wd_full=0, wd_crop=0, yolo_geometry=3, sam_geometry=3))

    def test_cascade_empty_parent_is_skipped_without_group(self):
        cascade = {'schema_version': 1, 'stages': [
            {'stage_id': 'person', 'parent_stage': None, 'kind': 'yolo',
             'detector': {'model_path': 'person.pt', 'confidence': .3, 'classes': [0]}},
            {'stage_id': 'face', 'parent_stage': 'person', 'kind': 'yolo',
             'detector': {'model_path': 'face.pt', 'confidence': .5, 'classes': [0]}},
        ]}
        specs = {'person': self.yolo, 'face': pinned('face-v1')}
        stages = cascade_stages('frame-1', 'pixels-1', cascade, specs)
        self.assertEqual(len(stages), 2)
        parent, child = stages
        self.assertEqual(child.dependencies, (parent.key,))
        cold = plan_groups(self.store, stages)
        self.assertFalse(cold['ready'])
        self.assertEqual(len(cold['groups']), 1)
        self.assertEqual(cold['groups'][0]['keys'], [parent.key])
        child_action = next(a for a in cold['actions'] if a['computation_key'] == child.key)
        self.assertEqual(child_action['status'], 'deferred')
        self.assertEqual(child_action['reason'], 'dependency_pending')
        self.assertEqual(cold['estimated_calls']['yolo_geometry'], 1)
        self.assertEqual(len(cold['deferred']), 1)

        claim = self.store.claim(parent.key)
        ref = self.store.publish(claim, 'yolo_geometry', {'regions': []})
        empty = plan_groups(self.store, stages)
        self.assertTrue(empty['ready'])
        parent_action = next(a for a in empty['actions'] if a['computation_key'] == parent.key)
        child_action = next(a for a in empty['actions'] if a['computation_key'] == child.key)
        self.assertEqual(parent_action['status'], 'reused')
        self.assertEqual(parent_action['artifact_id'], ref)
        self.assertEqual(child_action['status'], 'skipped')
        self.assertEqual(child_action['reason'], 'no_parent_regions')
        self.assertEqual(empty['groups'], [])
        self.assertEqual(empty['estimated_calls']['yolo_geometry'], 0)

        # A non-empty parent unlocks the child model pass at the next level.
        other_stages = cascade_stages('frame-2', 'pixels-2', cascade, specs)
        other_parent, other_child = other_stages
        claim = self.store.claim(other_parent.key)
        self.store.publish(claim, 'yolo_geometry', {'regions': [
            {'region_id': 0, 'bbox': [1, 1, 4, 4]}]})
        unlocked = plan_groups(self.store, other_stages)
        self.assertEqual([g['loader'] for g in unlocked['groups']], ['yolo'])
        self.assertEqual(unlocked['groups'][0]['keys'], [other_child.key])
        child_action = next(a for a in unlocked['actions']
                            if a['computation_key'] == other_child.key)
        self.assertEqual(child_action['level'], 1)
        self.assertNotEqual(other_child.key, child.key)
        self.assertTrue(child_action['model_key'])
        parent_action = next(a for a in cold['actions'] if a['computation_key'] == parent.key)
        self.assertNotEqual(child_action['model_key'], parent_action['model_key'])

    def test_deferred_crops_do_not_invent_keys(self):
        body = self.geometry('yolo', 'body', self.yolo)
        full = Stage('wd_full', {'pixels': 'frame-1'}, image_id='frame-1', model=self.wd)
        deferred = [dict(stage='wd_crop', source='body', image_id='frame-1',
                         reason='geometry_not_available')]
        result = plan_groups(self.store, [body, full], deferred=deferred)
        self.assertFalse(result['ready'])
        self.assertEqual(result['deferred'], deferred)
        self.assertEqual(result['estimated_calls']['wd_crop'], 0)
        self.assertNotIn('wd_crop', [stage for group in result['groups']
                                     for stage in group['stages']])
        self.assertTrue(any(group['loader'] == 'yolo' for group in result['groups']))

    def test_refresh_once_and_reuse_only_hides_actionable_groups(self):
        body = self.geometry('yolo', 'body', self.yolo)
        full = Stage('wd_full', {'pixels': 'frame-1'}, image_id='frame-1', model=self.wd)
        claim = self.store.claim(body.key)
        self.store.publish(claim, 'yolo_geometry', {'regions': []})
        claim = self.store.claim(full.key)
        self.store.publish(claim, 'wd_full', {'general': {}, 'character': {}, 'ratings': {}})
        ready = plan_groups(self.store, [body, full], mode='reuse_only')
        self.assertTrue(ready['ready'])
        self.assertEqual(ready['groups'], [])
        refreshed = plan_groups(self.store, [body, full], mode='refresh', refresh=['body'])
        self.assertEqual([g['loader'] for g in refreshed['groups']], ['yolo'])
        self.assertEqual(refreshed['groups'][0]['keys'], [body.key])
        self.assertEqual(len(refreshed['missing']), 1)
        only = plan_groups(self.store, [body, full], mode='reuse_only')
        self.assertEqual(only['groups'], [])
        # refresh deduplicates identical stages in one plan
        duplicate = plan_groups(self.store, [body, body, full], mode='refresh',
                                refresh=['body'])
        self.assertEqual(duplicate['groups'][0]['keys'], [body.key])


class Metrics:
    def __init__(self):
        self.wd_inputs = 0
        self.yolo_calls = 0
        self.sam_calls = 0
        self.loaded = set()
        self.loads = {'wd': 0, 'yolo': 0, 'sam': 0}

    def reset_group(self):
        self.loaded = set()

    def touch(self, kind):
        if kind not in self.loaded:
            self.loaded.add(kind)
            self.loads[kind] += 1

    def wd(self, images):
        self.touch('wd')
        self.wd_inputs += len(images)
        import hashlib
        rows = []
        for image in images:
            value = int(hashlib.sha256(image.tobytes()).hexdigest()[:6], 16)
            rows.append({'general': {'bow': round(.2 + (value % 50) / 100, 4),
                                     'ribbon': round(.1 + (value % 30) / 100, 4)},
                         'character': {}, 'ratings': {'safe': .9}})
        return rows

    def yolo(self, image, source):
        self.touch('yolo')
        self.yolo_calls += 1
        width, height = image.size
        return {'regions': [{'bbox': [1, 1, width - 1, height - 1], 'class_id': 0,
                             'confidence': .9}]}

    def sam(self, image, source):
        self.touch('sam')
        self.sam_calls += 1
        width, height = image.size
        return {'regions': [{'bbox': [2, 2, width - 2, height - 2],
                             'segmentation_score': .9}]}


class SeriesStreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        dataset = root / 'frames'
        dataset.mkdir()
        self.paths = []
        for index, first in enumerate(('red', 'green', 'blue'), 1):
            path = dataset / f'frame-{index:02d}.png'
            with Image.new('RGB', (12, 10), first) as image:
                image.paste('white', (2 + index, 2, 5 + index, 5))
                image.save(path)
            self.paths.append(path)
        self.store = ArtifactStore(dataset, root / 'artifacts')
        self.frames = [dict(id=path.name, relative_path=path.name,
                            image_sha256=file_digest(path)) for path in self.paths]
        self.wd = {'identity': {'weights_sha256': 'wd-v1'}}
        self.yolo = {'identity': {'weights_sha256': 'yolo-v1'}}
        self.sam_model = {'identity': {'weights_sha256': 'sam-v1'}}
        self.base = dict(schema_version=1, wd=deepcopy(self.wd), sources=[])
        self.regional = dict(
            schema_version=1, wd=deepcopy(self.wd),
            sources=[dict(kind='yolo', name='body', confidence=.3, classes=[0],
                          model=deepcopy(self.yolo))])
        self.padded = deepcopy(self.regional)
        self.padded['sources'][0]['rules'] = {'wd_view': {
            'schema_version': 1, 'edge_policy': 'redistribute', 'padding_unit': 'px',
            'padding_value': 2, 'background_rgb': [255, 255, 255]}}
        self.with_sam = dict(
            schema_version=1, wd=deepcopy(self.wd),
            sources=[dict(kind='yolo', name='body', confidence=.3, classes=[0],
                          model=deepcopy(self.yolo)),
                     dict(kind='sam', name='parts', confidence=.5, prompt='person',
                          model=deepcopy(self.sam_model))])
        self.runtime = runtime_module()

    def runner(self, variants, metrics=None, group_runner=None):
        hooks = None
        if metrics is not None:
            hooks = {'wd': metrics.wd, 'yolo': metrics.yolo, 'sam': metrics.sam}
        return self.runtime.SeriesRunner(
            self.store, variants, hooks=hooks, group_runner=group_runner)

    def test_cold_plan_groups_models_levels_and_deferred_crops(self):
        forbidden = Metrics()
        runner = self.runner({'base': self.base, 'regional': self.regional}, forbidden)
        plan = runner.plan(self.frames, mode='reuse')
        self.assertFalse(plan['ready'])
        self.assertEqual([group['loader'] for group in plan['groups']], ['yolo', 'wd'])
        self.assertEqual(plan['estimated_calls']['yolo_geometry'], 3)
        self.assertEqual(plan['estimated_calls']['wd_full'], 3)
        self.assertEqual(plan['estimated_calls']['wd_crop'], 0)
        self.assertEqual(len(plan['deferred']), 3)
        self.assertTrue(all(row['stage'] == 'wd_crop' for row in plan['deferred']))
        self.assertFalse(any(a['stage'] == 'wd_crop' for a in plan['actions']))
        self.assertEqual(forbidden.wd_inputs + forbidden.yolo_calls + forbidden.sam_calls, 0)
        json.dumps(plan)
        request = self.runtime.build_group_request(self.store, plan, plan['groups'][0])
        json.dumps(request)
        self.assertNotIn('image_png', json.dumps(request))
        self.assertEqual(forbidden.wd_inputs + forbidden.yolo_calls + forbidden.sam_calls, 0)

    def test_cold_streaming_one_group_per_model_and_no_repeated_detection(self):
        metrics = Metrics()
        active = [False]

        def group_runner(request):
            self.assertFalse(active[0], 'model groups must not overlap')
            active[0] = True
            metrics.reset_group()
            try:
                return self.runtime.run_group_request(
                    request, store=self.store,
                    hooks={'wd': metrics.wd, 'yolo': metrics.yolo, 'sam': metrics.sam})
            finally:
                active[0] = False

        variants = {'base': self.base, 'regional': self.regional,
                    'repeat': deepcopy(self.regional)}
        runner = self.runner(variants, group_runner=group_runner)
        result = runner.run(self.frames, mode='reuse')
        self.assertTrue(result['complete'], result['issues'])
        self.assertEqual([row['loader'] for row in result['groups']], ['yolo', 'wd'])
        self.assertEqual(metrics.yolo_calls, 3)
        self.assertEqual(metrics.wd_inputs, 6)  # 3 full images + 3 body crops
        self.assertEqual(metrics.loads, {'wd': 1, 'yolo': 1, 'sam': 0})
        self.assertEqual(result['geometry_attempts'], {'body': 3})
        for frame in self.frames:
            fid = frame['id']
            refs = result['evidence'][fid]
            self.assertIsNotNone(refs['base'])
            self.assertIsNotNone(refs['regional'])
            self.assertEqual(refs['regional'], refs['repeat'])
            self.assertTrue(result['assembly'][fid]['regional']['complete'])

        # Full cache: reuse and reuse_only do zero model work and keep refs.
        forbidden = Metrics()
        empty_runner = self.runner(variants, forbidden)
        for mode in ('reuse', 'reuse_only'):
            again = empty_runner.run(self.frames, mode=mode)
            self.assertTrue(again['complete'], again['issues'])
            self.assertEqual(again['groups'], [])
            self.assertEqual(again['plan']['groups'], [])
            self.assertEqual(forbidden.wd_inputs + forbidden.yolo_calls + forbidden.sam_calls, 0)
            for frame in self.frames:
                fid = frame['id']
                self.assertEqual(again['evidence'][fid]['regional'],
                                 result['evidence'][fid]['regional'])
                self.assertEqual(again['evidence'][fid]['base'], result['evidence'][fid]['base'])

        # The group request is executable in a separate process once complete.
        group_row = result['groups'][-1]
        request = self.runtime.build_group_request(
            self.store, result['plan'], group_row, frames=self.frames)
        self.assertEqual(request['group']['loader'], 'wd')
        self.assertEqual(request['actions'][0]['frame_id'], self.frames[0]['id'])
        process_report = launch_group_process(request)
        self.assertTrue(process_report['complete'])
        self.assertNotEqual(process_report['pid'], os.getpid())
        self.assertEqual(sum(process_report['counters'].values()), 0)

    def test_sam_order_and_reuse_only_missing_keys(self):
        metrics = Metrics()
        variants = {'with_sam': self.with_sam}
        incompleterunner = self.runner(variants, Metrics())
        incomplete = incompleterunner.run(self.frames, mode='reuse_only')
        self.assertFalse(incomplete['complete'])
        self.assertEqual(incomplete['groups'], [])
        self.assertTrue(incomplete['plan']['missing'])
        self.assertTrue(incomplete['plan']['deferred'])
        self.assertIsNone(incomplete['evidence'][self.frames[0]['id']]['with_sam'])
        runner = self.runner(variants, metrics)
        result = runner.run(self.frames, mode='reuse')
        self.assertTrue(result['complete'], result['issues'])
        self.assertEqual([row['loader'] for row in result['groups']], ['yolo', 'sam', 'wd'])
        self.assertEqual(metrics.yolo_calls, 3)
        self.assertEqual(metrics.sam_calls, 3)
        self.assertEqual(metrics.wd_inputs, 9)  # full + body + sam crop per frame
        reused = self.runner(variants, Metrics()).run(self.frames, mode='reuse_only')
        self.assertTrue(reused['complete'])
        self.assertEqual(reused['groups'], [])

    def test_padding_creates_only_new_crop_keys_without_detection(self):
        runner = self.runner({'regional': self.regional}, Metrics())
        first = runner.run(self.frames, mode='reuse')
        self.assertTrue(first['complete'], first['issues'])
        metrics = Metrics()
        padded_runner = self.runner({'padded': self.padded}, metrics)
        padded_plan = padded_runner.plan(self.frames, mode='reuse')
        self.assertEqual(padded_plan['estimated_calls']['yolo_geometry'], 0)
        self.assertEqual(padded_plan['estimated_calls']['wd_full'], 0)
        self.assertEqual(padded_plan['estimated_calls']['wd_crop'], 3)
        self.assertEqual(padded_plan['deferred'], [])
        padded = padded_runner.run(self.frames, mode='reuse')
        self.assertTrue(padded['complete'], padded['issues'])
        self.assertEqual(metrics.yolo_calls, 0)
        self.assertEqual(metrics.wd_inputs, 3)
        self.assertEqual([row['loader'] for row in padded['groups']], ['wd'])
        # Crop view used the padded window; verify via reassembled evidence rows.
        for frame in self.frames:
            fid = frame['id']
            report = padded['assembly'][fid]['padded']
            self.assertTrue(report['complete'])
            evidence_record = self.store.load(padded['evidence'][fid]['padded'])
            frame_data = evidence_record['payload']['evidence']['frames'][0]
            row = frame_data['detectors']['body'][0]
            self.assertEqual(row['view']['padding_px'], [2, 2])
        again = self.runner({'padded': self.padded}, Metrics()).run(
            self.frames, mode='reuse')
        self.assertTrue(again['complete'])
        self.assertEqual(again['groups'], [])

    def test_refresh_recomputes_requested_stage_once_and_corrupt_recovery(self):
        variants = {'base': self.base, 'regional': self.regional}
        runner = self.runner(variants, Metrics())
        baseline = runner.run(self.frames, mode='reuse')
        self.assertTrue(baseline['complete'], baseline['issues'])
        yolo_key = next(a['computation_key'] for a in baseline['plan']['actions']
                        if a['stage'] == 'yolo_geometry')
        crop_keys = [a['computation_key'] for a in baseline['plan']['actions']
                     if a['stage'] == 'wd_crop']
        self.assertTrue(yolo_key and crop_keys)

        # Refresh the geometry stage once across frames and shared variants.
        metrics = Metrics()
        refreshed = self.runner(variants, metrics).run(
            self.frames, mode='refresh', refresh=['yolo_geometry'])
        self.assertTrue(refreshed['complete'], refreshed['issues'])
        self.assertEqual([row['loader'] for row in refreshed['groups']], ['yolo'])
        self.assertEqual(metrics.yolo_calls, 3)
        self.assertEqual(metrics.wd_inputs, 0)

        # Refresh crops once (deduplicated across shared variants), not full.
        metrics = Metrics()
        crop_refresh = self.runner(variants, metrics).run(
            self.frames, mode='refresh', refresh=['wd_crop'])
        self.assertTrue(crop_refresh['complete'], crop_refresh['issues'])
        self.assertEqual([row['loader'] for row in crop_refresh['groups']], ['wd'])
        self.assertEqual(metrics.yolo_calls, 0)
        self.assertEqual(metrics.wd_inputs, 3)
        self.assertEqual(len(crop_keys), 3)

        # Corrupt one crop artifact: reuse_only rejects it without inference.
        hit = self.store.lookup(crop_keys[0])
        self.assertEqual(hit['status'], 'reused')
        self.store.blob_path(hit['artifact_id']).write_bytes(b'corrupt')
        forbidden = Metrics()
        denied = self.runner(variants, forbidden).run(self.frames, mode='reuse_only')
        self.assertFalse(denied['complete'])
        self.assertEqual(denied['groups'], [])
        self.assertIn(crop_keys[0], [row['computation_key'] for row in denied['plan']['missing']])
        self.assertEqual(forbidden.wd_inputs + forbidden.yolo_calls + forbidden.sam_calls, 0)

        metrics = Metrics()
        repaired = self.runner(variants, metrics).run(self.frames, mode='reuse')
        self.assertTrue(repaired['complete'], repaired['issues'])
        self.assertEqual([row['loader'] for row in repaired['groups']], ['wd'])
        self.assertEqual(metrics.wd_inputs, 1)
        self.assertEqual(metrics.yolo_calls, 0)
        for frame in self.frames:
            fid = frame['id']
            self.assertTrue(repaired['assembly'][fid]['regional']['complete'])


class ExecutorSeriesTests(unittest.TestCase):
    def setUp(self):
        from Scripts.optimizer_executor import CandidateExecutor
        self.CandidateExecutor = CandidateExecutor
        self.temp = tempfile.TemporaryDirectory(dir='temp')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        dataset = root / 'search'
        dataset.mkdir()
        self.paths = []
        for index, colors in enumerate((('red', 'green'), ('green', 'blue'),
                                        ('blue', 'red')), 1):
            path = dataset / f'frame-{index:02d}.png'
            with Image.new('RGB', (12, 10), colors[0]) as image:
                image.paste(colors[1], (index, 1, 4 + index, 4))
                image.save(path)
            self.paths.append(path)
        self.frames = [{'id': path.name, 'image_sha256': file_digest(path)}
                       for path in self.paths]
        self.store = ArtifactStore(dataset, root / 'artifacts')
        wd_dir = root / 'wd'
        wd_dir.mkdir()
        (wd_dir / 'model.safetensors').write_bytes(b'fixture WD weights')
        (wd_dir / 'selected_tags.csv').write_text(
            'name,category\nbow,0\nribbon,0\nsafe,9\n', encoding='utf-8')
        (wd_dir / 'config.json').write_text(json.dumps({
            'num_classes': 3,
            'pretrained_cfg': {'input_size': [3, 32, 32], 'mean': [.5] * 3,
                               'std': [.5] * 3, 'interpolation': 'bilinear'}}),
            encoding='utf-8')
        self.yolo = root / 'body.pt'
        self.yolo.write_bytes(b'fixture detector')
        profile = {
            'schema_version': 1, 'name': 'series', 'tagger': {'model': 'vit'},
            'full': {'gen_threshold': .6, 'char_threshold': .7},
            'detectors': [{'name': 'body', 'kind': 'yolo',
                           'model_path': self.yolo.name, 'confidence': .3,
                           'classes': [0], 'enabled': False}],
        }
        full = deepcopy(profile)
        regional = deepcopy(profile)
        regional['detectors'][0]['enabled'] = True
        threshold = deepcopy(full)
        threshold['full']['gen_threshold'] = .4
        padded = deepcopy(regional)
        padded['detectors'][0]['wd_view'] = {
            'edge_policy': 'redistribute', 'padding_unit': 'px',
            'padding_value': 1, 'background_rgb': [255, 255, 255]}
        confidence = deepcopy(regional)
        confidence['detectors'][0]['confidence'] = .8
        self.profiles = {'full': full, 'threshold': threshold,
                         'regional': regional, 'repeat': deepcopy(regional),
                         'padded': padded, 'confidence': confidence}
        self.metrics = Metrics()
        self.scores_inputs = []

        def score_wd(images):
            self.metrics.touch('wd')
            self.metrics.wd_inputs += len(images)
            import hashlib
            rows = []
            for image in images:
                value = int(hashlib.sha256(image.tobytes()).hexdigest()[:6], 16)
                rows.append({'general': {'bow': round(.5 + (value % 20) / 100, 4),
                                         'ribbon': round(.2 + (value % 15) / 100, 4)},
                             'character': {}, 'ratings': {'safe': .9}})
            return rows

        def yolo(image, source):
            self.metrics.touch('yolo')
            self.metrics.yolo_calls += 1
            width, height = image.size
            return {'regions': [{'bbox': [1, 1, width - 1, height - 1],
                                 'class_id': 0, 'confidence': .9}]}

        self.executor = self.CandidateExecutor(
            self.store, wd_models={'vit': wd_dir},
            yolo_models={self.yolo.name: self.yolo},
            hooks={'wd': score_wd, 'yolo': yolo})

    def test_series_plan_streams_shared_work_and_matches_existing_run(self):
        forbidden = Metrics()
        forbidden_executor = self.CandidateExecutor(
            self.store, wd_models=self.executor.wd_models,
            yolo_models=self.executor.yolo_models,
            hooks={'wd': forbidden.wd, 'yolo': forbidden.yolo})
        plan = forbidden_executor.plan_series(self.profiles, self.frames, mode='reuse')
        self.assertFalse(plan['ready'])
        self.assertEqual([g['loader'] for g in plan['groups']], ['yolo', 'wd'])
        self.assertEqual(plan['estimated_calls']['yolo_geometry'], 6)
        self.assertEqual(plan['estimated_calls']['wd_full'], 3)
        self.assertTrue(plan['deferred'])
        self.assertEqual(forbidden.wd_inputs + forbidden.yolo_calls, 0)
        json.dumps(plan)
        denied = forbidden_executor.run_series(self.profiles, self.frames, mode='reuse_only')
        self.assertFalse(denied['complete'])
        self.assertEqual(denied['plan']['groups'], [])
        self.assertEqual(forbidden.wd_inputs + forbidden.yolo_calls, 0)
        self.assertTrue(all(not row['complete'] for result in denied['results'].values()
                            for row in result['frames'].values()))

        series = self.executor.run_series(self.profiles, self.frames, mode='reuse')
        self.assertTrue(series['complete'], series['issues'])
        self.assertEqual(self.metrics.yolo_calls, 6)  # two confidence values × 3 frames
        self.assertEqual(self.metrics.wd_inputs, 9)  # 3 full + 3 plain crops + 3 padded crops
        self.assertEqual([row['loader'] for row in series['groups']], ['yolo', 'wd'])
        self.assertEqual(series['costs']['model_calls']['yolo_inference'], 6)
        self.assertEqual(series['costs']['model_calls']['wd_inference'], 9)
        for name in self.profiles:
            result = series['results'][name]
            self.assertTrue(result['complete'], (name, result['issues']))
            self.assertEqual(len(result['frames']), 3)
            # The existing per-variant path rebuilt from the same cache matches exactly.
            existing = self.executor.run(self.profiles[name], self.frames, mode='reuse_only')
            self.assertTrue(existing['complete'], existing['issues'])
            for frame in self.frames:
                fid = frame['id']
                row = result['frames'][fid]
                old = existing['frames'][fid]
                self.assertEqual(row['evidence_ref'], old['evidence_ref'])
                for field in ('merged_tags', 'geometry', 'regions', 'parity'):
                    self.assertEqual(row[field], old[field])
        self.assertEqual(
            series['results']['regional']['frames']['frame-01.png']['evidence_ref'],
            series['results']['repeat']['frames']['frame-01.png']['evidence_ref'])
        self.assertNotEqual(
            series['results']['regional']['frames']['frame-01.png']['evidence_ref'],
            series['results']['padded']['frames']['frame-01.png']['evidence_ref'])

        # Full cache repeat has zero calls and identical results.
        self.metrics = Metrics()
        repeat = self.CandidateExecutor(
            self.store, wd_models=self.executor.wd_models,
            yolo_models=self.executor.yolo_models,
            hooks={'wd': self.metrics.wd, 'yolo': self.metrics.yolo}).run_series(
                self.profiles, self.frames, mode='reuse_only')
        self.assertTrue(repeat['complete'], repeat['issues'])
        self.assertEqual(repeat['plan']['groups'], [])
        self.assertEqual(self.metrics.wd_inputs + self.metrics.yolo_calls, 0)
        self.assertEqual(sum(repeat['costs']['model_calls'].values()), 0)
        for name in self.profiles:
            for frame in self.frames:
                fid = frame['id']
                self.assertEqual(repeat['results'][name]['frames'][fid]['evidence_ref'],
                                 series['results'][name]['frames'][fid]['evidence_ref'])

        # Explicit refresh in the production executor path recomputes only the stage.
        refreshed_metrics = Metrics()
        refreshed = self.CandidateExecutor(
            self.store, wd_models=self.executor.wd_models,
            yolo_models=self.executor.yolo_models,
            hooks={'wd': refreshed_metrics.wd, 'yolo': refreshed_metrics.yolo}).run_series(
                {'regional': self.profiles['regional']}, self.frames,
                mode='refresh', refresh=['yolo_geometry'])
        self.assertTrue(refreshed['complete'], refreshed['issues'])
        self.assertEqual([row['loader'] for row in refreshed['groups']], ['yolo'])
        self.assertEqual(refreshed_metrics.yolo_calls, 3)
        self.assertEqual(refreshed_metrics.wd_inputs, 0)


if __name__ == '__main__':
    unittest.main()
