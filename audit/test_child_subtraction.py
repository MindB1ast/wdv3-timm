"""Replay deterministic parent/child evidence without loading model weights."""
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from audit.test_cascade_tags import tags, pipeline, Bundle, fixture
from audit.test_nested_detectors import nested, stack, detect, cascade, runtime
from audit.run_region_filter_regressions import forbid_inference
from wdv3_comfy_test import comfy_reports, comfy_export
from wdv3_comfy_test.Scripts import model


def detectors(route):
    face = stack('face', nested.child_settings(
        tag_route='subtract_from_parent' if route == 'subtract_from_parent' else 'separate'))
    return stack('person', nested.child_settings(
        face, tag_route='merge_to_parent' if route == 'merge_to_parent' else 'separate'))


def demo_evidence():
    with patch.object(cascade, 'DetectorAdapters', return_value=detect), \
            Image.new('RGB', (20, 12), 'white') as image:
        data = pipeline.collect([image], runtime(), detectors=detectors('separate')).data()
    frame = data['frames'][0]
    frame['full_image'].update(general={'scene': .9}, character={})
    for parent in frame['detectors']['person']:
        parent.update(general={'shirt': .9, 'blue_eyes': .8, 'open_mouth': .7}, character={})
    a, b = frame['detectors']['person/face']
    a.update(general={'blue_eyes': .95, 'open_mouth': .85, 'smile': .75}, character={})
    b.update(general={'blue_eyes': .1}, character={})
    return Bundle.pack('evidence', data)


def replay(evidence, route):
    local = pipeline.filter_tag_sets(evidence, configs=detectors(route)[0])
    return pipeline.merge_tag_sets(local)


class SubtractionTests(unittest.TestCase):
    def test_inspect_saved_evidence_and_export_without_loaders(self):
        with TemporaryDirectory() as work, ExitStack() as guard:
            path = Path(work) / 'evidence.json'
            path.write_text(demo_evidence().to_json(), encoding='utf8')
            forbid_inference(guard, pipeline, model)
            result = replay(Bundle.from_json(path.read_text(encoding='utf8')), 'subtract_from_parent')
            report = comfy_reports.make_report(result)
            preview = comfy_reports.preview_report(report, work)[0][0]['detail']
            paths = comfy_reports.export_report(report, work)
            exported = json.loads(Path(paths['json']).read_bytes())['frames'][0]
            self.assertIn('subtract_from_parent', Path(paths['html']).read_text(encoding='utf8'))
            for frame in (preview, exported, json.loads(pipeline.outputs(result)[1][0])):
                parent = frame['detectors']['person'][0]
                face = frame['detectors']['person/face'][0]
                self.assertEqual(parent['general']['blue_eyes'], .8)
                self.assertNotIn('blue_eyes', parent['aggregate']['general'])
                event = next(e for e in parent['route_history'] if e['tag'] == 'blue_eyes')
                self.assertEqual(event['receiver'], parent['region_uid'])
                self.assertEqual(event['witnesses'], [dict(source='person/face', region_uid=face['region_uid'],
                    score=.95, path=[face['region_uid'], parent['region_uid']])])
            compact = comfy_export.compact_region_result(preview, include_history=True, include_aggregate=True)
            row = next(r for r in compact['regions'] if r['region_uid'] == parent['region_uid'])
            self.assertEqual(row['route_history'], parent['route_history'])
            self.assertEqual(row['aggregate']['general'], ['shirt'])

    def test_compare_three_routes_on_same_evidence(self):
        evidence = demo_evidence()
        own = {'shirt': .9, 'blue_eyes': .8, 'open_mouth': .7}
        child = {'blue_eyes': .95, 'open_mouth': .85, 'smile': .75}
        with patch.object(cascade, 'DetectorAdapters', side_effect=AssertionError('unexpected inference')):
            for mode, expected in [('separate', own), ('merge_to_parent', {**own, **child}),
                                   ('subtract_from_parent', {'shirt': .9})]:
                result = replay(evidence, mode)
                frame = json.loads(pipeline.outputs(result)[1][0])
                a, b = frame['detectors']['person']
                face, empty = frame['detectors']['person/face']
                self.assertEqual(face['parent_region_uid'], a['region_uid'])
                self.assertEqual(empty['parent_region_uid'], b['region_uid'])
                self.assertEqual(a['general'], own)
                self.assertEqual(a['aggregate']['general'], expected)
                self.assertEqual(face['aggregate']['general'], child)
                self.assertEqual(b['aggregate']['general'], own)
                self.assertEqual(empty['aggregate']['general'], {})
                self.assertEqual(empty['raw_scores']['general'], {'blue_eyes': .1})
                self.assertEqual(b['route_history'], [])

    def test_three_levels_only_final_child_tags_are_subtracted(self):
        data = fixture().data()
        frame = data['frames'][0]
        for stage in frame['cascade']['plan']['stages'][1:]:
            stage['tag_route'] = 'subtract_from_parent'
        for name in ('body', 'face', 'eyes'):
            frame['detectors'][name][0].update(general={'blue_eyes': .8}, character={})
        frame['detectors']['body'][0]['general'].update(hair=.7, long_hair=.8)
        frame['detectors']['face'][0]['general']['hair'] = .9
        routed = tags.route_cascade_tags(pipeline.filter_tag_sets(Bundle.pack('evidence', data)))
        rows = routed['frames'][0]['detectors']
        self.assertEqual(rows['face'][0]['aggregate']['general'], {'hair': .9})
        self.assertEqual(rows['body'][0]['aggregate']['general'], {'blue_eyes': .8, 'long_hair': .8})

    def test_all_witnesses_mixed_siblings_character_and_repeat(self):
        from audit.test_cascade import stage, plan
        from audit.test_cascade_runtime import scores
        value = plan(stage('body'), stage('detail', 'body', tag_route='merge_to_parent'),
                     stage('face', 'body', tag_route='subtract_from_parent'))
        value['stages'][2]['detector']['model_path'] = 'face.pt'
        def find(images, s):
            boxes = [[0, 0, 4, 4], [4, 0, 8, 4]] if s.stage_id == 'face' else [[0, 0, 8, 8]]
            return [[dict(bbox=box, confidence=.9) for box in boxes]]
        with Image.new('RGB', (8, 8)) as image:
            data = cascade.collect_cascade([image], runtime(), value, detect=find, score=scores).data()
        rows = data['frames'][0]['detectors']
        rows['body'][0].update(general={'shirt': .9, 'hero': .8}, character={'hero': .9})
        rows['detail'][0]['general'] = {'blue_eyes': .95}
        for face, score in zip(rows['face'], (.7, .8), strict=True):
            face.update(general={'blue_eyes': score, 'missing': .9}, character={'hero': .94})
        local = pipeline.filter_tag_sets(Bundle.pack('evidence', data))
        routed = tags.route_cascade_tags(local)
        parent = routed['frames'][0]['detectors']['body'][0]
        aggregate = parent['aggregate']
        self.assertEqual(aggregate['general'], {'shirt': .9, 'hero': .8})
        self.assertEqual(aggregate['character'], {})
        self.assertNotIn('blue_eyes', aggregate['origin_candidates']['general'])
        self.assertEqual(aggregate['decisions']['general']['blue_eyes']['status'], 'rejected')
        for key in ('general', 'character', 'ratings', 'raw_scores', 'bbox', 'decisions'):
            self.assertEqual(parent[key], local['frames'][0]['detectors']['body'][0][key])
        removed = {e['tag']: e for e in parent['route_history'] if e['status'] == 'removed'}
        self.assertEqual(set(removed), {'hero', 'blue_eyes'})
        event = removed['blue_eyes']
        self.assertEqual((event['receiver'], event['before'], event['after']), (parent['region_uid'], .95, None))
        self.assertEqual(event['removed_candidates'][0]['origin_source'], 'detail')
        self.assertEqual({w['region_uid']: w['score'] for w in event['witnesses']},
                         {f['region_uid']: f['general']['blue_eyes'] for f in rows['face']})
        self.assertEqual(routed, tags.route_cascade_tags(routed))
        reverse = local.data()
        reverse['frames'][0]['detectors']['face'].reverse()
        again = tags.route_cascade_tags(Bundle.pack('tag_sets', reverse))
        self.assertEqual(parent, again['frames'][0]['detectors']['body'][0])

    def test_caption_replay_and_route_conflict(self):
        evidence = demo_evidence()
        result = replay(evidence, 'subtract_from_parent')
        frame = result['frames'][0]
        self.assertIn('blue_eyes', frame['merged_tags']['caption'])
        self.assertEqual(frame['merged_tags']['provenance']['blue_eyes']['origin_region_uid'],
                         frame['detectors']['person/face'][0]['region_uid'])
        again = pipeline.merge_results(result, result)
        self.assertEqual(again['frames'][0]['detectors'], frame['detectors'])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            pipeline.merge_results(result, replay(evidence, 'separate'))


def demo():
    """Write observed results separately from the fixed assertions above."""
    root = Path('temp/child-subtraction')
    root.mkdir(parents=True, exist_ok=True)
    evidence = demo_evidence()
    lines = ['# Человек → лицо: результаты теста', '',
             'Два человека в одном кадре. Оценки заданы для проверки, порог 0,35.',
             'У первого лица blue_eyes = 0,95, у второго — 0,10.', '',
             '| Режим | Человек №1 | Лицо №1 | Человек №2 |',
             '|---|---|---|---|']
    for mode in ('separate', 'merge_to_parent', 'subtract_from_parent'):
        result = replay(evidence, mode)
        encoded = pipeline.outputs(result)[1][0]
        (root / f'{mode}.json').write_text(encoded, encoding='utf8')
        frame = json.loads(encoded)
        a, b = frame['detectors']['person']
        face = frame['detectors']['person/face'][0]
        labels = ['`, `'.join(sorted(r['aggregate']['general'])) for r in (a, face, b)]
        lines.append(f'| [{mode}]({mode}.json) | `{labels[0]}` | `{labels[1]}` | `{labels[2]}` |')
        print(mode, '->', a['aggregate']['caption'])
    lines.extend(['', '## Что вычтено у первого человека', ''])
    for event in a['route_history']:
        for witness in event['witnesses']:
            lines.append(f"- `{event['tag']}`: у человека {event['before']:.0%}, "
                         f"у лица {witness['score']:.0%}. Тег остаётся у лица.")
    lines.extend(['', 'Общий caption: `' + frame['merged_tags']['caption'] + '`.'])
    (root / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print(root / 'comparison.md')


if __name__ == '__main__':
    if not unittest.main(exit=False).result.wasSuccessful():
        raise SystemExit(1)
    demo()
