import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from Scripts import tag_review as review


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pic = self.root / 'a.png'
        Image.new('RGB', (12, 10)).save(self.pic)

    def test_labels(self):
        other = self.root / 'Normal'
        other.mkdir()
        (other / 'a.png').write_bytes(self.pic.read_bytes())
        self.pic.with_suffix('.txt').write_text('blue eyes, blue_eyes')
        neg = self.pic.with_suffix('.negative.txt')
        neg.write_text('blue_eyes')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            review.dataset(self.root, read_txt=True)
        neg.write_text('hat')
        data = review.dataset(self.root, read_txt=True)
        key = data['frames']['a.png']['key']
        self.assertEqual(len(data['labels']), 2)
        self.assertEqual(data['labels'][key]['positive'], ['blue_eyes'])
        self.assertEqual(data['labels'][key]['negative'], ['hat'])
        self.assertFalse(review.dataset(self.root)['labels'][key]['positive'])
        Image.new('RGB', (12, 10), 'red').save(self.pic)
        self.assertNotIn(key, review.dataset(self.root)['labels'])

    def test_packages(self):
        from hashlib import sha256
        data = review.dataset(self.root)
        file = self.root / 'one.package' / 'manifest.json'
        file.parent.mkdir()
        item = dict(schema_version=1, snapshot_id='s', image_key='k', image_size=[12,10],
                    image_digest=sha256(bytes(360)).hexdigest(), image_source=dict(dataset_relative_path='a.png'),
                    merged=dict(general={'blue eyes': .5}, ratings={'safe': .9}))
        def load():
            file.write_text(json.dumps(item))
            return review.packages(self.root, self.root, data)
        self.assertEqual(load()['a.png']['tags'], ['blue_eyes'])
        other = self.root / 'two.package'
        other.mkdir()
        (other / file.name).write_bytes(file.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            load()
        (other / file.name).unlink()
        for key, value in [('merged', None), ('image_digest','bad'), ('snapshot_id','')]:
            old = item[key]
            item[key] = value
            with self.assertRaises(ValueError):
                load()
            item[key] = old
        item['image_source']['dataset_relative_path'] = '../a.png'
        with self.assertRaisesRegex(ValueError, 'Outside'):
            load()

    def test_comparison(self):
        data = review.dataset(self.root)
        name = self.pic.name
        label = next(iter(data['labels'].values()))
        before = {name: dict(tags=['lost','fixed','removed','same'], regions=[{},{}])}
        after = {name: dict(tags=['restored','error','added','same','same'])}
        self.assertEqual(review.compare(data, after, before)['summary']['counts'], {'unchecked':7})
        label.update(positive=['lost','restored','same'], negative=['fixed','error'])
        result = review.compare(data, after, before)
        for r in result['rows']:
            self.assertEqual(r['status'], {'same':'correct','added':'unchecked',
                                            'removed':'unchecked'}.get(r['tag'], r['tag']))
        self.assertEqual(result['summary']['changed'], 1)
        self.assertEqual(review.compare(data, {}, before)['unmatched'], [name])
        single = review.compare(data, after)
        self.assertEqual(single['summary']['counts'], dict(correct=3, forbidden=1, missing=1, unchecked=1))
        self.assertTrue(all(r['old'] is None for r in single['rows']))

    def session(self):
        data = review.dataset(self.root)
        key = next(iter(data['labels']))
        report = review.compare(data, {'a.png':dict(tags=['hat'])})
        feedback = dict(schema=1, base=report['base'], comparison=report['comparison'], events=[
            dict(id='1', key=key, tag='hat', time='12:31', decision='later'),
            dict(id='2', key=key, tag='smile', time='12:32', decision='positive'),
            dict(id='3', key=key, tag='hat', time='12:33', decision='negative', previous='1')])
        return report, feedback, key

    def test_journal(self):
        report, feedback, key = self.session()
        result = review.apply_feedback(report, feedback)
        self.assertEqual(result['labels'][key]['positive'], ['smile'])
        self.assertEqual(result['labels'][key]['negative'], ['hat'])
        self.assertEqual(review.apply_feedback(report, feedback, result), result)
        feedback['events'][0]['decision'] = 'positive'
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            review.apply_feedback(report, feedback, result)
        feedback['events'] = [dict(feedback['events'][0], id='4')]
        with self.assertRaisesRegex(ValueError,'Stale'):
            review.apply_feedback(report, feedback, result)

    def test_release(self):
        from unittest.mock import patch
        report, feedback, key = self.session()
        store = self.root / 'versions'
        with patch.object(review, 'write_json', side_effect=OSError):
            with self.assertRaises(OSError):
                review.release(store, report, feedback)
        self.assertFalse(list(store.iterdir()))
        path = review.release(store, report, feedback)
        self.assertEqual(path, review.release(store, report, feedback))
        new = review.version(path, report['reference'])
        self.assertEqual(review.compare(new, report['after'])['summary']['counts'], dict(forbidden=1,missing=1))
        self.assertFalse(report['reference']['labels'][key]['positive'])
        feedback['events'].pop()
        with self.assertRaisesRegex(ValueError,'Stale'):
            review.release(store, report, feedback)
        self.assertEqual(review.read(path), new)
