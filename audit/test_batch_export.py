"""Filesystem planning and model-free batch export regressions."""
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from audit.test_comfy_nodes import PACKAGE
from audit.test_comfy_export import mask_export_fixture

export = importlib.import_module(PACKAGE.__name__ + '.comfy_batch_export')


class BatchPathTests(unittest.TestCase):
    def test_subfolders_names_and_batch_target(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, out = root / 'source', root / 'out'
            source.mkdir()
            files = {'root': source, 'paths': [source / 'a/photo.png', source / 'b/photo.png']}
            self.assertEqual(export.plan_batch_export([{}, {}], files=files, output_directory=str(out),
                prefix='wd_', suffix='_review', extension='.caption'), [
                    (out / 'a/wd_photo_review.caption', (0,)), (out / 'b/wd_photo_review.caption', (1,))])
            self.assertEqual(export.plan_batch_export([{}, {}], files=files, destination='alongside'), [
                (source / 'a/photo.txt', (0,)), (source / 'b/photo.txt', (1,))])
            self.assertEqual(export.plan_batch_export([{}, {}], files=files, layout='batch',
                content='full_json', filename='all', output_directory=str(out)), [(out / 'all.json', (0, 1))])
            with self.assertRaisesRegex(ValueError, 'общей'):
                export.plan_batch_export([{}, {}], files=files, layout='batch', destination='alongside')
            frames = [{'image_path': str(source / 'a.jpg')}, {'image_path': str(source / 'b.jpg')}]
            self.assertEqual(export.plan_batch_export(frames, layout='batch', destination='alongside'),
                             [(source / 'batch.txt', (0, 1))])
            self.assertFalse(out.exists())

    def test_numbering_and_validation_do_not_create_files(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            self.assertEqual(export.plan_batch_export([{}, {}], output_directory=temp), [
                (out / 'image_0001.txt', (0,)), (out / 'image_0002.txt', (1,))])
            self.assertEqual(export.plan_batch_export([{}, {}], output_directory=temp, filename='sample'), [
                (out / 'sample_0001.txt', (0,)), (out / 'sample_0002.txt', (1,))])
            with self.assertRaisesRegex(ValueError, 'пути'):
                export.plan_batch_export([{}], destination='alongside')
            for changes in (dict(filename='../escape'), dict(extension='../json'), dict(prefix='x/'),
                            dict(filename='NUL'), dict(suffix='.'), dict(write_mode='invalid')):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    export.plan_batch_export([{}], output_directory=temp, **changes)
            image = out / 'photo.png'
            frames = [{'image_path': str(image)}, {'image_path': str(out / 'photo.jpg')}]
            with self.assertRaisesRegex(ValueError, 'Коллизия'):
                export.plan_batch_export(frames, output_directory=temp)
            with self.assertRaisesRegex(ValueError, 'исходное изображение'):
                export.plan_batch_export(frames[:1], output_directory=temp, extension='png',
                                         write_mode='overwrite')
            with self.assertRaisesRegex(ValueError, 'порядок'):
                export.plan_batch_export(frames, output_directory=temp,
                    files={'root': out, 'paths': [out / 'photo.jpg', image]})
            self.assertEqual(list(out.iterdir()), [])


def two_results():
    bundle = mask_export_fixture()
    [first] = bundle.data()['frames']
    second = dict(first, image_id='image-b',
                  merged_tags={'general': {'second': .8}, 'character': {}, 'caption': 'second'},
                  detectors={'other': first['detectors']['face']})
    return type(bundle).pack('results', dict(frames=[first, second]))


class BatchWriteTests(unittest.TestCase):
    def test_both_layouts_and_all_content_profiles(self):
        bundle = two_results()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / 'dataset'
            src.mkdir()
            files = {'root': src, 'paths': [src / 'sub/first.png', src / 'second.png']}
            out = root / 'output'
            kwargs = dict(files=files, output_directory=str(out))
            outcomes = export.save_batch_results(bundle, extension='caption', suffix='_review', **kwargs)
            self.assertEqual(outcomes, [(str(out / 'sub/first_review.caption'), 'written'),
                                        (str(out / 'second_review.caption'), 'written')])
            self.assertEqual([Path(path).read_text() for path, _ in outcomes], ['1girl, blue eyes', 'second'])
            [(path, _)] = export.save_batch_results(bundle, layout='batch', filename='captions', **kwargs)
            self.assertEqual(Path(path).read_text().splitlines(), ['1girl, blue eyes', 'second'])
            for content in ('compact_json', 'full_json'):
                for layout in ('per_image', 'batch'):
                    outcomes = export.save_batch_results(bundle, layout=layout, content=content,
                        filename=f'{content}_{layout}', extension='.data', **kwargs)
                    data = [json.loads(Path(path).read_bytes())['images'] for path, _ in outcomes]
                    self.assertEqual(list(map(len, data)), [2] if layout == 'batch' else [1, 1])
                    first, second = [row for group in data for row in group]
                    self.assertEqual((first['image_id'], second['image_id']), ('image-a', 'image-b'))
                    if content == 'compact_json':
                        self.assertEqual([r['source'] for r in first['regions']], ['person', 'face'])
                        self.assertEqual([r['source'] for r in second['regions']], ['other'])
                    else:
                        self.assertEqual(list(first['detectors']), ['person', 'face'])
                        self.assertEqual(list(second['detectors']), ['other'])
                        self.assertIn('raw_scores', first['detectors']['person'][0])
                        self.assertNotIn('image_png', first)
                        self.assertNotIn('mask_png', first['detectors']['person'][0])

    def test_write_modes_and_compact_fields(self):
        bundle = two_results()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            existing = root / 'image_0002.txt'
            existing.write_text('existing')
            with self.assertRaises(FileExistsError):
                export.save_batch_results(bundle, output_directory=temp)
            self.assertFalse((root / 'image_0001.txt').exists())
            outcomes = export.save_batch_results(bundle, output_directory=temp, write_mode='skip')
            self.assertEqual([status for _, status in outcomes], ['written', 'skipped'])
            self.assertEqual(existing.read_text(), 'existing')
            export.save_batch_results(bundle, output_directory=temp, write_mode='overwrite')
            self.assertEqual(existing.read_text(), 'second')
            [(path, _)] = export.save_batch_results(bundle, output_directory=temp, layout='batch',
                content='compact_json', compact_options='{"include_regions": false, "include_scores": true}')
            frames = json.loads(Path(path).read_bytes())['images']
            self.assertEqual(frames[0]['full']['general'], {'1girl': .95})
            self.assertTrue(all('regions' not in frame for frame in frames))

    def test_both_json_profiles_export_portable_masks(self):
        bundle = two_results()
        for content in ('compact_json', 'full_json'):
            for layout in ('per_image', 'batch'):
                with self.subTest(content=content, layout=layout), TemporaryDirectory() as temp:
                    root = Path(temp) / 'output'
                    outcomes = export.save_batch_results(bundle, output_directory=str(root), layout=layout,
                        content=content, include_masks=True)
                    moved = root.rename(root.with_name('moved'))
                    inputs = []
                    for path, status in outcomes:
                        self.assertEqual(status, 'written')
                        for frame in json.loads((moved / Path(path).name).read_bytes())['images']:
                            rows = ([(row['source'], row) for row in frame['regions']]
                                    if content == 'compact_json' else
                                    [(source, row) for source, batch in frame['detectors'].items() for row in batch])
                            inputs.extend((frame['image_id'], source, row) for source, row in rows)
                    self.assertEqual([(frame, source) for frame, source, _ in inputs],
                                     [('image-a', 'person'), ('image-a', 'face'), ('image-b', 'other')])
                    refs = set()
                    for _, source, row in inputs:
                        asset = Path(row['mask_asset'])
                        self.assertFalse(asset.is_absolute())
                        self.assertNotIn(asset, refs)
                        refs.add(asset)
                        self.assertNotIn('mask_png', row)
                        tag = 'shirt' if source == 'person' else ('blue eyes' if content == 'compact_json' else 'blue_eyes')
                        self.assertIn(tag, row['general'])
                        with Image.open(moved / asset) as mask:
                            self.assertEqual((mask.format, mask.mode, mask.size, mask.getextrema()),
                                             ('PNG', 'L', (8, 6), (0, 255)))
                            self.assertEqual(mask.getbbox(), (0, 0, 1, 1) if source == 'person' else (1, 1, 2, 2))

    def test_caption_does_not_export_masks_and_failed_overwrite_preserves_json(self):
        bundle = two_results()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, 'только для JSON'):
                export.save_batch_results(bundle, output_directory=temp, include_masks=True)
            export.save_batch_results(bundle, output_directory=temp)
            self.assertEqual(sorted(path.name for path in root.iterdir()), ['image_0001.txt', 'image_0002.txt'])
            kwargs = dict(output_directory=temp, content='full_json', layout='batch', include_masks=True)
            export.save_batch_results(bundle, **kwargs)
            snapshot = {path.relative_to(root): path.read_bytes() for path in root.rglob('*') if path.is_file()}
            frames = bundle.data()['frames']
            regions = frames[0]['detectors']
            regions['person'][0]['mask_png'] = regions['face'][0]['mask_png']
            changed = type(bundle).pack('results', dict(frames=frames))
            self.assertEqual(export.save_batch_results(changed, write_mode='skip', **kwargs)[0][1], 'skipped')
            with patch.object(Path, 'write_bytes', side_effect=OSError('mask write failed')):
                with self.assertRaisesRegex(OSError, 'mask write failed'):
                    export.save_batch_results(changed, write_mode='overwrite', **kwargs)
            self.assertEqual({path.relative_to(root): path.read_bytes() for path in root.rglob('*') if path.is_file()},
                             snapshot)
