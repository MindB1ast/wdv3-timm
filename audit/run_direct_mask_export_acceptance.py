"""Exercise direct mask export with ComfyUI's real prompt validator and executor."""
import argparse
import asyncio
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


def execute_prompt(execution, prompt, output):
    result = asyncio.run(execution.validate_prompt('mask-export', prompt, None))
    assert result[0], result
    server = SimpleNamespace(client_id=None, send_sync=lambda *args: None)
    executor = execution.PromptExecutor(server, cache_args={'ram': 0, 'ram_inactive': 0})
    executor.execute(prompt, 'mask-export', execute_outputs=result[2])
    assert executor.success, executor.status_messages
    return executor.history_result['outputs'][output]['text']


def run_report(work, fixture, package, execution):
    classes = package.NODE_CLASS_MAPPINGS
    exporter = classes['WDV3ExportReport']
    schema = exporter.INPUT_TYPES()
    assert schema['optional']['report'][0] == 'WDV3_REPORT'
    assert schema['optional']['results'][0] == 'WDV3_RESULTS'
    graph = {'source': {'class_type': 'WDV3MaskExportFixture', 'inputs': {}},
             'export': {'class_type': 'WDV3ExportReport', 'inputs': {
                 'results': ['source', 0], 'output_directory': str(work),
                 'prefix': 'direct', 'save_json': True, 'save_html': True, 'save_txt': True}}}

    reports = importlib.import_module(package.__name__ + '.comfy_reports')
    inspect = {'class_type': 'WDV3Inspect', 'inputs': {'results': ['source', 0]}}
    legacy = deepcopy(graph)
    legacy['inspect'] = inspect
    legacy['export']['inputs'].pop('results')
    legacy['export']['inputs'].update(report=['inspect', 0], prefix='legacy')
    for extra in ({}, {'results': ['source', 0], 'report': ['inspect', 0]}):
        invalid = deepcopy(legacy)
        invalid['export']['inputs'].pop('report')
        invalid['export']['inputs'].update(extra)
        # Inspect is also an output node; validate the exporter alone.
        valid, error, _ = asyncio.run(execution.validate_inputs('mask-export', invalid, 'export', {}))
        assert not valid and 'report или results' in str(error), error
    for kwargs in ({}, {'results': fixture, 'report': reports.make_report(fixture)}):
        try:
            exporter.execute(output_directory=str(work), **kwargs)
        except ValueError as exc:
            assert 'report или results' in str(exc)
        else:
            raise AssertionError('Expected exclusive inputs')

    old_json, old_txt, old_html = map(Path, execute_prompt(execution, legacy, 'export'))
    forbidden = AssertionError('Direct export must not call preview or model loaders')
    with patch.object(reports, 'preview_report', side_effect=forbidden):
        new_json, new_txt, new_html = map(Path, execute_prompt(execution, graph, 'export'))
    assert new_txt.read_bytes() == old_txt.read_bytes()
    assert old_html.is_file() and new_html.is_file()
    original = json.loads(old_json.read_bytes())
    data = json.loads(new_json.read_bytes())
    assert data == original
    [frame] = data['frames']
    links = []
    for name, tag in [('person', 'shirt'), ('face', 'blue_eyes')]:
        [region] = frame['detectors'][name]
        assert tag in region['general']
        asset = Path(region['mask_asset'])
        assert not asset.is_absolute()
        assert (new_json.parent / asset).read_bytes() == (old_json.parent / asset).read_bytes()
        links.append(asset)
    assert links[0] != links[1]
    print('PASS: real ComfyUI prompt validation and execution; direct vs Inspect report, two SAM masks')


def run_compact(work, fixture, package, execution):
    schema = package.NODE_CLASS_MAPPINGS['WDV3SaveRegionResults'].INPUT_TYPES()
    assert schema['optional']['results'][0] == 'WDV3_RESULTS'
    assert schema['optional']['results_json'][0] == 'STRING'
    assert schema['optional']['include_masks'][1]['default'] is False
    defaults = {name: entry[1]['default'] for name, entry in schema['required'].items()
                if len(entry) > 1 and 'default' in entry[1]}
    defaults.update(output_directory=str(work))
    graph = {'source': {'class_type': 'WDV3MaskExportFixture', 'inputs': {}},
             'compact': {'class_type': 'WDV3SaveRegionResults', 'inputs': {}}}
    for inputs, message in [
        ({}, 'ровно один'),
        ({'results': ['source', 0], 'results_json': ['source', 1]}, 'ровно один'),
        ({'results_json': ['source', 1], 'include_masks': True}, 'include_masks'),
    ]:
        graph['compact']['inputs'] = dict(defaults, **inputs)
        valid = asyncio.run(execution.validate_inputs('compact-invalid', deepcopy(graph), 'compact', {}))
        assert not valid[0] and message in str(valid), valid
    graph['compact']['inputs'] = dict(defaults, results_json=['source', 1])
    graph['compact']['inputs']['filename'] = 'legacy-compact'
    execute_prompt(execution, graph, 'compact')
    graph['compact']['inputs'].update(filename='literal-compact',
                                     results_json=json.dumps(fixture.data()['frames'][0]))
    execute_prompt(execution, graph, 'compact')
    assert (work / 'legacy-compact.regions.json').read_bytes() == (work / 'literal-compact.regions.json').read_bytes()
    graph['compact']['inputs'] = dict(defaults, results=['source', 0], include_masks=True)
    graph['compact']['inputs']['filename'] = 'direct-compact'
    execute_prompt(execution, graph, 'compact')
    [old] = json.loads((work / 'legacy-compact.regions.json').read_bytes())['images']
    [new] = json.loads((work / 'direct-compact.regions.json').read_bytes())['images']
    from PIL import Image
    for region, source, tag, box in zip(new['regions'], ['person', 'face'], ['shirt', 'blue eyes'],
                                        [(0, 0, 1, 1), (1, 1, 2, 2)], strict=True):
        assert region['source'] == source and region['general'] == [tag], region
        with Image.open(work / region.pop('mask_asset')) as mask:
            assert (mask.mode, mask.size, mask.getextrema(), mask.getbbox()) == ('L', (8, 6), (0, 255), box)
    assert new == old
    print('PASS: real ComfyUI compact export, legacy string input, binary masks and local tags')


def run_example(work, package, execution):
    path = Path(__file__).resolve().parents[1] / 'examples/comfyui_wdv3_direct_mask_export.json'
    graph = json.loads(path.read_bytes())
    by_id = {node['id']: node for node in graph['nodes']}
    links = {link[0]: link for link in graph['links']}
    assert all(node['type'] not in ('WDV3Inspect', 'WDV3Preview') for node in by_id.values())
    prompt = {'source': {'class_type': 'WDV3MaskExportFixture', 'inputs': {}}}
    for kind, output in [('WDV3ExportReport', 'report'), ('WDV3SaveRegionResults', 'compact')]:
        [node] = [node for node in by_id.values() if node['type'] == kind]
        [socket] = [slot for slot in node['inputs'] if slot['link'] is not None]
        assert socket['name'] == 'results'
        _, upstream, output_index, _, _, wire_type = links[socket['link']]
        assert wire_type == 'WDV3_RESULTS'
        assert by_id[upstream]['type'] == 'WDV3ApplyFilters'
        assert by_id[upstream]['outputs'][output_index]['name'] == 'results'
        schema = package.NODE_CLASS_MAPPINGS[kind].INPUT_TYPES()
        sockets = {slot['name'] for slot in node['inputs']}
        widgets = [name for group in ('required', 'optional')
                   for name in schema.get(group, {}) if name not in sockets]
        settings = dict(zip(widgets, node['widgets_values'], strict=True))
        settings.update(results=['source', 0], output_directory=str(work))
        prompt[output] = {'class_type': kind, 'inputs': settings}
    with patch.object(importlib.import_module(package.__name__ + '.comfy_reports'), 'preview_report',
                      side_effect=AssertionError('The example must not invoke preview')):
        report_paths = execute_prompt(execution, prompt, 'report')
    assert len(report_paths) == 1 and Path(report_paths[0]).is_file()
    [image] = json.loads((work / 'sam-masks.regions.json').read_bytes())['images']
    assert [(row['source'], row['general']) for row in image['regions']] == [
        ('person', ['shirt']), ('face', ['blue eyes'])]
    assert all((work / row['mask_asset']).is_file() for row in image['regions'])
    print('PASS: saved demonstration exporter wiring and settings with fixed results in place of models')


def run_batch_example(work, package, execution):
    path = Path(__file__).resolve().parents[1] / 'examples/comfyui_wdv3_batch_export.json'
    graph = json.loads(path.read_bytes())
    nodes = {node['id']: node for node in graph['nodes']}
    links = {link[0]: link for link in graph['links']}
    assert all(node['type'] not in ('WDV3Inspect', 'WDV3Preview') for node in nodes.values())
    cls = package.NODE_CLASS_MAPPINGS['WDV3SaveBatchResults']
    schema = cls.INPUT_TYPES()
    assert schema['required']['results'][0] == 'WDV3_RESULTS'
    assert schema['optional']['files'][0] == 'WDV3_FILES'
    assert schema['optional']['include_masks'][1]['default'] is False
    prompt = {'source': {'class_type': 'WDV3MaskExportFixture', 'inputs': {}}}
    upstream_ids = set()
    for node in nodes.values():
        if node['type'] != 'WDV3SaveBatchResults':
            continue
        [connected] = [slot for slot in node['inputs'] if slot['link'] is not None]
        assert connected['name'] == 'results'
        _, upstream, output_index, _, _, wire_type = links[connected['link']]
        assert wire_type == 'WDV3_RESULTS'
        assert nodes[upstream]['type'] == 'WDV3ApplyFilters'
        assert nodes[upstream]['outputs'][output_index]['name'] == 'results'
        upstream_ids.add(upstream)
        sockets = {slot['name'] for slot in node['inputs']}
        widgets = [name for group in ('required', 'optional')
                   for name in schema.get(group, {}) if name not in sockets]
        settings = dict(zip(widgets, node['widgets_values'], strict=True))
        settings.update(results=['source', 2], output_directory=str(work))
        prompt[settings['content']] = {'class_type': node['type'], 'inputs': settings}
    assert len(upstream_ids) == 1 and set(prompt) == {'source', 'caption', 'compact_json'}
    for override, message in [({'include_masks': True}, 'только для JSON'), ({'extension': '../bad'}, 'extension')]:
        invalid = deepcopy(prompt)
        invalid['caption']['inputs'].update(override)
        valid = asyncio.run(execution.validate_inputs('batch-invalid', invalid, 'caption', {}))
        assert not valid[0] and message in str(valid), valid
    assert len(execute_prompt(execution, prompt, 'caption')) == 2
    assert (work / 'image_0001_review.caption').read_text() == '1girl, blue eyes'
    assert (work / 'image_0002_review.caption').read_text() == 'second'
    images = json.loads((work / 'batch.regions.json').read_bytes())['images']
    assert [frame['image_id'] for frame in images] == ['image-a', 'image-b']
    from PIL import Image
    expected = [('person', 'shirt', (0, 0, 1, 1)), ('face', 'blue eyes', (1, 1, 2, 2)),
                ('other', 'blue eyes', (1, 1, 2, 2))]
    records = [row for frame in images for row in frame['regions']]
    assert len({row['mask_asset'] for row in records}) == len(expected)
    for row, (source, tag, bbox) in zip(records, expected, strict=True):
        assert row['source'] == source and row['general'] == [tag]
        with Image.open(work / row['mask_asset']) as mask:
            assert (mask.mode, mask.size, mask.getbbox()) == ('L', (8, 6), bbox)
    print('PASS: saved batch workflow in real ComfyUI, two captions and one JSON for two frames with masks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comfy-root', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.comfy_root.resolve()))
    with TemporaryDirectory(prefix='wdv3-direct-export-') as temp:
        work = Path(temp)
        sys.argv = ['mask-export', '--cpu', '--base-directory', temp]
        import comfy.options
        comfy.options.enable_args_parsing()
        from audit.test_comfy_export import mask_export_fixture, PACKAGE
        from audit.test_batch_export import two_results
        import execution
        import nodes

        fixture = mask_export_fixture()
        batch_fixture = two_results()

        class FixtureSource:
            INPUT_TYPES = classmethod(lambda cls: {'required': {}})
            RETURN_TYPES = ('WDV3_RESULTS', 'STRING', 'WDV3_RESULTS')
            FUNCTION = 'run'

            def run(self):
                return fixture, json.dumps(fixture.data()['frames'][0]), batch_fixture

        nodes.NODE_CLASS_MAPPINGS.update(PACKAGE.NODE_CLASS_MAPPINGS)
        nodes.NODE_CLASS_MAPPINGS['WDV3MaskExportFixture'] = FixtureSource
        with patch.object(nodes, 'NODE_CLASS_MAPPINGS', {
                name: cls for name, cls in nodes.NODE_CLASS_MAPPINGS.items()
                if name in ('WDV3MaskExportFixture', 'WDV3ExportReport', 'WDV3Inspect',
                            'WDV3SaveRegionResults', 'WDV3SaveBatchResults')}):
            run_report(work, fixture, PACKAGE, execution)
            run_compact(work, fixture, PACKAGE, execution)
            run_example(work, PACKAGE, execution)
            run_batch_example(work, PACKAGE, execution)


if __name__ == '__main__':
    main()
