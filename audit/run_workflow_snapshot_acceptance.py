"""Run Tag Folder through the ComfyUI validator/executor without model weights."""
import argparse
import asyncio
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comfy-root', type=Path, required=True)
    parser.add_argument('--keep-output', type=Path, help='New directory for manually opening the saved graph')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with ExitStack() as stack:
        if args.keep_output:
            work = args.keep_output.resolve()
            work.mkdir(parents=True, exist_ok=False)
        else:
            work = Path(stack.enter_context(TemporaryDirectory()))
        sys.path.insert(0, str(args.comfy_root.resolve()))
        sys.argv = ['workflow-snapshot-acceptance', '--cpu', '--base-directory', str(work)]
        import comfy.options
        comfy.options.enable_args_parsing()
        import nodes
        import execution
        from PIL import Image
        from audit.test_comfy_nodes import PACKAGE, runtime

        dataset = work / 'dataset'
        dataset.mkdir()
        with Image.new('RGB', (8, 6), 'white') as image:
            image.save(dataset / 'example.png')
        folder_output = work / 'ui'
        workflow = json.loads((root / 'examples/comfyui_wdv3_folder.json').read_bytes())
        workflow['nodes'] = [n for n in workflow['nodes'] if n['id'] in (1, 2, 3, 4)]
        workflow['links'] = [link for link in workflow['links'] if link[3] == 4]
        files, model, options, folder = workflow['nodes']
        files['widgets_values'][0] = str(dataset)
        model['widgets_values'] = ['vit', 'cpu', False, '', '']
        options['widgets_values'][0] = .25
        folder['widgets_values'] = [True, True, str(folder_output), False, 1, True]
        for output in folder['outputs']:
            output['links'] = None
        settings_schema = PACKAGE.NODE_CLASS_MAPPINGS['WDV3Options'].INPUT_TYPES()
        settings = dict(zip([name for group in ('required', 'optional') for name in settings_schema.get(group, {})],
                            options['widgets_values'], strict=True))
        prompt = {
            '1': {'class_type': 'WDV3LoadFolder', 'inputs': dict(directory=str(dataset), recursive=False, start_index=0, limit=0)},
            '2': {'class_type': 'WDV3ModelLoader', 'inputs': dict(model='vit', device='cpu', download_missing=False)},
            '3': {'class_type': 'WDV3Options', 'inputs': settings},
            '4': {'class_type': 'WDV3TagFolder', 'inputs': dict(files=['1', 0], wd_model=['2', 0],
                  options=['3', 0], save_txt=True, save_json=True, output_directory=str(folder_output),
                  overwrite=False, sam_batch_size=1, save_workflow=True)},
        }
        loader = PACKAGE.NODE_CLASS_MAPPINGS['WDV3ModelLoader']
        instance = runtime()
        server = SimpleNamespace(client_id=None, send_sync=lambda *args: None)
        executor = execution.PromptExecutor(server, cache_args={'ram': 0, 'ram_inactive': 0})

        def run(prompt_id, graph, metadata):
            graph = deepcopy(graph)
            checked = asyncio.run(execution.validate_prompt(prompt_id, graph, None))
            assert checked[0], checked
            executor.execute(graph, prompt_id, extra_data=metadata, execute_outputs=checked[2])
            assert executor.success, executor.status_messages

        with patch.dict(nodes.NODE_CLASS_MAPPINGS, PACKAGE.NODE_CLASS_MAPPINGS), \
                patch.object(loader, 'load', lambda *_args, **_kwargs: (instance, 'test model')):
            run('workflow-ui', prompt, {'extra_pnginfo': {'workflow': workflow}})
            saved = json.loads((folder_output / 'workflow.json').read_bytes())
            assert saved == workflow
            assert (folder_output / 'example.png.txt').is_file()
            assert json.loads((folder_output / 'example.png.json').read_bytes())['settings']['options']['general_threshold'] == .25

            api_output = work / 'api'
            prompt['4']['inputs']['output_directory'] = str(api_output)
            run('workflow-api', prompt, {})
            assert not (api_output / 'workflow.json').exists()
            config = json.loads((api_output / 'pipeline-config.json').read_bytes())
            assert config['kind'] == 'wdv3_tag_folder_settings'
            assert config['options']['general_threshold'] == .25
            assert config['wd_model']['model_id'] == instance.model_id
            assert (api_output / 'example.png.txt').is_file()
        print('PASS: real ComfyUI executor with editor metadata and without it')
        if args.keep_output:
            print(folder_output / 'workflow.json')


if __name__ == '__main__':
    main()
