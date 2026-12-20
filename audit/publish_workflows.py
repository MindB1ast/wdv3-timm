"""Publish editor workflows to the active ComfyUI profile without replacing edits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
FOLDER = 'WDV3 Tests'
NAMES = {
    'comfyui_wdv3_child_subtraction': '01 Child Tag Subtraction',
    'comfyui_wdv3_result_files': '02 Result Files',
    'comfyui_wdv3_padding_yolo': '03 YOLO Padding',
    'comfyui_wdv3_padding_sam': '04 SAM Padding',
    'comfyui_wdv3_sam_background_comparison': '05 SAM Background Comparison',
    'comfyui_wdv3_custom_tag_rules': '06 Custom Tag Rules',
    'comfyui_wdv3_basic_rule_copies': '07 Basic Rule Copies',
    'comfyui_wdv3_tag_rule_preset': '08 Tag Rule Preset',
    'comfyui_wdv3_wd_ensemble': '09 WD Ensemble',
    'comfyui_wdv3_coordinate_settings': '10 Coordinate Settings',
    'comfyui_wdv3_tag_delta_review': '11 Tag Delta Review',
    'comfyui_wdv3_anima_base': '12 Anima Base Review',
    'comfyui_wdv3': 'Tag Image',
}


def graph_key(data):
    try:
        graph = json.loads(data)
    except (ValueError, UnicodeError):
        return None
    if not (isinstance(graph, dict) and isinstance(graph.get('nodes'), list)
            and isinstance(graph.get('links'), list) and graph['nodes']
            and all(isinstance(n, dict) and 'id' in n and 'type' in n for n in graph['nodes'])):
        return None
    return sha256(json.dumps(graph, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def examples():
    for path in sorted((ROOT / 'examples').glob('comfyui_wdv3*.json')):
        yield path, NAMES.get(path.stem, path.stem.removeprefix('comfyui_wdv3_').replace('_', ' ').title())
    for path in sorted((ROOT / 'examples/demonstrations').glob('*/workflow.json')):
        yield path, path.parent.name
    for path in sorted((ROOT / 'audit/fixtures').glob('region_filter*/workflow.json')):
        yield path, path.parent.name.replace('_', ' ').title()


def publish(root, sources):
    folder = root / FOLDER
    if not root.is_dir() or folder.resolve().parent != root.resolve() or folder.is_symlink():
        raise ValueError(f'Invalid workflows directory: {root}')
    folder.mkdir(exist_ok=True)
    known = {graph_key(p.read_bytes()): p for p in folder.glob('*.json') if p.is_file()}
    published = []
    for source, name in sources:
        data = source.read_bytes()
        key = graph_key(data)
        if not key:
            print('Skipped non-workflow:', source)
            continue
        if key not in known:
            path = folder / (name + '.json')
            if path.parent != folder:
                raise ValueError(name)
            if path.exists():
                path = folder / f'{name} (example {key[:10]}).json'
            with path.open('xb') as stream:
                stream.write(data)
            if path.read_bytes() != data:
                raise OSError(f'Copy verification failed: {path}')
            known[key] = path
            print('Published:', path.name)
        published.append(known[key])
    return published


def listing(url):
    with urlopen(url.rstrip('/') + '/userdata?dir=workflows&recurse=true', timeout=10) as response:
        return {name.replace('\\', '/') for name in json.load(response)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflows', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8188')
    parser.add_argument('files', nargs='*', type=Path)
    args = parser.parse_args()
    root = args.workflows.resolve()
    if listing(args.url) != {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}:
        parser.error('ComfyUI listing differs from --workflows; check the active profile')
    sources = [(p, NAMES.get(p.stem, p.stem)) for p in args.files] if args.files else examples()
    paths = publish(root, sources)
    missing = {p.relative_to(root).as_posix() for p in paths} - listing(args.url)
    if not paths or missing:
        parser.error(f'No workflows published or missing in ComfyUI: {missing}')
    print(f'Verified {len(set(paths))} workflows in {root / FOLDER}')


if __name__ == '__main__':
    main()
