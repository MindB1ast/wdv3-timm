"""Describe the graph or effective settings of a Tag Folder file export."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


SNAPSHOT_NAMES = ('workflow.json', 'pipeline-config.json')


def folder_snapshot(extra_pnginfo, runtime, options, *, detectors, sources, sam_model,
                    postprocessing, sam_batch_size, save_txt, save_json, save_settings=None):
    workflow = (extra_pnginfo or {}).get('workflow')
    if workflow is not None:
        if not isinstance(workflow, dict) or not isinstance(workflow.get('nodes'), list):
            raise ValueError('Tag Folder: метаданные workflow не содержат граф ComfyUI.')
        name, data = 'workflow.json', workflow
    else:
        from .comfy_nested import build_plan
        from .Scripts.tag_postprocessing import validate_chain

        stages = []
        if (detectors and detectors[0]) or sources:
            plan, _ = build_plan(detectors, sam_model if sources else None, sources or None)
            stages = plan['stages']
        directory = getattr(runtime, 'directory', None)
        effective = dict(general_threshold=.35, character_threshold=.75, image_batch_size=4,
                         region_batch_size=8, cache_mode='off', sam_batch_size=sam_batch_size,
                         replace_underscores=True, escape_parentheses=True, tag_separator=', ',
                         low_memory_mode=True)
        effective.update(dict(options or {}))
        name = 'pipeline-config.json'
        data = dict(
            schema_version=1, kind='wdv3_tag_folder_settings',
            wd_model=runtime.config() if hasattr(runtime,'members') else dict(model_id=runtime.model_id, device=str(runtime.device),
                          local_path=str(directory) if directory is not None else None),
            options=effective, sources=stages,
            postprocessing=validate_chain(postprocessing or []),
            file_output=dict(save_txt=save_txt, save_json=save_json),
        )
        if save_settings is not None:
            data["file_output"]["save_settings"] = save_settings
    return name, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def publish_folder_snapshot(directory, snapshot, result_paths):
    """Publish under one reservation shared by both snapshot formats."""
    name, text = snapshot
    if name not in SNAPSHOT_NAMES:
        raise ValueError('Неизвестный формат снимка Tag Folder.')
    if any(part.casefold() == '.wdv3' for part in directory.parts):
        raise ValueError(f'Tag Folder: папка вывода снимка не может быть внутри .wdv3: {directory}')
    targets = [directory / filename for filename in SNAPSHOT_NAMES]
    if any(path in result_paths for path in targets):
        raise FileExistsError(f'Tag Folder: имя снимка совпадает с именем результата в {directory}.')

    def conflict(path):
        return FileExistsError(f'Tag Folder: конфликт снимка {path}. Выберите другую папку вывода.')

    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / '.wdv3-workflow-snapshot.lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise FileExistsError(f'Tag Folder: снимок уже сохраняется ({lock}). '
                              'Дождитесь завершения записи или выберите другую папку вывода.') from None
    try:
        matches = False
        payload = json.loads(text)
        for path in targets:
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise conflict(path)
            if not path.exists():
                continue
            try:
                matches = path.name == name and json.loads(path.read_bytes()) == payload
            except (ValueError, OSError):
                raise conflict(path) from None
            if not matches:
                raise conflict(path)
        if not matches:
            with TemporaryDirectory(prefix='staged-', dir=lock) as temp:
                staged = Path(temp) / name
                staged.write_text(text, encoding='utf-8')
                target = directory / name
                try:
                    if os.name == 'nt':
                        staged.rename(target)
                    else:
                        os.link(staged, target)
                except FileExistsError:
                    raise conflict(target) from None
    finally:
        lock.rmdir()
