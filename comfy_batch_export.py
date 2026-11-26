"""Plan and write exports from already filtered results."""
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


FORMATS = {'caption': '.txt', 'compact_json': '.regions.json', 'full_json': '.json'}
_INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_EXTENSION = re.compile(r'(?:\.[A-Za-z0-9_-]+)+')
_RESERVED = re.compile(r'CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]', re.IGNORECASE)


def export_settings(*, content='caption', layout='per_image', destination='directory',
                    output_directory='', filename='', prefix='', suffix='', extension='',
                    write_mode='error', include_masks=False):
    """Validate settings that are known independently of the result frames."""
    if content not in FORMATS or layout not in ('per_image', 'batch'):
        raise ValueError('Выберите допустимые content и layout.')
    if destination not in ('directory', 'alongside'):
        raise ValueError('Выберите destination: directory или alongside.')
    if write_mode not in ('error', 'skip', 'overwrite'):
        raise ValueError('Выберите write_mode: error, skip или overwrite.')
    if include_masks and content == 'caption':
        raise ValueError('include_masks доступен только для JSON.')
    if destination == 'directory' and not output_directory.strip():
        raise ValueError('Укажите output_directory для выбранного каталога.')
    if any(_INVALID_NAME.search(part) for part in (filename, prefix, suffix)):
        raise ValueError('filename, prefix и suffix должны быть частями имени, без пути.')
    if extension and not _EXTENSION.fullmatch(extension if extension.startswith('.') else '.' + extension):
        raise ValueError('extension: укажите расширение, например .caption или .regions.json.')
    if layout == 'batch':
        _output_name(prefix + (filename or 'batch') + suffix, extension or FORMATS[content])


def _output_name(stem, extension):
    if (not stem or stem in ('.', '..') or _INVALID_NAME.search(stem)
            or stem.endswith(('.', ' ')) or _RESERVED.fullmatch(stem.split('.')[0].rstrip())):
        raise ValueError(f'Недопустимое имя файла экспорта: {stem!r}')
    return stem + (extension if extension.startswith('.') else '.' + extension)


def _source_paths(frames, files):
    recorded = [Path(frame['image_path']).expanduser() if frame.get('image_path') else None
                for frame in frames]
    if files is None:
        return [path.absolute() if path is not None else None for path in recorded]
    provided = [Path(path).expanduser().absolute() for path in files['paths']]
    if len(provided) != len(frames):
        raise ValueError('files: число путей должно совпадать с числом кадров в results.')
    for actual, supplied in zip(recorded, provided):
        if actual is not None and actual.resolve() != supplied.resolve():
            raise ValueError('files: порядок путей не совпадает с путями в results.')
    return provided


def plan_batch_export(frames, *, files=None, content='caption', layout='per_image',
                      destination='directory', output_directory='', filename='', prefix='',
                      suffix='', extension='', source_root='', write_mode='error', include_masks=False):
    """Return (destination, input indices) pairs without writing anything."""
    export_settings(content=content, layout=layout, destination=destination,
                    output_directory=output_directory, filename=filename, prefix=prefix,
                    suffix=suffix, extension=extension,
                    write_mode=write_mode, include_masks=include_masks)
    if not frames:
        raise ValueError('results не содержит изображений.')
    paths = _source_paths(frames, files)
    originals = {os.path.normcase(str(path.resolve())) for path in paths if path is not None}
    ext = extension or FORMATS[content]
    root = Path(output_directory).expanduser().resolve() if destination == 'directory' else None
    if destination == 'alongside' and any(path is None for path in paths):
        raise ValueError('Для сохранения рядом с исходниками нужны пути всех кадров в results или files.')
    known_root = (Path(source_root or files['root']).expanduser().resolve()
                  if source_root or files is not None else None)
    if known_root is not None and not known_root.is_dir():
        raise ValueError('source_root: каталог исходников не найден.')

    if layout == 'batch':
        if root is None:
            parents = {path.parent.resolve() for path in paths}
            if len(parents) != 1:
                raise ValueError('Нет общей папки исходников; выберите output_directory для файла батча.')
            root = parents.pop()
        rows = [(root, root, filename or 'batch', tuple(range(len(frames))))]
    else:
        rows = []
        for index, path in enumerate(paths):
            if root is None:
                directory = boundary = path.parent.resolve()
            else:
                directory = boundary = root
                if known_root is not None and path is not None:
                    try:
                        directory = root / path.resolve().relative_to(known_root).parent
                    except ValueError as exc:
                        raise ValueError(f'Исходник находится вне source_root: {path}') from exc
            number = f'{index + 1:04d}'
            if filename:
                stem = f'{filename}_{number}' if len(frames) > 1 else filename
            else:
                stem = path.stem if path is not None else f'image_{number}'
            rows.append((directory, boundary, stem, (index,)))

    targets = []
    seen = set()
    for directory, boundary, stem, indices in rows:
        target = directory / _output_name(prefix + stem + suffix, ext)
        resolved = target.resolve()
        if target.is_symlink() or not resolved.is_relative_to(boundary):
            raise ValueError(f'Путь экспорта выходит за пределы назначения: {target}')
        key = os.path.normcase(str(resolved))
        if key in originals:
            raise ValueError(f'Экспорт не может перезаписать исходное изображение: {target}')
        if key in seen:
            raise ValueError(f'Коллизия путей экспорта: {target}')
        seen.add(key)
        if resolved.exists() and (not resolved.is_file() or write_mode == 'error'):
            raise FileExistsError(f'Файл экспорта уже существует или недоступен: {resolved}')
        for parent in resolved.parents:
            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(f'Родительский путь экспорта не является каталогом: {parent}')
        targets.append((resolved, indices))
    for target, _ in targets:
        if any(os.path.normcase(str(parent)) in seen for parent in target.parents):
            raise ValueError(f'Коллизия файла и каталога экспорта: {target}')
    return targets


def compact_fields(encoded):
    options = json.loads(encoded)
    flags = {'include_full', 'include_scores', 'include_ratings', 'include_caption',
             'include_aggregate', 'include_history', 'include_regions', 'include_general',
             'include_character'}
    if not isinstance(options, dict) or options.keys() - flags - {'depth_mode', 'depth_level'}:
        raise ValueError('compact_options: ожидается объект с полями компактного JSON.')
    if any(type(options[name]) is not bool for name in flags & options.keys()):
        raise ValueError('compact_options: переключатели include_* должны быть boolean.')
    if options.get('depth_mode', 'all') not in ('all', 'exact', 'up_to'):
        raise ValueError('compact_options: depth_mode должен быть all, exact или up_to.')
    level = options.get('depth_level', 0)
    if type(level) is not int or level < 0:
        raise ValueError('compact_options: depth_level должен быть целым неотрицательным числом.')
    return options


def _full_frame(frame, collect_mask=None):
    # Match the detailed results_json profile, not an Inspect report with image assets.
    detail = {key: value for key, value in frame.items() if key != 'image_png'}
    detail['detectors'] = {}
    for source, regions in frame['detectors'].items():
        rows = detail['detectors'][source] = []
        for region in regions:
            entry = {key: value for key, value in region.items() if key != 'mask_png'}
            if collect_mask is not None and region.get('mask_png'):
                collect_mask(source, entry, region['mask_png'])
            rows.append(entry)
    return detail


def _write_export(target, payload, mode):
    if mode == 'overwrite':
        from .Scripts.io_utils import atomic_write_text
        atomic_write_text(target, payload)
    else:
        with TemporaryDirectory(prefix='.wdv3-export-', dir=target.parent) as temp:
            staged = Path(temp) / 'result'
            staged.write_text(payload, encoding='utf-8')
            try:
                if os.name == 'nt':
                    staged.rename(target)
                else:
                    os.link(staged, target)
            except FileExistsError:
                if mode == 'skip' and target.is_file():
                    return 'skipped'
                raise
    return 'written'


def save_batch_results(results, *, files=None, compact_options='{}', **settings):
    from .comfy_evidence import formatted_text
    from .comfy_export import MaskExportAssets, compact_region_result

    if results.kind != 'results':
        raise ValueError('Save Batch Results: подключите итоговый WDV3_RESULTS.')
    frames = results.data()['frames']
    plan = plan_batch_export(frames, files=files, **settings)
    content = settings.get('content', 'caption')
    mode = settings.get('write_mode', 'error')
    layout = settings.get('layout', 'per_image')
    fields = compact_fields(compact_options) if content == 'compact_json' else {}
    include_masks = settings.get('include_masks', False)
    paths = _source_paths(frames, files) if files is not None else None
    prepared = []
    for target, indices in plan:
        if mode == 'skip' and target.is_file():
            prepared.append((target, None, None))
            continue
        assets = MaskExportAssets() if include_masks else None
        if content == 'caption':
            texts = [formatted_text(frames[index]) for index in indices]
            payload = (''.join(text.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ') + '\n'
                               for text in texts) if layout == 'batch' else texts[0])
        else:
            images = []
            for index in indices:
                frame = frames[index]
                if paths is not None and not frame.get('image_path'):
                    frame = dict(frame, image_path=str(paths[index]))

                def collect(source, entry, encoded):
                    assets.add(index, frame, source, entry, encoded)

                def collect_compact(entry, encoded):
                    collect(entry['source'], entry, encoded)

                if content == 'compact_json':
                    images.append(compact_region_result(frame, collect_mask=collect_compact if include_masks else None,
                                                        **fields))
                else:
                    images.append(_full_frame(frame, collect if include_masks else None))
            if assets is not None:
                assets.link()
            payload = json.dumps({'schema_version': 1, 'images': images}, ensure_ascii=False,
                                 indent=2, allow_nan=False)
        prepared.append((target, payload, assets))
    outcomes = []
    for target, payload, assets in prepared:
        if payload is None:
            status = 'skipped'
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            if assets:
                assets.publish(target.parent)
            status = _write_export(target, payload, mode)
        outcomes.append((str(target), status))
    return outcomes
