"""Save one selected tagging result without a frontend or model execution."""
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def _result_destination(directory, filename):
    filename = filename.strip()
    reserved = {"CON", "PRN", "AUX", "NUL", *[f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)]}
    if (not filename or len(filename) > 120 or not filename[0].isalnum()
            or any(not (c.isalnum() or c in " _-") for c in filename)
            or filename.upper() in reserved):
        raise ValueError("Filename: letters, digits, spaces, _ and - only; no path or extension")
    if not str(directory).strip():
        raise ValueError("Output directory must not be empty")
    return Path(directory).expanduser().resolve(), filename


def save_result(results_json, directory, filename, *, result_index=0, tags=None,
                save_txt=True, save_json=True, overwrite=False, save_settings=None, report=None,
                result_package=None):
    from .Scripts import result_files
    settings = result_files.save_settings(save_settings, overwrite=overwrite, txt=save_txt, json=save_json)
    if not save_txt and not save_json:
        raise ValueError("Enable save_txt or save_json")
    needs_json = save_json or (save_txt and tags is None)
    if needs_json and not results_json:
        raise ValueError("Connect results_json to save JSON or TXT without tags")
    selected = results_json if needs_json else tags
    if selected is None or not 0 <= result_index < len(selected):
        raise ValueError(f"result_index {result_index} is outside the available results")
    if save_txt and save_json and tags is not None and len(tags) != len(results_json):
        raise ValueError("tags and results_json must contain the same number of results")
    root, filename = _result_destination(settings["directory_override"] or directory, filename)
    detail = None
    if needs_json:
        detail = json.loads(results_json[result_index])
        if not isinstance(detail, dict) or not isinstance(detail.get("merged_tags"), dict):
            raise ValueError("Connect results_json from Tag Image / Regions or Tag Folder")
    text = None
    if save_txt:
        text = tags[result_index] if tags is not None else detail["merged_tags"].get(
            "taglist", detail["merged_tags"].get("caption", ""))
        if tags is None and 'options' in detail.get('settings', {}):
            from .comfy_evidence import formatted_text
            text = formatted_text(detail)
    encoded = json.dumps(detail, ensure_ascii=False, indent=2, allow_nan=False) if save_json else None
    plans = result_files.plan_files(root, filename, settings, txt=save_txt, json=save_json)
    if settings["save_package"] and result_package is not None:
        images = result_package.data()["images"]
        if len(images) != len(selected):
            raise ValueError("result_package and selected results must have the same length")
        if detail is not None:
            origin = images[result_index]["image_source"]
            if any(detail.get(key) is not None and detail[key] != origin[field]
                   for key, field in (("image_id", "original_id"), ("image_path", "path"))):
                raise ValueError("result_package and results_json refer to different images")
    result_files.write_files(plans, text, encoded, report, package=result_package,
                             index=result_index, settings=settings)
    paths = {kind: plan.path for kind, plan in plans.items()}
    return str(paths.get("txt", "")), str(paths.get("json", ""))



def _export_tags(record, categories, include_scores, include_ratings, replace_underscores):
    tags = {}
    for category in categories:
        values = record.get(category, {})
        if replace_underscores:
            values = {name.replace("_", " "): score for name, score in values.items()}
        tags[category] = values if include_scores else list(values)
    if include_ratings and 'ratings' in record:
        tags['ratings'] = record['ratings']
    return tags


def compact_region_result(detail, *, include_full=True, include_scores=False,
                          include_ratings=False, include_caption=False,
                          include_aggregate=False, include_history=False,
                          include_regions=True, include_general=True, include_character=True,
                          depth_mode="all", depth_level=0, collect_mask=None, coordinate_profiles=None):
    if not isinstance(detail, dict) or not isinstance(detail.get('full_image'), dict) or not isinstance(detail.get('detectors'), dict):
        raise ValueError('Connect results_json containing full_image and detectors')
    if depth_mode not in ('all', 'exact', 'up_to'):
        raise ValueError('depth_mode: choose all, exact or up_to')
    if type(depth_level) is not int or depth_level < 0:
        raise ValueError('depth_level must be a nonnegative integer')

    def includes_depth(depth):
        if depth_mode == 'all':
            return True
        if depth_mode == 'exact':
            return depth == depth_level
        return depth <= depth_level

    include_full = include_full and includes_depth(0)
    result = {key: detail[key] for key in ('image_id', 'image_path', 'image_index', 'image_size') if key in detail}
    categories = [name for name, enabled in (('general', include_general), ('character', include_character)) if enabled]
    replace_underscores = detail.get('settings', {}).get('options', {}).get('replace_underscores', True)
    if include_full:
        result['full'] = {'depth': 0, **_export_tags(
            detail['full_image'], categories, include_scores, include_ratings, replace_underscores)}
    if include_caption:
        from .comfy_evidence import formatted_text
        merged = dict(detail.get('merged_tags', detail['full_image']))
        for category in ('general', 'character'):
            if category not in categories:
                merged.pop(category, None)
        result['caption'] = formatted_text(detail, merged)
    if include_regions:
        result['regions'] = []
    for source, regions in (detail['detectors'].items() if include_regions else ()):
        for region in regions:
            depth = region.get('depth', 1)
            if not includes_depth(depth):
                continue
            entry = {'source': source, 'region_id': region['region_id'], 'bbox': region['bbox'], 'depth': depth}
            if coordinate_profiles is not None:
                crop = (region.get('view') or {}).get('crop_bbox', region.get('crop_bbox'))
                if crop is not None:
                    entry['crop_bbox'] = crop
            for key in ('region_uid', 'parent_region_uid', 'stage_id'):
                if key in region:
                    entry[key] = region[key]
            entry.update(_export_tags(region, categories, include_scores, include_ratings, replace_underscores))
            if include_aggregate and isinstance(region.get('aggregate'), dict):
                entry['aggregate'] = _export_tags(region['aggregate'], categories, include_scores, include_ratings, replace_underscores)
            if include_history:
                for key in ('decisions', 'postprocessing_history', 'route_history'):
                    if key in region:
                        entry[key] = region[key]
            if collect_mask is not None and region.get('mask_png'):
                collect_mask(entry, region['mask_png'])
            result['regions'].append(entry)
    if include_history:
        if 'rule_history' in detail:
            result['rule_history'] = detail['rule_history']
        if 'decisions' in detail:
            result['decisions'] = detail['decisions']
        if include_full:
            for key in ('decisions', 'postprocessing_history'):
                if key in detail['full_image']:
                    result['full'][key] = detail['full_image'][key]
    if coordinate_profiles is not None:
        from .Scripts.coordinate_export import annotate
        annotate(result, coordinate_profiles, all_rows=(r for rows in detail['detectors'].values() for r in rows))
    return result


def _binary_mask(encoded, image_size):
    from PIL import Image
    png = b64decode(encoded, validate=True)
    with Image.open(BytesIO(png), formats=['PNG']) as mask:
        if mask.size != tuple(image_size or ()):
            raise ValueError('SAM mask size must match the original frame')
        if mask.mode == 'L':
            colors = mask.getcolors(2)
            if colors is not None and all(value in (0, 255) for _, value in colors):
                return png
        elif mask.mode == '1':
            with mask.convert('L') as binary, BytesIO() as stream:
                binary.save(stream, format='PNG')
                return stream.getvalue()
        raise ValueError('SAM mask must be a single-channel binary PNG (0/255)')


def _publish_mask_assets(root, name, assets):
    """Publish an immutable directory, so prior JSON references survive overwrite failures."""
    destination = root / name
    if not destination.exists() and not destination.is_symlink():
        with TemporaryDirectory(prefix='.wdv3-mask-stage-', dir=root) as temp:
            staged = Path(temp) / 'assets'
            staged.mkdir()
            for asset, (data, _) in assets.items():
                (staged / asset).write_bytes(data)
            try:
                staged.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
            else:
                return
    if destination.is_symlink() or destination.resolve() != destination:
        raise ValueError('SAM mask asset directory must not redirect outside the export')
    for asset, (data, _) in assets.items():
        path = destination / asset
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise ValueError(f'Conflicting SAM mask asset: {path}')


class MaskExportAssets:
    """Collect masks for one output JSON and publish them before that JSON."""
    def __init__(self):
        self._assets = {}

    def add(self, index, frame, source, entry, encoded):
        png = _binary_mask(encoded, frame.get('image_size'))
        key = [index, frame.get('image_id'), source, entry.get('region_uid', entry['region_id'])]
        identity = json.dumps(key, ensure_ascii=False).encode('utf8')
        asset = sha256(identity + b'\0' + png).hexdigest() + '.png'
        if asset in self._assets:
            raise ValueError(f'Duplicate SAM mask asset: {key!r}')
        self._assets[asset] = (png, entry)

    def _folder(self):
        digest = sha256(''.join(sorted(self._assets)).encode('ascii')).hexdigest()
        return f'wdv3-masks-{digest}'

    def link(self):
        folder = self._folder()
        for asset, (_, entry) in self._assets.items():
            entry['mask_asset'] = f'{folder}/{asset}'

    def __bool__(self):
        return bool(self._assets)

    def publish(self, root):
        if self:
            _publish_mask_assets(root, self._folder(), self._assets)


def save_region_results(results_json, directory, filename, *, result_index=0, write_mode='error',
                        results=None, include_masks=False, **options):
    if write_mode not in ('error', 'skip', 'overwrite'):
        raise ValueError('write_mode: choose error, skip or overwrite')
    if (results_json is None) == (results is None):
        raise ValueError('Save Compact JSON: подключите ровно один вход — results_json или results.')
    if include_masks and results is None:
        raise ValueError('Save Compact JSON: include_masks требует вход results.')
    if results is not None:
        if any(value.kind != 'results' for value in results):
            raise ValueError('Save Compact JSON: вход results требует итоговые WDV3_RESULTS.')
        frames = [frame for value in results for frame in value.data()['frames']]
    else:
        frames = results_json
    if not frames or not -1 <= result_index < len(frames):
        raise ValueError(f'result_index {result_index} is outside the available results')
    root, name = _result_destination(directory, filename)
    target = root / f'{name}.regions.json'
    if include_masks and write_mode != 'overwrite' and (target.exists() or target.is_symlink()):
        if write_mode == 'skip' and target.is_file():
            return str(target), 'skipped'
        raise FileExistsError(target)
    selected = range(len(frames)) if result_index == -1 else [result_index]
    images, assets = [], MaskExportAssets()
    for index in selected:
        detail = frames[index] if results is not None else json.loads(frames[index])

        def collect_mask(entry, encoded):
            assets.add(index, detail, entry['source'], entry, encoded)

        images.append(compact_region_result(detail, collect_mask=collect_mask if include_masks else None, **options))
    assets.link()
    version = 2 if options.get('coordinate_profiles') is not None else 1
    payload = json.dumps(dict(schema_version=version, images=images), ensure_ascii=False,
                          indent=2, allow_nan=False)
    root.mkdir(parents=True, exist_ok=True)
    assets.publish(root)
    if write_mode == 'overwrite':
        from .Scripts.io_utils import atomic_write_text
        atomic_write_text(target, payload)
    elif assets:
        # Write the entire JSON before making it visible; do not replace a concurrent creator.
        with TemporaryDirectory(prefix='.wdv3-json-stage-', dir=root) as temp:
            staged = Path(temp) / 'result.json'
            staged.write_text(payload, encoding='utf-8')
            try:
                if os.name == 'nt':
                    staged.rename(target)
                else:
                    os.link(staged, target)
            except FileExistsError:
                if write_mode == 'skip' and target.is_file():
                    return str(target), 'skipped'
                raise
    else:
        try:
            with target.open('x', encoding='utf-8') as stream:
                stream.write(payload)
        except FileExistsError:
            if write_mode == 'skip' and target.is_file():
                return str(target), 'skipped'
            raise
    return str(target), 'written'
