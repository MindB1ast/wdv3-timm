"""Versioned coordinate annotations for compact JSON and on-disk package manifests."""
from copy import deepcopy
import json
from pathlib import Path

from .coordinates import bounds, checked_box, number, profiles, project


def _detection(row):
    return row.get('detection_bbox', row.get('bbox'))


def _parent(row):
    return row.get('parent_key') or row.get('parent_region_uid')


def annotate(image, settings, *, all_rows=None):
    """Enrich an export copy. all_rows includes ancestors omitted by depth filtering."""
    settings = profiles(settings)
    size = image.get('image_size')
    frame = bounds(size)
    if not (image.get('image_id') or image.get('image_key') or image.get('image_path')):
        raise ValueError('Coordinate export requires an image identity')
    regions = image.get('regions', [])
    index = {}
    for row in regions if all_rows is None else all_rows:
        key = row.get('region_key') or row.get('region_uid')
        if key is not None:
            if not isinstance(key, str) or not key or key in index:
                raise ValueError('Invalid or duplicate region identity')
            index[key] = row
    image['coordinate_profiles'] = settings
    for row in regions:
        parent = _parent(row)
        reference = frame
        if parent is not None:
            if not isinstance(parent, str) or not parent or parent == (row.get('region_key') or row.get('region_uid')):
                raise ValueError('Invalid parent identity')
            if parent in index:
                parent_box = _detection(index[parent])
            else:
                parent_box = row.get('parent_bbox')
            if parent_box is None:
                raise ValueError(f'Missing parent bbox: {parent}')
            reference = row['parent_bbox'] = checked_box(parent_box, size)
        elif row.get('depth', 1) > 1 and any(p['reference']=='parent' for p in settings):
            raise ValueError('Missing parent identity')
        detection = checked_box(_detection(row), size)
        crop = (row.get('view') or {}).get('crop_bbox', row.get('crop_bbox'))
        if crop is not None:
            row['crop_bbox'] = checked_box(crop, size)
        row['coordinates'] = {}
        for p in settings:
            box = detection if p['box']=='bbox' else crop
            if box is None:
                raise ValueError(f"{p['name']}: missing crop_bbox")
            row['coordinates'][p['name']] = project(box, reference if p['reference']=='parent' else frame, p)
    return image


def _images(document):
    if not isinstance(document, dict) or type(document.get('schema_version')) is not int or document['schema_version'] not in (1, 2):
        raise ValueError('Unsupported coordinate file schema_version')
    if 'images' in document:
        images = document['images']
    elif 'snapshot_id' in document and 'image' in document:
        images = [document]
    else:
        raise ValueError('Expected .regions.json or .package/manifest.json')
    if not isinstance(images, list) or not images or any(not isinstance(i, dict) for i in images):
        raise ValueError('Invalid coordinate images')
    return images


def validate_document(document):
    """Validate profiles by re-computing them, never by guessing units from values."""
    for image in _images(document):
        size = image.get('image_size')
        regions = image.get('regions', [])
        if not isinstance(regions, list):
            raise ValueError('Invalid regions')
        if regions or size is not None:
            bounds(size)
        for row in regions:
            if not isinstance(row, dict):
                raise ValueError('Invalid region')
            checked_box(row.get('bbox'), size)
            if 'detection_bbox' in row:
                from .regions import pixel_box
                if list(pixel_box(checked_box(row['detection_bbox'], size))) != row['bbox']:
                    raise ValueError('Inconsistent package detection_bbox')
        if document['schema_version']==2:
            for row in regions:
                coordinates = row.get('coordinates')
                if not isinstance(coordinates, dict):
                    raise ValueError('Missing coordinate representations')
                for item in coordinates.values():
                    if (not isinstance(item, dict) or not isinstance(item.get('bbox'), list)
                            or len(item['bbox']) != 4 or not all(map(number, item['bbox']))):
                        raise ValueError('Expected four finite numbers in coordinate bbox')
            expected = annotate(deepcopy(image), image.get('coordinate_profiles'))
            if expected != image:
                raise ValueError('Inconsistent coordinate representations or metadata')
        elif 'coordinate_profiles' in image or any('coordinates' in r for r in regions):
            raise ValueError('Coordinate profiles require schema_version=2')
    return document


def load_export(path):
    """Read the exported metadata, leaving image and mask references relative."""
    return validate_document(json.loads(Path(path).read_bytes()))


def reexport(path, destination, settings):
    """Create a sibling JSON so existing relative asset links remain valid."""
    source, target = Path(path).resolve(), Path(destination).resolve()
    if source.parent != target.parent:
        raise ValueError('Re-export next to the original to preserve relative assets')
    data = load_export(source)
    for image in _images(data):
        annotate(image, settings)
    data['schema_version'] = 2
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with target.open('x', encoding='utf-8') as stream:
        stream.write(encoded)
    return target
