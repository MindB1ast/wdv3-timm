"""Model-free comparison of frozen tag sets and independent human labels."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .tag_names import canonical_tag, parse_tags


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Outside dataset: {name}')
    return path


def dataset(root, *, read_txt=False, dataset_id=None):
    root = Path(root).resolve(strict=True)
    identity = dataset_id or digest(str(root))
    frames, labels, used = {}, {}, set()
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if any(s.startswith('.') or s.endswith('.package') for s in relative.parts):
            continue
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp', '.bmp') or not path.is_file():
            continue
        name = relative.as_posix()
        checksum = sha256(inside(root, name).read_bytes()).hexdigest()
        key = digest([identity, name, checksum])
        frames[name] = dict(key=key, sha256=checksum, category=relative.parent.as_posix())
        entry = labels[key] = dict(positive=[], negative=[], files={})
        if not read_txt:
            continue
        for field, suffix in [('positive', '.txt'), ('negative', '.negative.txt')]:
            file = inside(root, relative.with_suffix(suffix))
            if not file.exists():
                continue
            if file in used:
                raise ValueError(f'Ambiguous label: {file}')
            used.add(file)
            data = file.read_bytes()
            entry['files'][field] = dict(path=file.relative_to(root).as_posix(), sha256=sha256(data).hexdigest())
            entry[field] = sorted(parse_tags(data.decode('utf-8-sig')))
        conflict = set(entry['positive']).intersection(entry['negative'])
        if conflict:
            raise ValueError(f'Conflicting labels {name}: {sorted(conflict)}')
    if not frames:
        raise ValueError('No dataset images')
    orphans = sorted(p.relative_to(root).as_posix() for p in root.rglob('*.txt')
                     if read_txt and p.resolve() not in used
                     and not any(s.startswith('.') for s in p.relative_to(root).parts))
    return dict(schema=1, dataset=identity, frames=frames, labels=labels, orphans=orphans,
                source='verified_txt' if read_txt else 'unlabelled', events=[], parent=None)


def read(path):
    return json.loads(Path(path).read_bytes())


def archive(folder, reference):
    """Two variants of the same benchmark, not two independent experiments."""
    folder = Path(folder)
    manifest = read(inside(folder, 'manifest.json'))
    records = read(inside(folder, 'per-image.json'))
    runs = {side: {} for side in ('full', 'regional')}
    for row in records:
        name = row['image']
        if name in runs['full']:
            raise ValueError(f'Duplicate image: {name}')
        frame = reference['frames'].get(name)
        if not frame or frame['sha256'] != manifest['reference_hashes'].get(name):
            raise ValueError(f'Unverified archive image: {name}')
        for side, run in runs.items():
            if not isinstance(row.get(side), list):
                raise ValueError(f'Missing {side}: {name}')
            run[name] = dict(snapshot_id=digest([manifest['revision'], row, side]),
                             tags=sorted(parse_tags(row[side])), variant=side,
                             unknown=row['unknown_reference'], model=manifest['model_profile'],
                             settings=manifest['options'], detections=row['detections'] if side == 'regional' else {})
    if len(records) != manifest['images']:
        raise ValueError('Incomplete benchmark')
    return runs['full'], runs['regional']


def merged_tags(record):
    if not isinstance(record, dict):
        raise ValueError('Missing merged tags')
    if 'general' in record or 'character' in record:
        return sorted(parse_tags([*record.get('general', {}), *record.get('character', {})]))
    for key in ('taglist', 'caption'):
        if key in record:
            return sorted(parse_tags(record[key]))
    raise ValueError('Missing merged tags')


def packages(folder, root, reference):
    from PIL import Image, ImageOps
    folder, root = Path(folder).resolve(), Path(root).resolve()
    files = [folder / 'manifest.json'] if (folder / 'manifest.json').exists() else sorted(
        folder.rglob('*.package/manifest.json'))
    if not files:
        raise ValueError(f'No result packages: {folder}')
    run = {}
    for file in files:
        raw = inside(folder, file).read_bytes()
        item = json.loads(raw)
        if item.get('schema_version') not in (1, 2) or not item.get('snapshot_id') or not item.get('image_key'):
            raise ValueError(f'Invalid snapshot: {file}')
        source = item['image_source']
        name = source.get('dataset_relative_path') or source.get('path') or source.get('original_id')
        if not name:
            raise ValueError(f'Missing source: {file}')
        path = inside(root, name)
        name = path.relative_to(root).as_posix()
        if name in run:
            raise ValueError(f'Duplicate package: {name}')
        if name not in reference['frames']:
            raise ValueError(f'Unknown source: {name}')
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
            if list(image.size) != item['image_size'] or sha256(image.tobytes()).hexdigest() != item['image_digest']:
                raise ValueError(f'Image mismatch: {name}')
        run[name] = {k: item.get(k) for k in ('snapshot_id', 'settings', 'model', 'full_image',
                                              'regions', 'history', 'merged', 'member_scores')}
        run[name].update(tags=merged_tags(item.get('merged')), checksum=sha256(raw).hexdigest())
    return run


def compare(reference, after, before=None):
    """Keep observed transitions independent of the selected reference."""
    rows, unmatched = [], []
    for name, frame in reference['frames'].items():
        if name not in after or (before is not None and name not in before):
            unmatched.append(name)
            continue
        old = set(before[name]['tags']) if before is not None else set()
        new = set(after[name]['tags'])
        labels = reference['labels'][frame['key']]
        positive, negative = set(labels['positive']), set(labels['negative'])
        for tag in sorted(old | new | positive | negative):
            delta = ('single' if before is None else 'same' if (tag in old) == (tag in new)
                     else 'added' if tag in new else 'removed')
            expected = 'positive' if tag in positive else 'negative' if tag in negative else 'unknown'
            if expected == 'unknown':
                status = 'unchecked'
            elif expected == 'positive':
                status = ('restored' if delta == 'added' else 'lost' if delta == 'removed'
                          else 'correct' if tag in new else 'missing')
            else:
                status = ('error' if delta == 'added' else 'fixed' if delta == 'removed'
                          else 'forbidden' if tag in new else 'correct')
            rows.append(dict(name=name, tag=tag, delta=delta, status=status, expected=expected,
                             old=tag in old if before is not None else None, new=tag in new))
    summary = dict(pairs=len(rows), images=len(reference['frames'])-len(unmatched),
                   changed=len({r['name'] for r in rows if r['delta'] in ('added','removed')}),
                   counts=dict(Counter(r['status'] for r in rows)))
    return dict(schema=1, reference=reference, base=digest(reference), before=before, after=after,
                comparison=digest([before, after]), rows=rows, unmatched=unmatched, summary=summary)


def apply_feedback(report, feedback, current=None):
    """Apply one ordered session to its pinned base; reject stale edits atomically."""
    base = report['reference']
    if (feedback.get('schema') != 1 or feedback.get('base') != report['base']
            or digest(base) != report['base'] or feedback.get('comparison') != report['comparison']
            or digest([report['before'], report['after']]) != report['comparison']
            or not isinstance(feedback.get('events'), list)):
        raise ValueError('Feedback does not match report')
    current = base if current is None else current
    result = deepcopy(current)
    seen = {e['id']: e for e in result['events']}
    latest = {(e['key'], e['tag']): e['id'] for e in result['events']}
    if result['dataset'] != base['dataset'] or result['frames'] != base['frames']:
        raise ValueError('Different dataset')
    changed = False
    for event in feedback['events']:
        if not isinstance(event, dict) or not all(isinstance(event.get(k), str) and event[k].strip()
                                                 for k in ('id','key','tag','time','decision')):
            raise ValueError('Invalid event')
        uid, key, tag, action = (event[k] for k in ('id','key','tag','decision'))
        if (key not in base['labels'] or parse_tags(tag) != [tag] or tag != canonical_tag(tag)
                or action not in ('positive','negative','later')):
            raise ValueError('Invalid image, tag or decision')
        entry = dict(event, base=report['base'], comparison=report['comparison'])
        if uid in seen:
            if seen[uid] != entry:
                raise ValueError(f'Conflicting event: {uid}')
            continue
        if current != base or event.get('previous') != latest.get((key,tag)):
            raise ValueError(f'Stale feedback: {tag}. Reopen with the current reference.')
        if action != 'later':
            labels = result['labels'][key]
            for field in ('positive','negative'):
                tags = set(labels[field])
                tags.discard(tag)
                if action == field:
                    tags.add(tag)
                labels[field] = sorted(tags)
        latest[key,tag] = uid
        seen[uid] = entry
        result['events'].append(entry)
        changed = True
    if changed:
        result['parent'] = report['base']
    return result


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def version(path, reference):
    data = read(path)
    if (data.get('schema') != 1 or digest(data) != Path(path).stem or
            data['dataset'] != reference['dataset'] or data['frames'] != reference['frames']):
        raise ValueError('Reference checksum or dataset mismatch')
    return data


def release(folder, report, feedback):
    """Exactly one successor per base in this store; rename only complete directories."""
    root = Path(folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = apply_feedback(report, feedback)
    if not feedback['events']:
        raise ValueError('Empty session')
    target = inside(root, report['base'])
    filename = digest(data) + '.json'
    if not target.exists():
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / 'version'
            stage.mkdir()
            write_json(stage / filename, data)
            try:
                stage.rename(target)
            except OSError:
                if not target.exists():
                    raise
    path = inside(target, filename)
    if not path.is_file() or read(path) != data:
        raise ValueError(f'Stale feedback: successor already exists in {target}')
    return path
