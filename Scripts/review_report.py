"""Local, offline review gallery. Only generated relative asset names enter the UI."""
import json
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image, ImageOps

from .tag_review import inside, write_json
from .tag_names import canonical_tag


def _trace(record, wanted):
    """Keep tag-indexed decisions, including rejected scores, for displayed tags."""
    result = {}

    def visit(value, path):
        if isinstance(value, dict):
            tag = value.get('tag')
            if isinstance(tag, str) and canonical_tag(tag) in wanted:
                result.setdefault(canonical_tag(tag), {})[path] = value
                return
            for key, child in value.items():
                if canonical_tag(key) in wanted and path.split('.')[-1] != 'member_scores' and not (
                        isinstance(child,dict) and key in ('local','aggregate','raw_scores','decisions',
                                                         'general','character','ratings','member_scores')):
                    result.setdefault(canonical_tag(key), {})[path] = child
                else:
                    visit(child, f'{path}.{key}')
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, f'{path}.{i}')

    visit(record, 'WD')
    return result


def _detail(item, image, folder, wanted):
    model = item.get('model') or {}
    if isinstance(model, dict):
        model = model.get('repo_id') or model.get('name') or model
    sources = []
    for region in item.get('regions') or []:
        box = region['bbox']
        if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
            raise ValueError('Invalid review crop')
        crop = image.crop(tuple(box))
        crop.thumbnail((320,320))
        name = f"{item['checksum']}-{len(sources)}.jpg"
        crop.save(folder / name)
        sources.append(dict(source=region['source'], crop=name,
                            trace=_trace({'local':region['local'], 'aggregate':region.get('aggregate')}, wanted)))
    if item.get('full_image'):
        sources.append(dict(source='Кадр', trace=_trace(item['full_image'], wanted)))
    if item.get('merged') or item.get('history'):
        sources.append(dict(source='Итог', trace=_trace([item.get('merged'), item.get('history')], wanted)))
    return dict(model=model, sources=sources, unknown=item.get('unknown', []), variant=item.get('variant'))


def render(report, root, output):
    root, output = Path(root).resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix='review-', dir=output))
    write_json(folder / 'comparison.json', report)
    view = {k:report[k] for k in ('base','comparison','summary','rows','unmatched')}
    ref = report['reference']
    view.update(frames={}, events=ref['events'], orphans=ref['orphans'], labels=ref['labels'])
    tags = {}
    for row in report['rows']:
        tags.setdefault(row['name'], set()).add(row['tag'])
    for name, info in ref['frames'].items():
        if name in report['unmatched']:
            continue
        with Image.open(inside(root, name)) as src:
            image = ImageOps.exif_transpose(src).convert('RGB')
        frame = view['frames'][name] = dict(info)
        for side in ('before','after'):
            if report[side] is not None:
                frame[side] = _detail(report[side][name], image, folder, tags.get(name,set()))
        image.save(folder / (info['key']+'.jpg'), quality=91)
        image.thumbnail((520,420))
        image.save(folder / (info['key']+'-small.jpg'), quality=85)
    template = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    encoded = json.dumps(view, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    path = folder / 'report.html'
    path.write_text(template.replace('/*DATA*/', encoded), encoding='utf-8')
    return path
