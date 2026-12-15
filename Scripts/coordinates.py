"""Pure export profiles. Canonical xyxy values never pass through display rounding."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from math import ceil, floor, isfinite
from string import Formatter


ANCHORS = {
    'top_left': (0, 0), 'top': (.5, 0), 'top_right': (1, 0),
    'left': (0, .5), 'center': (.5, .5), 'right': (1, .5),
    'bottom_left': (0, 1), 'bottom': (.5, 1), 'bottom_right': (1, 1),
}
ORIGINS = ('standard', 'top_left', 'center', 'top_right', 'bottom_left', 'bottom_right')
RANGES = {'normalized': (0, 1), 'percent': (0, 100), 'signed': (-1, 1)}
ROUNDING = {'nearest': ROUND_HALF_EVEN, 'floor': ROUND_FLOOR, 'ceil': ROUND_CEILING}
ORDERS = ('x1,y1,x2,y2', 'x,y,w,h', 'cx,cy,w,h')
PRESETS = {
    'pixels': {}, 'normalized': dict(units='normalized'),
    'xywh': dict(order=ORDERS[1]), 'center_xywh': dict(order=ORDERS[2]),
    'YOLO': dict(units='normalized', order=ORDERS[2]),
    'MOSS Draft': {},
    'MOSS Layout': dict(order='y1,x1,y2,x2', origin='center', enclosure=True),
}
DEFAULT = dict(name='box', units='pixels', minimum=0, maximum=1000, order=ORDERS[0],
               anchor='top_left', origin='standard', invert_x=False, invert_y=False,
               reference='image', box='bbox', precision=-1, rounding='nearest',
               enclosure=False, template='')


def number(value):
    return type(value) in (float, int) and isfinite(value)


def profile(preset='pixels', **fields):
    if preset not in PRESETS or fields.keys() - DEFAULT.keys():
        raise ValueError('Unknown coordinate preset or field')
    p = {**DEFAULT, **PRESETS[preset], **fields}
    for key, choices in [('units', ('pixels', *RANGES, 'custom')), ('anchor', ANCHORS),
                         ('origin', ORIGINS), ('box', ('bbox', 'crop_bbox')),
                         ('reference', ('image', 'parent')), ('rounding', ROUNDING)]:
        if not isinstance(p[key], str) or p[key] not in choices:
            raise ValueError(f'Invalid coordinate {key}')
    for key in ('name', 'template', 'order'):
        if not isinstance(p[key], str):
            raise ValueError(f'Expected text for {key}')
    if not p['name'].strip() or p['name'] != p['name'].strip():
        raise ValueError('Invalid coordinate profile name')
    if not all(type(p[k]) is bool for k in ('invert_x', 'invert_y', 'enclosure')):
        raise ValueError('Expected boolean for invert_x, invert_y and enclosure')
    if type(p['precision']) is not int or not -1 <= p['precision'] <= 15:
        raise ValueError('Invalid precision: expected -1 to 15')
    a, b = p['minimum'], p['maximum']
    if not (number(a) and number(b) and a < b and isfinite(b-a)):
        raise ValueError('Expected finite minimum < maximum')
    names = [s.strip() for s in p['order'].split(',')]
    if not any(sorted(names) == sorted(order.split(',')) for order in ORDERS):
        raise ValueError('order: permute x1,y1,x2,y2 or x,y,w,h or cx,cy,w,h')
    p['order'] = ','.join(names)
    for _, field, spec, conversion in Formatter().parse(p['template']):
        if field is not None and (field not in names or spec or conversion):
            raise ValueError(f'template: expected a plain field from {p["order"]}')
    return p


def profiles(values):
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError('Expected a nonempty coordinate profile list')
    result = []
    seen = set()
    for value in values:
        if not isinstance(value, dict):
            raise ValueError('Invalid coordinate profile')
        p = profile(**value)
        if p['name'] in seen:
            raise ValueError('Duplicate coordinate profile: ' + p['name'])
        seen.add(p['name'])
        result.append(p)
    return result


def bounds(size):
    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
            any(type(n) is not int or n <= 0 for n in size)):
        raise ValueError('Expected positive integer image_size [width,height]')
    return [0, 0, *size]


def checked_box(box, size):
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or not all(map(number, box))
            or not 0 <= box[0] < box[2] <= size[0] or not 0 <= box[1] < box[3] <= size[1]):
        raise ValueError(f'Invalid pixel bbox {box!r} for {size}')
    return list(box)


def _axis(value, length, axis, p):
    inverse = p['invert_x' if axis == 0 else 'invert_y']
    origin = p['origin']
    offset = ANCHORS.get(origin, (0, 0))[axis] * length
    if p['enclosure'] and origin == 'center':
        offset = length // 2
    distance = (offset-value) if inverse else (value-offset)
    if p['units'] == 'pixels':
        return distance
    a, b = RANGES.get(p['units'], (p['minimum'], p['maximum']))
    base = (b if inverse else a) if origin == 'standard' else 0
    return base + (distance / length) * (b-a)


def _round(value, p):
    digits = p['precision']
    if not isfinite(value):
        raise ValueError('Non-finite coordinate')
    if digits == -1:
        return value
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUNDING[p['rounding']])
    return int(rounded) if digits == 0 else float(rounded) or 0.


def project(box, reference, p):
    """Project validated pixel bounds relative to a validated image or parent."""
    local = [v-reference[i % 2] for i, v in enumerate(box)]
    if p['enclosure']:
        local = [(floor if i < 2 else ceil)(round(v, 9)) for i, v in enumerate(local)]
    axes = []
    for i in (0, 1):
        length = reference[i+2] - reference[i]
        axes.append(sorted(_axis(v, length, i, p) for v in local[i::2]))
    (x1, x2), (y1, y2) = axes
    w, h = x2-x1, y2-y1
    ax, ay = ANCHORS[p['anchor']]
    fields = dict(x1=x1, x2=x2, y1=y1, y2=y2, x=x1+ax*w, y=y1+ay*h,
                  cx=x1+w/2, cy=y1+h/2, w=w, h=h)
    values = {key: _round(fields[key], p) for key in p['order'].split(',')}
    out = {'bbox': list(values.values())}
    if p['template']:
        out['text'] = p['template'].format_map(values)
    if (p['units']=='pixels' and p['reference']=='image' and not p['invert_x'] and not p['invert_y']):
        if p['origin']=='center' and p['order']=='y1,x1,y2,x2' and p['enclosure']:
            out.update(bbox_coord_space='abs_centralized', bbox_format='yxyx')
        elif p['origin'] in ('standard','top_left') and p['order']==ORDERS[0]:
            out.update(bbox_coord_space='abs', bbox_format='xyxy')
    return out
