"""ComfyUI adapter for named, serializable coordinate profiles."""
from comfy_api.latest import io
from .Scripts import coordinates as coords
from .comfy_input_help import string_input

PROFILES = io.Custom('WDV3_COORDINATE_PROFILES')


def build_profiles(previous_profiles=None, preset='pixels', profile_name='box',
                   coordinate_order='', units='preset', origin='preset', enclosure='preset', **fields):
    # Resolve inherited fields on the backend, including API prompts without JS.
    if coordinate_order.strip():
        fields['order'] = coordinate_order
    if origin != 'preset':
        fields['origin'] = origin
    if units != 'preset':
        fields['units'] = units
    if enclosure != 'preset':
        fields['enclosure'] = enclosure == 'outward'
    current = coords.profile(preset, name=profile_name, **fields)
    return coords.profiles([*(previous_profiles or ()), current])


class WDCoordinateSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        def combo(name, choices, tooltip):
            return io.Combo.Input(name, options=list(choices), default=next(iter(choices)), tooltip=tooltip)

        return io.Schema(node_id='WDV3CoordinateSettings', display_name='WDV3 Coordinate Settings',
            category='WDV3/Output',
            description='Преобразует пиксельные рамки только при сохранении. Для нескольких форматов соедините ноды в цепочку. Явные поля заменяют настройки пресета.',
            inputs=[
                string_input('profile_name', default='box', tooltip='Уникальное имя формата в coordinates.'),
                combo('preset', coords.PRESETS, 'MOSS Layout — пиксельные углы yxyx от центра холста. YOLO — относительные центр и размеры.'),
                string_input('coordinate_order', default='', tooltip='Пусто — порядок пресета. Любая перестановка x1,y1,x2,y2 или x,y,w,h или cx,cy,w,h.'),
                combo('box', ['bbox','crop_bbox'], 'Рамка детекции либо фактическая вырезка WD без внешней заливки.'),
                combo('reference', ['image','parent'], 'Относительно кадра или рамки родителя. У корневых областей опора — кадр.'),
                combo('units', ['preset','pixels',*coords.RANGES,'custom'], 'normalized: 0…1, percent: 0…100, signed: −1…1, custom: minimum…maximum.'),
                io.Float.Input('minimum', default=0., min=-1e9, max=1e9, tooltip='Нижняя граница custom.'),
                io.Float.Input('maximum', default=1000., min=-1e9, max=1e9, tooltip='Верхняя граница custom.'),
                combo('origin', ['preset',*coords.ORIGINS], 'Начало осей. standard сохраняет границы диапазона. Явный ноль сдвигает диапазон.'),
                combo('anchor', coords.ANCHORS, 'Точка рамки для x,y,w,h. Поля cx,cy всегда означают центр самой рамки.'),
                io.Boolean.Input('invert_x', default=False, tooltip='Изменить направление X. Ширина остаётся положительной.'),
                io.Boolean.Input('invert_y', default=False, tooltip='Изменить направление Y. Высота остаётся положительной.'),
                combo('enclosure', ['preset','none','outward'], 'outward — охватить дробные границы целыми пикселями до преобразования, как MOSS Layout.'),
                io.Int.Input('precision', default=-1, min=-1, max=15, tooltip='Знаков после запятой; −1 — без округления вывода.'),
                combo('rounding', coords.ROUNDING, 'Округлять к ближайшему, вниз или вверх при precision ≥ 0.'),
                string_input('template', default='', multiline=True, tooltip='Строка для каждой рамки, например <bbox>{y1},{x1},{y2},{x2}</bbox>. Имена из coordinate_order.'),
                PROFILES.Input('previous_profiles', optional=True, tooltip='Добавить этот профиль после предыдущих.')],
            outputs=[PROFILES.Output('coordinate_profiles', tooltip='Профили для Save Compact JSON, Result Save Settings или следующей Coordinate Settings.')])

    @classmethod
    def execute(cls, **values):
        return io.NodeOutput(build_profiles(**values))
