"""ComfyUI V3 nodes for editable policies, SAM, folders and result inspection."""
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io
from .comfy_input_help import string_input
from .comfy_coordinate_nodes import PROFILES, WDCoordinateSettings
import folder_paths
from comfy.utils import ProgressBar

from .comfy_nodes import ROOT, model_directory
from .comfy_processing import (file_frame, scan_folder,
                               segment_frames, tag_folder, tensor_frame)
from .Scripts.tag_utils import parse_tags, parse_additions, parse_regex, REGEX_RULE_FIELDS
from .Scripts.evidence import Bundle
from .Scripts.preprocess import GLOBAL_EXCLUDED_REGION_TAGS

RULES = io.Custom("WDV3_RULES")
OPTIONS = io.Custom("WDV3_OPTIONS")
RESULT_PACKAGE = io.Custom("WDV3_RESULT_PACKAGE")
SAVE_SETTINGS = io.Custom("WDV3_RESULT_SAVE_SETTINGS")
DETECTORS = io.Custom("WDV3_DETECTORS")
SAM_MODEL = io.Custom("WDV3_SAM_MODEL")
SAM_SOURCES = io.Custom("WDV3_SAM_SOURCES")
SAM_REGIONS = io.Custom("WDV3_SAM_REGIONS")
FILES = io.Custom("WDV3_FILES")
MODEL = io.Custom("WDV3_MODEL")
RESULTS = io.Custom("WDV3_RESULTS")

LITERAL_HELP = (' Буквальные имена: blue eyes = blue_eyes. Список через запятые или переводы строк; '
                'пробел внутри имени не разделяет теги. Regex-метасимволы здесь буквальные.')
REGEX_HELP = ('Каждый шаблон пишите с новой строки. Достаточно совпадения с любым шаблоном '
              'или тегом из соответствующего буквального списка. Проверяется полное имя тега '
              'с подчёркиваниями и с учётом регистра. .* означает любые символы: '
              '.*girl.* находит 1girl и 6+girls, .*_eyes находит blue_eyes. '
              'Пробелы и запятые являются частью шаблона. Пустое поле не добавляет regex-ограничений.')


def literal_input(name, **kwargs):
    kwargs['tooltip'] = kwargs.get('tooltip', '') + LITERAL_HELP
    return string_input(name, **kwargs)


def regex_inputs(fields):
    labels = {'exclude_from_region': 'require_full_confirmation_regex'}
    descriptions = {
        'remove_tags': (
            'Убрать совпавшие теги из общего caption независимо от того, какой источник их дал. '
            'Например, .*black.* убирает из итоговой строки black_hair и black_footwear.'),
        'remove_tags_from_full': (
            'Доверить мелкие детали вырезкам, если этот источник нашёл хотя бы один регион. '
            'Например, у детектора головы шаблон hair_flower|.*hairpin не даст полному кадру '
            'добавить hair_flower в caption. В тегах кадра hair_flower останется; регион '
            'по своим правилам может добавить flower_hairpin.'),
        'remove_tags_from_region': (
            'Убрать из вырезок этого источника семейство тегов, которым от него не стоит доверять. '
            r'Например, [0-9]+\+?(girls?|boys?) удалит 1girl и 6+girls из регионов лица, '
            'но оставит smile. Полный кадр и другие источники всё ещё могут дать теги количества в caption.'),
        'exclude_from_region': (
            'Сохранить правильное описание вырезки, не перенося его автоматически в общий caption. '
            'Например, 1(girl|boy) оставит 1girl в вырезке, но этот источник не добавит его в caption, '
            'если полный кадр не принял именно 1girl. Тег 3girls его не подтверждает. '
            'Другой источник без ограничения всё ещё может добавить 1girl.'),
        'only_from_source': (
            'Поручить семейство тегов специализированному источнику. Например, .*_eyes у детектора '
            'лица разрешит добавлять blue_eyes в caption только источникам, которые объявили этот тег '
            'своим. Если ни один из них не принял тег, подмены с полного кадра не будет. '
            'Локальные теги кадра и регионов не меняются.'),
        'allowed_tags': (
            'Оставить в вырезках только теги, ради которых запускался детектор. Например, .*_eyes '
            'оставит blue_eyes, но исключит smile из его регионов, если smile не разрешён в allowed_tags. '
            'Новые теги не добавляются; отклонённые теги могут попасть в caption от других источников.'),
        'full_image_only_tags': (
            'Закрепить за полным кадром теги, которым нужен контекст всей сцены. '
            r'Например, [0-9]+\+?(girls?|boys?) уберёт 1girl и 6+girls из всех регионов '
            'и агрегатов, даже если задан у одного источника. В caption такой тег может попасть '
            'только с полного кадра, если прошёл его порог.'),
    }
    return [string_input(field + '_regex', default='', multiline=True,
                            display_name=labels.get(field, field + '_regex'),
                            tooltip=descriptions[field] + ' ' + REGEX_HELP) for field in fields]


def progress(done, total):
    import comfy.model_management as management
    management.throw_exception_if_processing_interrupted()
    ProgressBar(total).update_absolute(done, total)


class WDTaggingOptions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3Options", display_name="WDV3 Tagging Settings", category="WDV3/Settings",
            description="Задаёт общие параметры тегирования: пороги WD, удаляемые теги, prefix/suffix, формат текста и размеры батчей. Подключите options к нодам обработки и фильтрации. Настройки можно сохранить через Save Pipeline Config.",
            inputs=[io.Float.Input("general_threshold", default=.35, min=0, max=1, step=.01,
                        tooltip='Порог уверенности WD для обычных тегов: проходят оценки строго выше этого значения. Ниже — больше тегов и ошибок; выше — меньше, но увереннее. Для регионов можно задать отдельный порог в Region Tag Rules.'),
                    io.Float.Input("character_threshold", default=.75, min=0, max=1, step=.01,
                        tooltip='Порог WD для имён персонажей, а не для обнаружения людей. Ниже — больше предполагаемых персонажей; выше — меньше ложных имён. Для регионов используйте Region Tag Rules.'),
                    io.Int.Input("image_batch_size", default=2, min=1, max=64,
                        tooltip='Сколько полных изображений WD обрабатывает одновременно. Больше — обычно быстрее, но требует больше памяти; при нехватке памяти уменьшите до 1. Размеры батчей SAM и регионов задаются отдельно.'),
                    io.Int.Input("region_batch_size", default=8, min=1, max=128,
                        tooltip='Сколько вырезанных областей YOLO/SAM WD тегирует одновременно. При нехватке памяти уменьшите. Не ограничивает число найденных объектов и не задаёт размер батча SAM.'),
                    io.Boolean.Input("replace_underscores", default=True,
                        tooltip='Заменять подчёркивания пробелами в итоговом тексте: blue_eyes → blue eyes. Имена тегов в подробных данных остаются каноническими.'),
                    io.Boolean.Input("escape_parentheses", default=True,
                        tooltip='Экранировать скобки в итоговом тексте для использования в промпте: hero_(series) → hero_\\(series\\). Отключите, если текст нужен без экранирования.'),
                    literal_input("remove_tags", default="", multiline=True,
                        tooltip='Теги, которые нужно удалить из итогового результата независимо от источника. Разделяйте запятыми или переносами строк, например blurry, watermark. Удаление имеет приоритет над ручным добавлением.'),
                    literal_input("prefix_tags", default="",
                        tooltip='Вручную добавить теги в начало итогового текста, через запятую. Они не требуют распознавания моделью; глобальное удаление и ограничения источников продолжают действовать.'), literal_input("suffix_tags", default="",
                        tooltip='Вручную добавить теги в конец итогового текста, через запятую. Они не требуют распознавания моделью; глобальное удаление и ограничения источников продолжают действовать.'),
                    *regex_inputs(['remove_tags']),
                    string_input('tag_separator', default=', ',
                        tooltip='Точная строка между тегами: , или пробел или |. Пробелы сохраняются. Пусто — без разделителя. На ввод правил не влияет.'),
                    io.Int.Input('sam_batch_size', default=1, min=1, max=16,
                        tooltip='Сколько исходных изображений SAM сегментирует одновременно. Это не число областей или источников. Сохраняется в options pipeline-конфига.'),
                    io.Combo.Input('cache_mode',options=['reuse','reuse_only','refresh','off'],default='reuse',optional=True,display_name='calculation_mode',
                        tooltip='reuse — использовать кэш и досчитать недостающее; reuse_only — только готовые расчёты; refresh — пересчитать; off — не использовать постоянный кэш. Вложенный каскад использует кэш текущего процесса вместо .wdv3. После перезапуска ComfyUI этот кэш пуст. Если расчётов не хватает, в режиме reuse_only каскад выдаёт ошибку без запуска моделей для пересчёта. Сохранение TXT/JSON настраивается отдельно в Tag Folder.'),
                    string_input('cache_dataset_root',default='',optional=True,display_name='dataset_folder_override',
                        tooltip='В Tag Folder оставь поле пустым, чтобы хранить расчёты в .wdv3 внутри папки из Image Folder. Укажи путь, если нужен другой кэш. Для входа IMAGE при включённом постоянном кэше путь обязателен. Можно указать папку датасета (C:/dataset) или её .wdv3 (C:/dataset/.wdv3). Это не папка вывода TXT/JSON.'),
                    string_input('cache_refresh',default='',optional=True,display_name='refresh_selection',
                        tooltip='Только для refresh: имена детекторов или стадии через запятую. Пусто — всё. Для изменения фильтров используйте reuse.'),
                    io.Boolean.Input('low_memory_mode',default=True,optional=True,
                        tooltip='Включено: освобождает веса WD из RAM перед запуском SAM и загружает их снова только при необходимости. Уменьшает пиковый расход памяти, но может замедлить обработку. Выключено: оставляет веса WD в RAM, чтобы не загружать их повторно; памяти должно хватать на WD и SAM одновременно. SAM в обоих режимах работает в отдельном процессе. Результаты в кэше не меняются.'),
                    io.Combo.Input('schedule', options=['frame','staged_cpu'], default='frame', optional=True,
                        tooltip='frame — прежний покадровый путь. staged_cpu — Low RAM по моделям для Tag Folder с постоянным хранилищем (.wdv3): одна тяжёлая модель за раз в отдельном процессе, лимиты системной RAM и отчёт по стадиям. Требует low_memory_mode=true и cache_mode reuse/reuse_only/refresh (не off); cache_dataset_root для Tag Folder можно оставить пустым. Это управление системной RAM, а не VRAM; --lowvram не контролирует CPU-путь.'),
                    io.Int.Input('reserve_mib', default=768, min=0, max=65536, optional=True,
                        tooltip='staged_cpu: минимальный резерв доступной физической системной RAM в МиБ (1 МиБ = 1048576 байт). Проверяется до старта и во время работы; при нехватке стадия останавливается. Не VRAM и не настройка low_memory_mode.'),
                    io.Int.Input('tree_limit_mib', default=4608, min=1, max=131072, optional=True,
                        tooltip='staged_cpu: максимум памяти дерева процессов одной тяжёлой стадии в МиБ (1 МиБ = 1048576 байт). На Windows лимит по private, на Linux по RSS; пики и методика видны в отчёте. Не VRAM.'),
                    io.Float.Input('poll_seconds', default=0.25, min=0.01, max=60.0, step=0.01, optional=True,
                        tooltip='staged_cpu: интервал опроса монитора памяти в секундах. Меньше — чаще проверка; выборочный мониторинг не гарантирует жёсткий потолок при мгновенном пике между сэмплами. Не VRAM.')],
            outputs=[OPTIONS.Output("options",
                        tooltip='Глобальные настройки тегирования. Подключите к options у Tag Image / Regions, Tag Folder, Collect Evidence или Apply Filters; также можно сохранить через Save Pipeline Config.')])

    @classmethod
    def execute(cls, **kwargs):
        from .comfy_config import validate_config
        if 'remove_tags_regex' in kwargs:
            kwargs['remove_tags_regex'] = parse_regex(kwargs['remove_tags_regex'])
        validate_config({'schema_version':1,'options':kwargs})
        return io.NodeOutput(Bundle.pack('rules',kwargs))


class WDRegionRules(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .Scripts.cascade import TAG_ROUTES
        color_input = io.Color.Input if hasattr(io, 'Color') else string_input
        return io.Schema(node_id="WDV3RegionRules", display_name="WDV3 Region Tag Rules", category="WDV3/Settings",
            description="Задаёт правила тегов YOLO/SAM-источника и необязательный дочерний стек детекторов. Подключите детей к child_detectors либо child_sam_model + child_sources, затем rules — к родительскому YOLO Detector или SAM Text / Region Settings. Дети ищут внутри исходного bbox родителя. Буквальные теги и regex задаются раздельно.",
            inputs=[io.Float.Input("general_threshold", default=.35, min=0, max=1, step=.01,
                        tooltip='Порог WD для обычных тегов только в регионах этого источника. Проходят оценки строго выше порога; меньшее значение добавляет больше тегов и ошибок. Порог полного изображения задаётся в Tagging Settings.'),
                    io.Float.Input("character_threshold", default=.75, min=0, max=1, step=.01,
                        tooltip='Порог WD для имён персонажей только в регионах этого источника. Это не уверенность детектора и не класс person. Выше — меньше ложных имён.'),
                    literal_input("remove_from_full", default="", multiline=True,
                         tooltip='Доверить мелкие детали вырезкам, если этот источник нашёл хотя бы один регион. Например, hair_flower останется в тегах полного кадра, но не попадёт в caption с кадра. Регион может добавить тот же тег или предложить более точный.'),
                    literal_input("remove_from_regions", default="", multiline=True,
                         tooltip='Убрать теги, которым не стоит доверять от этого детектора. Например, portrait удалится из вырезок лица и не попадёт в caption от них. Полный кадр и другие источники всё ещё могут добавить его. Удаление имеет приоритет над add_to_regions.'),
                    literal_input("add_to_regions", default="", multiline=True, tooltip='Превратить факт обнаружения в тег: например, car добавится в каждую вырезку детектора машин, даже если WD его не предсказал. Формат: car или car:0.9; без оценки назначается ручная оценка 1.0. Тег может попасть в caption, если другие правила его не заблокируют.'),
                    literal_input("require_full_confirmation", default="", multiline=True,
                         tooltip='Сохранить правильный тег вырезки, не описывая им автоматически весь кадр. Например, 1girl останется у вырезки с одной девушкой, но этот источник не добавит его в общий caption, если полный кадр не принял именно 1girl. Тег 3girls его не подтверждает. Другие источники без ограничения всё ещё могут добавить 1girl.'),
                    literal_input("only_from_source", default="", multiline=True,
                         tooltip='Доверить отдельные теги специализированному источнику. Например, blue_eyes у детектора лица попадёт в caption только от источника, который объявил этот тег своим и принял его. Если ни один не принял, подмены с полного кадра не будет. Локальные теги не меняются.'),
                    literal_input("allowed_tags", default="", multiline=True,
                         tooltip='Белый список для самих вырезок: например, blue_eyes, smile оставит в регионах лица только эти теги, если они уже приняты. Остальные не попадут в caption от этого источника. Учитывается также allowed_tags_regex; если оба поля пусты, белый список не применяется.'),
                    literal_input('full_image_only_tags', default=', '.join(sorted(GLOBAL_EXCLUDED_REGION_TAGS)),multiline=True,
                         tooltip='Закрепить за полным кадром теги, которым нужен контекст сцены. Например, 1girl исчезнет из всех регионов и их агрегатов, даже если правило задано у одного источника. В caption 1girl может попасть только с полного кадра, если там прошёл порог.'),
                    *regex_inputs(REGEX_RULE_FIELDS),
                    DETECTORS.Input('child_detectors', optional=True, tooltip='Дочерний стек обычных YOLO Detector / Combine YOLO Detectors. Ищет внутри каждого исходного bbox этого источника, без маски или заливки родителя.'),
                    SAM_MODEL.Input('child_sam_model', optional=True, tooltip='Модель дочернего SAM из Load SAM 3.1; подключите вместе с child_sources.'),
                    SAM_SOURCES.Input('child_sources', optional=True, display_name='child_sam_queries', tooltip='Дочерние запросы SAM с собственными обычными настройками и rules. Для следующих уровней подключите детей в их Region Tag Rules.'),
                    io.Combo.Input('child_tag_route', options=list(TAG_ROUTES), default='separate', optional=True, tooltip='separate — оставить регионы отдельно. merge_to_parent на родителе добавляет ему теги подключённых детей. subtract_from_parent на ребёнке (например, лице) убирает его принятые теги из итогового набора своего родителя (человека). У ребёнка теги остаются и могут попасть в общий caption.'),
                    io.Boolean.Input('tag_enabled', default=True, optional=True, tooltip='Тегировать этот источник через WD. Выключите для промежуточного детектора, который только находит области для детей.'),
                    io.Boolean.Input('wd_view_enabled', default=False, optional=True,
                        tooltip='Включить отступы для входа WD этого источника вместо padding_px SAM. У края окно сдвигается внутрь кадра. Область поиска дочерних детекторов не меняется.'),
                    io.Combo.Input('padding_unit', options=['px', 'percent'], default='px', optional=True,
                        tooltip='px — пиксели. percent — процент ширины слева и справа, высоты сверху и снизу. Например, 200×100 при 10% даёт 240×120.'),
                    io.Float.Input('padding_value', default=0., min=0., max=16384., step=.1, optional=True,
                        tooltip='Отступ с каждой стороны с округлением вверх. В режиме SAM mask также открывает контекст вокруг маски.'),
                    color_input('background_color', default='#FFFFFF', optional=True,
                        tooltip='Нажмите на цвет для выбора фона. При wd_view_enabled WD видит его вне видимой маски SAM и на искусственных полях. Прозрачность игнорируется. Лишние теги исключайте в remove_from_regions.'),
                    io.Custom('WDV3_POSTPROCESSING').Input('local_operations', optional=True),
                    io.Custom('WDV3_POSTPROCESSING').Input('aggregate_operations', optional=True),
                    io.Custom('WDV3_TAG_RULES').Input('custom_rules',optional=True,
                        tooltip='Цепочка Custom Tag Rule. Точкой отсчёта станет каждый регион этого источника.')],
            outputs=[RULES.Output("rules",
                        tooltip='Правила и необязательный дочерний стек одного источника. Подключите к rules родительского YOLO Detector или SAM Text / Region Settings.')])

    @classmethod
    def execute(cls, general_threshold, character_threshold, remove_from_full,
                remove_from_regions, add_to_regions, require_full_confirmation,
                only_from_source="", allowed_tags="", full_image_only_tags=None,
                child_detectors=None, child_sam_model=None, child_sources=None,
                child_tag_route='separate', tag_enabled=True,
                local_operations=None, aggregate_operations=None, wd_view_enabled=False,
                padding_unit='px', padding_value=0., background_color='#FFFFFF', custom_rules=None, **regex_rules):
        rules={"region_gen_threshold": general_threshold, "region_char_threshold": character_threshold,
            "remove_tags_from_full": parse_tags(remove_from_full),
            "remove_tags_from_region": parse_tags(remove_from_regions),
            "add_tags_to_region": parse_additions(add_to_regions),
            "exclude_from_region": parse_tags(require_full_confirmation),
            "only_from_source": parse_tags(only_from_source), "allowed_tags": parse_tags(allowed_tags),
            "full_image_only_tags": None if full_image_only_tags is None else parse_tags(full_image_only_tags)}
        from .comfy_config import validate_rules
        from .Scripts.sam_config import wd_settings
        if type(wd_view_enabled) is not bool:
            raise ValueError('wd_view_enabled must be boolean')
        view = wd_settings(padding_unit, padding_value, background_color)
        if wd_view_enabled:
            rules['wd_view'] = view
        if custom_rules is not None:
            rules['custom_rules'] = custom_rules
        unknown = set(regex_rules) - {field + '_regex' for field in REGEX_RULE_FIELDS}
        if unknown:
            raise ValueError('Unknown regex rules: ' + ', '.join(sorted(unknown)))
        rules.update({field + '_regex': parse_regex(regex_rules.get(field + '_regex', []))
                      for field in REGEX_RULE_FIELDS})
        from .comfy_nested import child_settings
        from .Scripts.region_rule_defaults import child_route_default, tag_enabled_default
        child_tag_route = child_route_default(child_tag_route)
        tag_enabled = tag_enabled_default(tag_enabled)
        children = child_settings(child_detectors, child_sam_model, child_sources,
            tag_route=child_tag_route, tag_enabled=tag_enabled,
            local_operations=local_operations, aggregate_operations=aggregate_operations)
        if children is not None:
            rules['children'] = children
        validate_rules(rules)
        return io.NodeOutput(Bundle.pack('rules',rules))


class WDYOLODetector(io.ComfyNode):
    @classmethod
    def fingerprint_inputs(cls, model, custom_model_path='', **kwargs):
        from .comfy_evidence import digest, file_stamp
        candidates = [Path(custom_model_path)] if custom_model_path.strip() else [
            directory / model for directory in (model_directory('yolo'), ROOT/'models'/'yolo',
                Path(folder_paths.models_dir)/'ultralytics'/'bbox',Path(folder_paths.models_dir)/'ultralytics'/'segm')]
        return digest([file_stamp(path) for path in candidates])

    @classmethod
    def define_schema(cls):
        known = ["person_yolov8m-seg.pt", "face_yolov9c.pt", "hand_yolov9c.pt", "yolov8n.pt"]
        for directory in (model_directory("yolo"), ROOT / "models" / "yolo",
                          Path(folder_paths.models_dir) / "ultralytics" / "bbox",
                          Path(folder_paths.models_dir) / "ultralytics" / "segm"):
            if directory.is_dir():
                known.extend(p.name for p in directory.glob("*.pt"))
        return io.Schema(node_id="WDV3YOLODetector", display_name="WDV3 YOLO Detector", category="WDV3/Regions",
            description="Настраивает один именованный YOLO-источник: модель, классы, confidence и правила тегов регионов. Поиск областей выполняется при тегировании или Collect Evidence; сами теги распознаёт WD. Несколько источников можно связать через previous_detectors или Combine YOLO Detectors.",
            inputs=[io.Combo.Input("model", options=list(dict.fromkeys(known)),
                        tooltip='Веса YOLO для поиска объектов. person/face/hand — специализированные модели; yolov8n — общие классы COCO. Используются прямоугольные вырезки bbox, даже для весов с суффиксом -seg. custom_model_path заменяет выбор.'),
                    string_input("source_name", default="person", display_name="detector_name",
                        tooltip='Уникальное имя источника регионов в общей схеме, например person_detail или face. По нему показываются регионы и происхождение тегов в отчётах. Имена YOLO и SAM не должны совпадать.'),
                    io.Float.Input("confidence", default=.35, min=0, max=1, step=.01,
                        tooltip='Порог уверенности обнаружения объекта (0–1). Выше — меньше сомнительных объектов, ниже — больше находок и ложных срабатываний. Это не порог уверенности тегов WD.'),
                    string_input("classes", default="0", tooltip='Числовые ID классов YOLO через запятую; пусто — все классы. Для COCO-модели 0 = person; у специализированных моделей значения могут отличаться. Это не текстовый запрос SAM.'),
                    string_input("custom_model_path", default="", tooltip='Полный путь к весам YOLO (.pt). Если заполнен, используется вместо model. Оставьте пустым для выбора из списка.'),
                    RULES.Input("rules", optional=True,
                        tooltip='Подключите rules из Region Tag Rules: пороги WD, удаление и добавление тегов применятся к регионам этого источника. Без подключения используются стандартные правила.'), DETECTORS.Input("previous_detectors", optional=True,
                        tooltip='Необязательно: detectors от другой ноды YOLO. Текущий источник будет добавлен к списку. Для отдельных веток используйте Combine YOLO Detectors; имена источников должны быть уникальны.'),
                    io.Combo.Input('device', options=['auto','cpu','cuda'], default='auto', optional=True,
                        tooltip='Где выполнять вычисления: auto — устройство, выбранное окружением; cpu — процессор; cuda — видеокарта NVIDIA с доступной CUDA. При нехватке видеопамяти выберите cpu или уменьшите батч.'),
                    io.Boolean.Input('download_missing', default=True, optional=True,
                        tooltip='Разрешить скачивание недостающих файлов модели. Выключите для работы только с локальными файлами: если их нет или комплект неполон, выполнение завершится ошибкой.')],
            outputs=[DETECTORS.Output("detectors",
                        tooltip='Список источников YOLO с индивидуальными настройками. Подключите к detectors у ноды тегирования или Collect Evidence; объединить ветки можно через Combine YOLO Detectors.')])

    @classmethod
    def execute(cls, model, source_name, confidence, classes, custom_model_path, rules=None, previous_detectors=None,
                device='auto', download_missing=True):
        from .Scripts.configs import DetectorConfig
        choices = cls.define_schema().inputs[0].options
        if model not in choices:
            raise ValueError("Unknown YOLO selection")
        name = source_name.strip()
        if not name:
            raise ValueError("source_name cannot be empty")
        ids = [int(text.strip()) for text in classes.split(",") if text.strip()]
        if any(i < 0 for i in ids):
            raise ValueError("Class IDs must be nonnegative")
        path = custom_model_path.strip() or model
        if not custom_model_path.strip():
            for directory in (model_directory("yolo"), ROOT / "models" / "yolo",
                              Path(folder_paths.models_dir) / "ultralytics" / "bbox",
                              Path(folder_paths.models_dir) / "ultralytics" / "segm"):
                if (directory / model).is_file():
                    path = str(directory / model)
                    break
        if device == 'cuda' and not torch.cuda.is_available(): raise ValueError('CUDA is unavailable; select cpu or auto')
        configs, models = previous_detectors if previous_detectors is not None else ([], {})
        if name in {cfg.name for cfg in configs}:
            raise ValueError("Detector source names must be unique")
        config = DetectorConfig(name, path, confidence=confidence, classes=ids,
                                device=device, download_missing=download_missing, **(rules or {}))
        # The existing dataclass turns None into class 0; an empty selection explicitly means all.
        config.classes = ids or None
        models = dict(models)
        return io.NodeOutput(([*configs, config], models))


class WDSAMLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3SAMLoader", display_name="WDV3 Load SAM 3.1", category="WDV3/SAM",
            description="Задаёт модель SAM 3.1, устройство, локальный путь и разрешение скачивания. Подключите sam_model вместе с текстовыми запросы SAM к сегментации или тегированию. Веса загружаются при выполнении сегментации; эту конфигурацию можно сохранить в пресете.",
            inputs=[io.Combo.Input("model", options=["unsloth/sam3.1"],
                        tooltip='Модель сегментации SAM 3.1 (unsloth/sam3.1). Находит объекты по тексту из запросы SAM; теги распознаёт отдельная модель WD. Недостающие файлы загружаются при запуске сегментации, если это разрешено.'),
                    io.Combo.Input("device", options=["auto", "cpu", "cuda"],
                        tooltip='Где выполнять вычисления: auto — устройство, выбранное окружением; cpu — процессор; cuda — видеокарта NVIDIA с доступной CUDA. При нехватке видеопамяти выберите cpu или уменьшите батч.'),
                    io.Boolean.Input("download_missing", default=True,
                        tooltip='Разрешить скачивание недостающих файлов модели. Выключите для работы только с локальными файлами: если их нет или комплект неполон, выполнение завершится ошибкой.'),
                    string_input("local_model_path", default="", tooltip='Папка SAM 3.1 с весами и сопутствующими JSON/токенизатором либо путь к model.safetensors в ней. Пусто — стандартная папка models/sam3/unsloth-sam3.1 ComfyUI или локальный models/sam3 проекта, если там есть веса.')],
            outputs=[SAM_MODEL.Output("sam_model",
                        tooltip='Настройки модели SAM. Подключите к sam_model вместе с запросами SAM из SAM Text / Region Settings; отдельная модель WD нужна для распознавания тегов.')])

    @classmethod
    def execute(cls, model, device, download_missing, local_model_path):
        return io.NodeOutput(sam_model_settings(model, device, download_missing, local_model_path))


def sam_model_settings(model, device, download_missing, local_model_path):
    from .Scripts.sam_runtime import resolve_device
    if model != "unsloth/sam3.1":
        raise ValueError("Unsupported SAM model")
    selected = resolve_device(device, torch)
    default = Path(folder_paths.models_dir) / "sam3" / "unsloth-sam3.1"
    if not local_model_path.strip() and (ROOT / "models" / "sam3" / "model.safetensors").is_file():
        default = ROOT / "models" / "sam3"
    return Bundle.pack('model', {"checkpoint": local_model_path.strip() or str(default), "model_id": model,
            "backend": "transformers", "device": selected, "allow_download": download_missing,
            "loader_options": dict(model=model, device=device, download_missing=download_missing,
                                   local_model_path=local_model_path)})


class WDSAMSource(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3SAMSource", display_name="WDV3 SAM Text / Region Settings", category="WDV3/SAM",
            description="Описывает один именованный текстовый запрос SAM и настройки его регионов: отбор масок, вид вырезки, padding и правила тегов. Подключите запросы SAM вместе с sam_model. Текст prompt используется для поиска объектов; для распознавания тегов регионов служит WD.",
            inputs=[string_input("source_name", default="sam_person", display_name="sam_query_name",
                        tooltip='Уникальное имя источника регионов в общей схеме, например person_detail или face. По нему показываются регионы и происхождение тегов в отчётах. Имена YOLO и SAM не должны совпадать.'), string_input("prompt", default="person",
                        tooltip='Какой объект должен найти SAM: короткое описание, например person, face или cup. Лучше начать с английского названия. Для нескольких независимых запросов создайте отдельные SAM Sources и объедините их; это не список итоговых тегов.'),
                    io.Float.Input("confidence", default=.5, min=0, max=1, step=.01,
                        tooltip='Минимальная уверенность SAM, что найденная область соответствует текстовому prompt. Проходят оценки строго выше порога. Выше — меньше сомнительных объектов. Форму маски задаёт mask_threshold, а отбор тегов WD — Region Tag Rules.'),
                    io.Float.Input("mask_threshold", default=.5, min=0, max=1, step=.01,
                        tooltip='Порог включения пикселя в маску SAM: остаются вероятности строго выше значения. Выше — маска обычно меньше и строже, ниже — захватывает больше краёв и фона. Меняет форму маски и её bbox, а не уверенность тегов WD.'),
                    io.Int.Input("min_mask_area_px", default=32, min=1, max=100000000,
                        tooltip='Минимальная площадь маски в пикселях исходного изображения. Более мелкие маски отбрасываются. Уменьшите для небольших лиц/предметов; увеличьте для удаления мелкого шума. Это площадь маски, а не прямоугольника bbox.'),
                    io.Int.Input("max_regions", default=32, min=1, max=256,
                        tooltip='Максимум регионов этого SAM-источника на одно изображение. После фильтрации и удаления одинаковых масок остаются самые уверенные. Это не размер батча.'),
                    io.Combo.Input("view_mode", options=["bbox", "mask"],
                        tooltip='Какой фрагмент получит WD для тегирования региона. mask — вырезка объекта по маске SAM: внутри минимального прямоугольника вокруг маски пиксели вне объекта заливаются белым, поэтому исходный фон меньше влияет на теги. bbox — минимальный прямоугольник вокруг той же маски целиком: исходный фон и соседние объекты внутри сохраняются и могут влиять на теги. padding_px добавляет контекст; в mask он также расширяет видимую область вокруг маски. Сама найденная SAM-маска от выбора режима не меняется.'),
                    io.Int.Input("padding_px", default=0, min=0, max=4096,
                        tooltip='Отступ в пикселях исходного изображения вокруг bbox маски, с обрезкой по краям картинки. 0 — плотная вырезка. В bbox добавляет исходный фон; в mask также расширяет видимую маску на этот отступ, сохраняя немного окружения объекта. Остальное в mask заливается белым. При wd_view_enabled в Region Tag Rules вместо padding_px используются отступ и цвет из правил.'),
                    RULES.Input("rules", optional=True,
                        tooltip='Подключите rules из Region Tag Rules: пороги WD, удаление и добавление тегов применятся к регионам этого источника. Без подключения используются стандартные правила.'), SAM_SOURCES.Input("previous_sources", display_name="previous_sam_queries", optional=True,
                        tooltip='Необязательно: запросы SAM от другой SAM Text / Region Settings. Текущий запрос добавится к списку. Для отдельных веток используйте Combine SAM Queries; имена источников должны быть уникальны.')],
            outputs=[SAM_SOURCES.Output("sources",
                        tooltip='Список запросов SAM с настройками масок, вырезок и правилами тегов. Подключите к входу «sam_queries» вместе с sam_model. Несколько веток объединяются через Combine SAM Queries.')])

    @classmethod
    def execute(cls, source_name, prompt, confidence, mask_threshold, min_mask_area_px,
                max_regions, view_mode, padding_px, rules=None, previous_sources=None):
        sources = list(previous_sources or [])
        name = source_name.strip()
        if not name or not prompt.strip():
            raise ValueError("Source name and SAM prompt must be nonempty")
        if name in {s["name"] for s in sources}:
            raise ValueError("SAM source names must be unique")
        sources.append(dict(name=name, prompt=prompt.strip(), confidence=confidence, mask_threshold=mask_threshold,
            min_mask_area_px=min_mask_area_px, max_regions=max_regions, view_mode=view_mode,
            padding_px=padding_px, rules=dict(rules or {})))
        from .comfy_config import validate_config
        sources=validate_config({'schema_version':1,'sam_sources':sources})['sam_sources']
        return io.NodeOutput(sources)


class WDSAMSegment(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3SAMSegment", display_name="WDV3 SAM Segment Images", category="WDV3/SAM",
            description="Находит области SAM на входных изображениях по заданным текстовым источникам. Выдаёт sam_regions с отдельными объектами и combined_mask для каждого изображения. Готовые области можно передать в Tag Image / Regions вместе с теми же исходными изображениями.",
            inputs=[io.Image.Input("images",
                        tooltip='Исходное изображение или батч IMAGE, например из Load Image. Для SAM Segment и тегирования подключайте одни и те же изображения в одинаковом порядке, чтобы маски соответствовали картинкам.'), SAM_MODEL.Input("sam_model",
                        tooltip='Настройки SAM из Load SAM 3.1 или Load Pipeline Config. Подключайте вместе с запросами SAM. SAM ищет объекты по тексту; для получения тегов также нужна модель WD.'), SAM_SOURCES.Input("sources", display_name='sam_queries',
                        tooltip='Текстовые запросы SAM и настройки регионов из SAM Text / Region Settings, Combine SAM Queries или Load Pipeline Config. Подключайте вместе с sam_model. Каждый источник сохраняет собственные пороги, режим вырезки и правила.'),
                    io.Int.Input("sam_batch_size", default=1, min=1, max=16,
                        tooltip='Сколько исходных изображений SAM сегментирует одновременно. Начните с 1; увеличение требует больше памяти. Это не число объектов на изображении и не батч WD.')],
            outputs=[SAM_REGIONS.Output("sam_regions",
                        tooltip='Маски SAM и данные регионов для каждого исходного изображения, со всеми источниками. Подключите к sam_regions у Tag Image / Regions или Results Viewer; передавайте те же изображения в том же порядке. Это не обычный выход MASK.'), io.Mask.Output("combined_mask",
                        tooltip='Одна объединённая маска на изображение исходного размера: 1 (белое) — попало хотя бы в один принятый регион любого источника, 0 (чёрное) — фон. Подключите к нодам с входом MASK. Отдельные объекты и источники доступны в sam_regions.')])

    @classmethod
    def execute(cls, images, sam_model, sources, sam_batch_size):
        if sam_model is None or not sources:
            raise ValueError("The selected config needs a SAM model and at least one SAM source")
        with ExitStack() as stack:
            frames = [stack.enter_context(tensor_frame(t)) for t in images]
            records = segment_frames(frames, sam_model, sources, sam_batch_size, progress)
        masks = []
        for record in records:
            mask = np.zeros((record["size"][1], record["size"][0]), dtype=np.float32)
            for rows in record["regions"].values():
                for row in rows:
                    mask[row["mask"]] = 1
            masks.append(torch.from_numpy(mask))
        return io.NodeOutput(records, torch.stack(masks))


class WDLoadFolder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3LoadFolder", display_name="WDV3 Image Folder", category="WDV3/Batch",
            description="Собирает пути изображений выбранной папки с учётом вложенных каталогов, начального индекса и лимита. Выдаёт files и число изображений. Подключите files к Tag Folder для пакетного тегирования.",
            inputs=[string_input("directory", default=folder_paths.get_input_directory(),
                        tooltip='Папка с исходными изображениями на машине, где работает ComfyUI. Нода собирает пути; для обработки подключите files к Tag Folder. Оригиналы не изменяются.'),
                    io.Boolean.Input("recursive", default=False,
                        tooltip='Искать изображения также во всех подпапках. Если выключено, берутся только файлы непосредственно в directory.'),
                    io.Int.Input("start_index", default=0, min=0, max=10000000,
                        tooltip='С какого изображения в отсортированном списке начинать: 0 — первое. Удобно для обработки папки по частям; применяется до limit.'),
                    io.Int.Input("limit", default=0, min=0, max=10000000, tooltip='Сколько изображений взять после start_index. 0 — все оставшиеся подходящие изображения.')],
            outputs=[FILES.Output("files",
                        tooltip='Пути к выбранным изображениям, без загрузки всей папки в память. Подключите к files у Tag Folder.'), io.Int.Output("image_count",
                        tooltip='Количество изображений после применения recursive, start_index и limit. Позволяет проверить размер выбранной части папки до тегирования.')], not_idempotent=True)

    @classmethod
    def execute(cls, directory, recursive, start_index, limit):
        files = scan_folder(directory, recursive, start_index, limit)
        return io.NodeOutput(files, len(files["paths"]))


class WDResultSaveSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .Scripts.result_files import MODES, TXT_MODES
        return io.Schema(node_id="WDV3ResultSaveSettings", display_name="WDV3 Result Save Settings",
            category="WDV3/Output", description="Настройки файлов для Tag Folder и Save Result. При подключении оставьте overwrite выключенным.",
            inputs=[
                io.Combo.Input("txt_mode", options=list(TXT_MODES), default="error",
                               tooltip="error — остановиться, skip — оставить файл, append — дополнить без повторов, overwrite — заменить."),
                io.Combo.Input("json_mode", options=list(MODES), default="error",
                               tooltip="Действие для существующего JSON. Геометрия разных запусков не объединяется."),
                io.Boolean.Input("save_package", default=False, tooltip="Записать папку .package с изображением, масками и manifest.json. В Save Result подключите result_package."),
                io.Combo.Input("package_mode", options=list(MODES), default="error", tooltip="Действие при наличии manifest.json."),
                io.Boolean.Input("include_crops", default=False, tooltip="Добавить PNG-вырезки по рамкам регионов."),
                io.Boolean.Input("include_preview", default=False, tooltip="Добавить обзор с номерами регионов из manifest.json."),
                string_input("directory_override", default="", tooltip="Пусто — использовать output_directory ноды сохранения."),
                string_input("tag_separator", default=", ", tooltip="Для append укажите разделитель как в Tagging Settings. Пробел без запятой неоднозначен."),
                PROFILES.Input('coordinate_profiles', optional=True, tooltip='Форматы координат для manifest.json при save_package. Сохраняются в пресете настроек.')],
            outputs=[SAVE_SETTINGS.Output("save_settings", tooltip="Подключите к Tag Folder, Save Result или Save Pipeline Config.")])

    @classmethod
    def execute(cls, **values):
        from .Scripts.result_files import save_settings
        return io.NodeOutput(save_settings(values))


class WDTagFolder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3TagFolder", display_name="WDV3 Tag Folder", category="WDV3/Batch",
            description="Тегирует изображения из files полным WD и подключёнными YOLO/SAM-источниками. Для каждого изображения формирует общий caption и подробный JSON; при включении сохранения записывает TXT/JSON в выбранную папку. Общие параметры берутся из options.",
            is_output_node=True,
            inputs=[io.Custom("WDV3_POSTPROCESSING").Input("postprocessing", optional=True, tooltip="Упорядоченная цепочка из Postprocessing Config / Load Pipeline Config. После фильтров, до merge и сохранения TXT/JSON."), FILES.Input("files",
                        tooltip='Список файлов из Image Folder. Изображения читаются группами, поэтому папка может содержать картинки разных размеров.'), MODEL.Input("wd_model",
                        tooltip='Модель WD из Load Tagger Model. Она распознаёт теги на полном изображении и вырезанных регионах; YOLO/SAM только находят эти регионы.'), OPTIONS.Input("options",
                        tooltip='Настройки из Tagging Settings или Load Pipeline Config. Задают глобальные пороги WD, формат текста и батчи. В Tag Image / Regions эти настройки задаются только через options; без подключения используются стандартные значения.'),
                    io.Boolean.Input("save_txt", default=True,
                        tooltip='Сохранить итоговые теги в текстовый файл TXT. Для Export Report нужен отчёт по results из Apply Filters или Merge Results; сырые evidence и геометрия regions не содержат итоговых тегов.'), io.Boolean.Input("save_json", default=True,
                        tooltip='Сохранить подробные данные в JSON: оценки, регионы и сведения о результате. Формат результата и формат отчёта Inspect различаются.'),
                    string_input("output_directory", default=str(Path(folder_paths.get_output_directory()) / "wdv3"),
                        tooltip='Папка сохранения на машине, где работает ComfyUI; при необходимости создаётся автоматически. Это папка, а не имя файла.'),
                    io.Boolean.Input("overwrite", default=False,
                        tooltip='Разрешить заменять существующие файлы с теми же именами. Если выключено, при совпадении имён будет ошибка: выберите другое имя или папку.'),
                    io.Int.Input("sam_batch_size", default=1, min=1, max=16,
                        tooltip='Сколько исходных изображений SAM сегментирует одновременно. Начните с 1; увеличение требует больше памяти. Это не число объектов на изображении и не батч WD.'),
                    DETECTORS.Input("detectors", optional=True,
                        tooltip='Источники YOLO из YOLO Detector / Combine YOLO Detectors / Load Pipeline Config. Их прямоугольные вырезки тегируются WD вместе с полным изображением; фон внутри вырезок сохраняется.'), SAM_MODEL.Input("sam_model", optional=True,
                        tooltip='Настройки SAM из Load SAM 3.1 или Load Pipeline Config. Подключайте вместе с запросами SAM. SAM ищет объекты по тексту; для получения тегов также нужна модель WD.'),
                    SAM_SOURCES.Input("sources", display_name='sam_queries', optional=True,
                        tooltip='Текстовые запросы SAM и настройки регионов из SAM Text / Region Settings, Combine SAM Queries или Load Pipeline Config. Подключайте вместе с sam_model. Каждый источник сохраняет собственные пороги, режим вырезки и правила.'),
                    SAVE_SETTINGS.Input("save_settings", optional=True, tooltip="Режимы файлов и пакет с масками из Result Save Settings."),
                    io.Boolean.Input("save_workflow", default=False, optional=True,
                        tooltip='При записи TXT/JSON сохранить один workflow.json рядом с результатами; для API без графа — pipeline-config.json. Граф может содержать локальные пути и приватные значения виджетов.')],
            outputs=[io.String.Output("tags", is_output_list=True,
                        tooltip='Готовый текст тегов: отдельная строка на каждое изображение, с выбранным форматированием. Можно передать в текстовый промпт или tags у Save Result вместе с results_json из той же ветки.'), io.String.Output("results_json", is_output_list=True,
                        tooltip='Подробный JSON для каждого изображения: теги полного кадра и регионов, оценки и происхождение итоговых тегов. Подключите к Results Viewer или Save Result. Это содержимое JSON, а не путь к файлу.'),
                     RESULT_PACKAGE.Output("result_package", tooltip="Все кадры папки с тегами, изображениями и доступными масками для Save Result.")])

    @classmethod
    def fingerprint_inputs(cls, save_workflow=False, **kwargs):
        # The UI workflow is execution metadata, not part of ComfyUI's cache key.
        return False if save_workflow is False else float('nan')

    @classmethod
    def execute(cls, files, wd_model, options, save_txt, save_json, output_directory, overwrite,
                sam_batch_size, detectors=None, sam_model=None, sources=None, postprocessing=None,
                save_workflow=False, save_settings=None):
        if sources and sam_model is None:
            raise ValueError("SAM sources need sam_model")
        snapshot = None
        if save_workflow and (save_txt or save_json or (save_settings or {}).get("save_package")):
            from .comfy_workflow_snapshot import folder_snapshot
            snapshot = folder_snapshot(getattr(cls.hidden, 'extra_pnginfo', None), wd_model, options,
                detectors=detectors, sources=sources, sam_model=sam_model, postprocessing=postprocessing,
                sam_batch_size=sam_batch_size, save_txt=save_txt, save_json=save_json, save_settings=save_settings)
        from .Scripts.result_package import ResultPackage, SCHEMA_VERSION
        images, report = [], []

        def staged_status(event):
            try:
                from server import PromptServer
                server = getattr(PromptServer, 'instance', None)
                node_id = getattr(cls.hidden, 'unique_id', None)
                if server is not None and node_id is not None:
                    server.send_sync('wdv3_staged_status',
                                     {'node_id': str(node_id), 'event': event})
            except Exception:
                pass

        tags, details = tag_folder(files, wd_model, options, detectors=detectors, sam_settings=sam_model if sources else None,
            package_images=images, save_settings=save_settings, report=report,
            sources=sources, sam_batch_size=sam_batch_size, output_directory=output_directory, snapshot=snapshot,
            save_txt=save_txt, save_json=save_json, overwrite=overwrite, progress=progress, postprocessing=postprocessing,
            status_callback=staged_status)
        package = ResultPackage.from_json(json.dumps(dict(schema_version=SCHEMA_VERSION, images=images),
                                                     ensure_ascii=False, separators=(",", ":"), sort_keys=True))
        ui = {"text": [json.dumps(report, ensure_ascii=False)]}
        staged = next((row for row in report if isinstance(row, dict)
                       and row.get('kind') == 'staged_cpu'), None)
        if staged is not None:
            ui["wdv3_staged"] = [staged]
        return io.NodeOutput(tags, details, package, ui=ui)


class WDSaveResult(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3SaveResult", display_name="WDV3 Save Result", category="WDV3/Output",
            description="Сохраняет один выбранный результат в TXT и/или JSON. Для TXT достаточно tags при выключенном save_json. Для JSON или получения текста без tags подключите results_json. result_index выбирает результат в батче.",
            is_output_node=True, is_input_list=True, not_idempotent=True,
            inputs=[string_input("results_json", force_input=True, optional=True,
                        tooltip='Подробные результаты из выхода results_json ноды тегирования, Apply Filters или Merge Results: один JSON на изображение. Требуется для JSON или TXT без tags. Для TXT из tags можно не подключать.'),
                    string_input("output_directory", default=str(Path(folder_paths.get_output_directory()) / "wdv3"),
                        tooltip='Папка сохранения на машине, где работает ComfyUI; при необходимости создаётся автоматически. Это папка, а не имя файла.'),
                    string_input("filename", default="result",
                        tooltip='Имя сохраняемого результата без папки и расширения, например result_01. Допустимы буквы, цифры, пробелы, _ и -; первый символ — буква или цифра. Расширения .txt и .json добавляются автоматически.'),
                    io.Int.Input("result_index", default=0, min=0, max=10000000,
                        tooltip='Какое изображение из батча сохранить: 0 — первое, 1 — второе и т. д. За один запуск сохраняется один выбранный результат; для всей папки используйте Tag Folder.'),
                    io.Boolean.Input("save_txt", default=True,
                        tooltip='Сохранить итоговые теги в текстовый файл TXT. Для Export Report нужен отчёт по results из Apply Filters или Merge Results; сырые evidence и геометрия regions не содержат итоговых тегов.'), io.Boolean.Input("save_json", default=True,
                        tooltip='Сохранить подробные данные в JSON: оценки, регионы и сведения о результате. Формат результата и формат отчёта Inspect различаются.'),
                    io.Boolean.Input("overwrite", default=False,
                        tooltip='Разрешить заменять существующие файлы с теми же именами. Если выключено, при совпадении имён будет ошибка: выберите другое имя или папку.'),
                    string_input("tags", force_input=True, optional=True,
                        tooltip='Для сохранения только TXT достаточно этого входа; results_json не нужен. Если подключены оба, берите их из одной ветки. Сохраняет точное форматирование текста, включая пробелы и экранирование скобок. Без подключения текст берётся из JSON.'),
                    SAVE_SETTINGS.Input("save_settings", optional=True, tooltip="Настройки файлов из Result Save Settings."),
                    RESULT_PACKAGE.Input("result_package", optional=True, tooltip="Для save_package подключите пакет из той же ветки, что tags или results_json.")],
            outputs=[io.String.Output("txt_path",
                        tooltip='Полный путь к сохранённому TXT. Пустая строка, если сохранение TXT выключено.'), io.String.Output("json_path",
                        tooltip='Полный путь к сохранённому JSON. Пустая строка, если сохранение JSON выключено.')])

    @classmethod
    def execute(cls, results_json=None, output_directory=None, filename=None, result_index=None, save_txt=None, save_json=None, overwrite=None, tags=None, save_settings=None, result_package=None):
        from .comfy_export import save_result
        report = []
        if (save_settings and len(save_settings) != 1) or (result_package and len(result_package) != 1):
            raise ValueError("Connect one save_settings and one result_package per batch")
        txt_path, json_path = save_result(results_json, output_directory[0], filename[0],
            save_settings=save_settings[0] if save_settings else None, report=report,
            result_package=result_package[0] if result_package else None,
            result_index=result_index[0], tags=tags, save_txt=save_txt[0], save_json=save_json[0], overwrite=overwrite[0])
        return io.NodeOutput(txt_path, json_path, ui={"text": [f"{r['status']}: {r['path']}" for r in report]})


class WDSaveRegionResults(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3SaveRegionResults', display_name='WDV3 Save Compact JSON',
            category='WDV3/Output', is_output_node=True, is_input_list=True, not_idempotent=True,
            description='Сохраняет компактный JSON с тегами полного кадра, отдельных регионов или обоих. Общую строку тегов, оценки и историю можно добавить отдельно.',
            inputs=[string_input('results_json', force_input=True, optional=True, tooltip='Подключите results_json либо results. Строковый вход подходит для тегов, но не содержит пикселей масок.'),
                string_input('output_directory', default=str(Path(folder_paths.get_output_directory()) / 'wdv3'), tooltip='Папка, в которой появится файл .regions.json.'),
                string_input('filename', default='result', tooltip='Имя файла без пути и расширения. Например, person создаст person.regions.json.'),
                io.Int.Input('result_index', default=0, min=-1, max=10000000, tooltip='Выберите изображение по позиции во входном списке. 0 сохраняет первое, 1 — второе, -1 — все в одном файле.'),
                io.Combo.Input('write_mode', options=['error', 'skip', 'overwrite'], default='error', tooltip='Если файл уже есть, error выдаёт ошибку, skip оставляет файл на месте, overwrite заменяет его.'),
                io.Boolean.Input('include_full', default=True, tooltip='Добавить раздел full с тегами, принятыми на самом полном кадре.'),
                io.Boolean.Input('include_scores', default=False, tooltip='Записать оценку рядом с каждым принятым тегом. При выключенной опции сохраняется список имён тегов.'),
                io.Boolean.Input('include_ratings', default=False, tooltip='Записать оценки всех категорий рейтинга WD, например general: 0.94 и sensitive: 0.05.'),
                io.Boolean.Input('include_caption', default=False, tooltip='Добавить поле caption с одной итоговой строкой тегов на изображение. Строка уже включает вклад кадра и регионов по правилам объединения. include_full и include_regions управляют отдельными записями в JSON.'),
                io.Boolean.Input('include_aggregate', default=False, tooltip='Для каскада добавить внутри региона поле aggregate с его тегами после передачи от детей. Например, свои теги тела плюс теги лица, переданные телу. Требуется include_regions.'),
                io.Boolean.Input('include_history', default=False, tooltip='Добавить причины принятия и отклонения тегов и доступную историю операций. Эта опция может заметно увеличить файл.'),
                io.Boolean.Input('include_regions', default=True, optional=True, tooltip='Добавить список regions. У каждого региона отдельная запись с тегами, координатами рамки и именем источника.'),
                io.Boolean.Input('include_general', default=True, optional=True, tooltip='Сохранить принятые общие теги, например shirt и blue_eyes, у выбранных областей. Они также попадут в общий текст, если включён include_caption.'),
                io.Boolean.Input('include_character', default=True, optional=True, tooltip='Сохранить принятые имена персонажей у выбранных областей. Они также попадут в общий текст, если включён include_caption.'),
                io.Combo.Input('depth_mode', options=['all', 'exact', 'up_to'], default='all', optional=True,
                    tooltip='all — все уровни. exact — только depth_level. up_to — уровни от 0 до depth_level включительно. Применяется вместе с include_full и include_regions.'),
                io.Int.Input('depth_level', default=0, min=0, max=1000000, optional=True,
                     tooltip='0 — полный кадр, 1 — регионы детекторов на полном кадре, 2 — их дети и так далее. Используется в режимах exact и up_to.'),
                 RESULTS.Input('results', optional=True, tooltip='Подключите структурированный results вместо results_json. Этот вход необходим для PNG-масок.'),
                 io.Boolean.Input('include_masks', default=False, optional=True,
                     tooltip='Сохранить выбранные SAM-маски отдельными PNG исходного размера. Требуется вход results.'),
                 PROFILES.Input('coordinate_profiles', optional=True, tooltip='Добавить в .regions.json форматы из Coordinate Settings или Load Pipeline Config.')],
            outputs=[io.String.Output('json_path', tooltip='Путь к файлу компактного JSON.'),
                     io.String.Output('status', tooltip='Статус записи файла.')])

    @classmethod
    def execute(cls, results_json=None, *, output_directory, filename, result_index, write_mode,
                include_full, include_scores, include_ratings, include_caption, include_aggregate, include_history,
                include_regions=None, include_general=None, include_character=None, depth_mode=None, depth_level=None,
                results=None, include_masks=None, coordinate_profiles=None):
        from .comfy_export import save_region_results
        path, status = save_region_results(results_json, output_directory[0], filename[0],
            result_index=result_index[0], write_mode=write_mode[0], include_full=include_full[0],
            include_scores=include_scores[0], include_ratings=include_ratings[0], include_caption=include_caption[0],
            include_aggregate=include_aggregate[0], include_history=include_history[0],
            include_regions=True if include_regions is None else include_regions[0],
            include_general=True if include_general is None else include_general[0],
            include_character=True if include_character is None else include_character[0],
            depth_mode="all" if depth_mode is None else depth_mode[0],
            depth_level=0 if depth_level is None else depth_level[0],
            results=results, include_masks=False if include_masks is None else include_masks[0],
            coordinate_profiles=coordinate_profiles[0] if coordinate_profiles else None)
        return io.NodeOutput(path, status, ui={'text': [f'{status}: {path}']})


class WDSaveBatchResults(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3SaveBatchResults', display_name='WDV3 Save Batch Results',
            category='WDV3/Output', is_output_node=True, not_idempotent=True,
            description='Сохраняет готовые результаты всего батча без повторного тегирования: только caption, компактный или полный JSON.',
            inputs=[RESULTS.Input('results', tooltip='Готовый results из Apply Filters или Merge Tag Sets.'),
                    io.Combo.Input('content', options=['caption', 'compact_json', 'full_json'], default='caption'),
                    io.Combo.Input('layout', options=['per_image', 'batch'], default='per_image'),
                    io.Combo.Input('destination', options=['directory', 'alongside'], default='directory'),
                    string_input('output_directory', default=str(Path(folder_paths.get_output_directory())/'wdv3'),
                                 tooltip='Каталог для directory, например output/wdv3.'),
                    string_input('filename', default='', tooltip='Основа имени, например review. Пусто: имя исходника, image_0001 без пути или batch для одного файла. Заданная основа нумеруется, если файлов несколько.'),
                    string_input('prefix', default='', tooltip='Префикс без пути, например wd_.'),
                    string_input('suffix', default='', tooltip='Суффикс перед расширением, например _review.'),
                    string_input('extension', default='', tooltip='Например .caption; не меняет содержимое. Пусто: .txt, .regions.json или .json по профилю.'),
                    io.Combo.Input('write_mode', options=['error', 'skip', 'overwrite'], default='error'),
                    FILES.Input('files', optional=True, tooltip='Те же файлы из Image Folder в порядке results. Нужны для имён/подпапок, если results не содержит путей.'),
                    string_input('source_root', default='', optional=True,
                                 tooltip='Необязательный корень исходников, например C:/dataset. Для files автоматически берётся его корень.'),
                    string_input('compact_options', default='{}', multiline=True, optional=True,
                                 tooltip='Параметры compact_json, например {"include_scores": true, "depth_mode": "exact", "depth_level": 2}.'),
                    io.Boolean.Input('include_masks', default=False, optional=True,
                                     tooltip='Для JSON: отдельные полноразмерные SAM-маски PNG и относительные ссылки mask_asset.')],
            outputs=[io.String.Output('paths', is_output_list=True),
                     io.String.Output('statuses', is_output_list=True)])

    @classmethod
    def execute(cls, results, files=None, compact_options='{}', **settings):
        from .comfy_batch_export import save_batch_results
        outcomes = save_batch_results(results, files=files, compact_options=compact_options, **settings)
        paths, statuses = map(list, zip(*outcomes))
        return io.NodeOutput(paths, statuses, ui={'text': [f'{status}: {path}' for path, status in outcomes]})


class WDPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3Preview", display_name="WDV3 Results Viewer", category="WDV3",
            description="Displays results_json from Tag Folder, Tag Image / Regions, Merge Tag Sets, Apply Filters or Merge Results: captions, image and region tags, scores and provenance. For Tag Folder, original images are read from result paths automatically. For Tag Image / Regions, connect the original images for previews. No inference or file saving is performed by this viewer.",
            is_output_node=True, is_input_list=True,
            inputs=[string_input("results_json", force_input=True,
                        tooltip='Connect results_json from Tag Folder, Tag Image / Regions, Merge Tag Sets, Apply Filters or Merge Results. Tag Folder results include original image paths, so images is optional. Use results_json, not tags or a file path.'),
                    io.Int.Input("preview_limit", default=16, min=0, max=256,
                        tooltip='0 = show all results. A positive value shows only the first N results. Affects viewing only, not inference or saving. Showing all images in a large dataset can use more memory.'),
                    io.Image.Input("images", optional=True,
                        tooltip='Для результатов Tag Image / Regions подключите тот же исходный батч IMAGE: появится предпросмотр картинки и рамок. Для Tag Folder просмотрщик читает оригиналы по путям из results_json.'), SAM_REGIONS.Input("sam_regions", optional=True,
                        tooltip='Готовые маски и регионы из SAM Segment Images для этих же изображений и в том же порядке. В Tag Image / Regions используйте либо этот вход, либо пару sam_model + запросы SAM. Для просмотра масок подключите также к Results Viewer.')], outputs=[])

    @classmethod
    def execute(cls, results_json, preview_limit, images=None, sam_regions=None):
        summaries = []
        tensors = [tensor for batch in (images or []) for tensor in batch]
        records = [record for group in (sam_regions or []) for record in group]
        total = len(results_json)
        visible = results_json if preview_limit[0] == 0 else results_json[:preview_limit[0]]
        for index, encoded in enumerate(visible):
            detail = json.loads(encoded)
            image_index = detail.get("image_index", index)
            frame = (tensor_frame(tensors[image_index]) if image_index < len(tensors) else
                     file_frame(detail["image_path"]) if detail.get("image_path") else None)
            assets = {"image": None, "region_masks": {}}
            if frame is not None:
                from .comfy_preview import preview_assets
                try:
                    record = records[image_index] if image_index < len(records) else None
                    assets = preview_assets(frame, folder_paths.get_temp_directory(), record)
                finally:
                    frame.close()
            summaries.append({"detail": detail, **assets})
        return io.NodeOutput(ui={"wdv3_results": summaries, "wdv3_total": [total]})


class WDCombineDetectors(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3CombineDetectors", display_name="WDV3 Combine YOLO Detectors", category="WDV3/Regions",
            description="Собирает несколько независимо настроенных YOLO-источников в один detectors для тегирования или Collect Evidence. Имена источников должны быть уникальны. Новые входы появляются по мере подключения.",
            inputs=[io.Autogrow.Input("detectors", template=io.Autogrow.TemplatePrefix(
                DETECTORS.Input("detector",
                        tooltip='Подключите detectors от отдельно настроенной YOLO-ноды. При подключении появляется следующий вход. Все источники объединяются; их имена должны быть уникальны.'), prefix="detector", min=1, max=64))],
            outputs=[DETECTORS.Output("detectors",
                        tooltip='Список источников YOLO с индивидуальными настройками. Подключите к detectors у ноды тегирования или Collect Evidence; объединить ветки можно через Combine YOLO Detectors.')])

    @classmethod
    def execute(cls, detectors):
        from .comfy_config import combine_detectors
        return io.NodeOutput(combine_detectors(detectors.values()))


class WDCombineSAMSources(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3CombineSAMSources", display_name="WDV3 Combine SAM Queries", category="WDV3/SAM",
            description="Собирает несколько SAM-промптов и настроек регионов в общий запросы SAM для одной SAM-модели. Каждый источник сохраняет своё имя, параметры вырезки и правила тегов. Подключите результат вместе с sam_model.",
            inputs=[io.Autogrow.Input("sources", display_name="sam_queries", template=io.Autogrow.TemplatePrefix(
                SAM_SOURCES.Input("source",
                        tooltip='Подключите запросы SAM от отдельно настроенного SAM-запроса. При подключении появляется следующий вход. Все запросы используют общую модель SAM, сохраняя свои настройки и уникальные имена.'), prefix="source", min=1, max=64))],
            outputs=[SAM_SOURCES.Output("sources",
                        tooltip='Список запросов SAM с настройками масок, вырезок и правилами тегов. Подключите к входу «sam_queries» вместе с sam_model. Несколько веток объединяются через Combine SAM Queries.')])

    @classmethod
    def execute(cls, sources):
        from .comfy_config import combine_sources
        return io.NodeOutput(combine_sources(sources.values()))


def preset_directory():
    return Path(folder_paths.get_user_directory()) / "default" / "wdv3" / "configs"


def preset_files():
    paths = {}
    for label, directory in (("Example", ROOT / "configs"), ("Saved", preset_directory())):
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                paths[f"{label}: {path.stem}"] = path
    return paths


class WDSaveConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3SaveConfig", display_name="WDV3 Save Pipeline Config", category="WDV3/Settings",
            description="Сохраняет подключённые настройки тегирования, YOLO/SAM-источники, конфигурацию SAM и цепочку постобработки в переносимый JSON-пресет. Настройки берутся из конфигурационных нод. Сохранённый файл открывается через Load Pipeline Config.",
            is_output_node=True,
            inputs=[string_input("preset_name", default="my_pipeline",
                        tooltip='Имя JSON-пресета настроек, например my_pipeline. Сохраняется в пользовательской папке ComfyUI default/wdv3/configs. Затем выберите его в Load Pipeline Config.'), io.Boolean.Input("overwrite", default=False,
                        tooltip='Разрешить заменять существующие файлы с теми же именами. Если выключено, при совпадении имён будет ошибка: выберите другое имя или папку.'),
                    OPTIONS.Input("options", optional=True,
                        tooltip='Настройки из Tagging Settings или Load Pipeline Config. Задают глобальные пороги WD, формат текста и батчи. В Tag Image / Regions эти настройки задаются только через options; без подключения используются стандартные значения.'), DETECTORS.Input("detectors", optional=True,
                        tooltip='Источники YOLO из YOLO Detector / Combine YOLO Detectors / Load Pipeline Config. Их прямоугольные вырезки тегируются WD вместе с полным изображением; фон внутри вырезок сохраняется.'),
                    SAM_SOURCES.Input("sources", display_name='sam_queries', optional=True,
                        tooltip='Текстовые запросы SAM и настройки регионов из SAM Text / Region Settings, Combine SAM Queries или Load Pipeline Config. Подключайте вместе с sam_model. Каждый источник сохраняет собственные пороги, режим вырезки и правила.'), SAM_MODEL.Input("sam_model", optional=True,
                        tooltip='Настройки SAM из Load SAM 3.1 или Load Pipeline Config. Подключайте вместе с запросами SAM. SAM ищет объекты по тексту; для получения тегов также нужна модель WD.'),
                    io.Custom('WDV3_POSTPROCESSING').Input('postprocessing', optional=True,
                        tooltip='Цепочка из Postprocessing Config или Load Pipeline Config. Настройки без изображений и инференса.'),
                    io.Custom('WDV3_CALCULATION_STORE').Input('calculation_store',optional=True),
                    io.Custom('WDV3_INFERENCE').Input('inference',optional=True),
                    io.Custom('WDV3_CAPTION_READ').Input('caption_read',optional=True),
                    io.Custom('WDV3_CAPTION_EDIT').Input('caption_edit',optional=True),
                    io.Custom('WDV3_CAPTION_EXPORT').Input('caption_export',optional=True),
                    SAVE_SETTINGS.Input("save_settings", optional=True, tooltip="Сохранить настройки записи файлов."),
                    MODEL.Input("wd_model",optional=True,tooltip="Ансамбль WD Tagger Ensemble, включая участников и расписание.")],
            outputs=[io.String.Output("config_path",
                        tooltip='Полный путь к JSON-пресету. Загрузите его через Load Pipeline Config; после создания нового пресета может понадобиться обновить ComfyUI.')])

    @classmethod
    def execute(cls, preset_name, overwrite, options=None, detectors=None, sources=None, sam_model=None, postprocessing=None, **dataset_settings):
        from .comfy_config import config_data, save_config
        wd = dataset_settings.pop('wd_model',None)
        if wd is not None:
            from .comfy_ensemble import Ensemble, Member
            dataset_settings['ensemble'] = (wd if isinstance(wd,Ensemble) else Ensemble([Member('A',wd)])).config()
        if options is None and detectors is None and sources is None and sam_model is None and postprocessing is None and not any(v is not None for v in dataset_settings.values()):
            raise ValueError("Connect settings, YOLO detectors or SAM sources to save")
        path = save_config(preset_directory(), preset_name, config_data(options, detectors, sources, sam_model, postprocessing, **dataset_settings), overwrite)
        return io.NodeOutput(str(path), ui={"text": [f"Saved pipeline config: {path}"]})


class WDLoadConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="WDV3LoadConfig", display_name="WDV3 Load Pipeline Config", category="WDV3/Settings",
            description="Открывает JSON-пресет и выдаёт настройки, источники и postprocessing. Если сохранён ансамбль, подключите wd_model. Для старых пресетов используйте Load Tagger Model.",
            inputs=[io.Combo.Input("preset", options=list(preset_files()) or ["No saved configs"],
                        tooltip='Сохранённый или примерный JSON-пресет. Подключите его выходы к ноде тегирования. Модели и изображения не хранятся в пресете; если новый файл не появился в списке, обновите ComfyUI.')],
            outputs=[OPTIONS.Output("options",
                        tooltip='Глобальные настройки тегирования. Подключите к options у Tag Image / Regions, Tag Folder, Collect Evidence или Apply Filters; также можно сохранить через Save Pipeline Config.'), DETECTORS.Output("detectors",
                        tooltip='Список источников YOLO с индивидуальными настройками. Подключите к detectors у ноды тегирования или Collect Evidence; объединить ветки можно через Combine YOLO Detectors.'), SAM_SOURCES.Output("sources",
                        tooltip='Список запросов SAM с настройками масок, вырезок и правилами тегов. Подключите к входу «sam_queries» вместе с sam_model. Несколько веток объединяются через Combine SAM Queries.'),
                     SAM_MODEL.Output("sam_model",
                        tooltip='Настройки модели SAM. Подключите к sam_model вместе с запросами SAM из SAM Text / Region Settings; отдельная модель WD нужна для распознавания тегов.'),
                     io.Custom('WDV3_POSTPROCESSING').Output('postprocessing',
                        tooltip='Сохранённая цепочка локальных операций для Filter Tag Sets. Старый пресет возвращает пустую цепочку.'),
                     io.Custom('WDV3_CALCULATION_STORE').Output('calculation_store'),
                     io.Custom('WDV3_INFERENCE').Output('inference'),
                     io.Custom('WDV3_CAPTION_READ').Output('caption_read'),
                     io.Custom('WDV3_CAPTION_EDIT').Output('caption_edit'),
                     io.Custom('WDV3_CAPTION_EXPORT').Output('caption_export'),
                      SAVE_SETTINGS.Output("save_settings", tooltip="Настройки записи для Tag Folder или Save Result."),
                      MODEL.Output("wd_model",tooltip="Сохранённый ансамбль WD. В старых пресетах отсутствует."),
                      PROFILES.Output('coordinate_profiles', tooltip='Профили из Result Save Settings для Save Compact JSON или продолжения цепочки.')])

    @classmethod
    def fingerprint_inputs(cls, preset):
        import hashlib
        path = preset_files().get(preset)
        return hashlib.sha256(path.read_bytes()).hexdigest() if path else "missing"

    @classmethod
    def execute(cls, preset):
        from .comfy_config import config_values
        path = preset_files().get(preset)
        if path is None:
            raise ValueError("Unknown preset. Refresh ComfyUI to update the preset dropdown.")
        data = json.loads(path.read_text(encoding="utf-8"))
        options, detectors, sources, model = config_values(data)
        from .comfy_ensemble import from_config
        from .Scripts.tag_postprocessing import validate_chain
        return io.NodeOutput(Bundle.pack('rules',options), detectors, sources, sam_model_settings(**model) if model else None,
                             validate_chain(data.get('postprocessing', [])),
                             *(data.get(key) for key in ('calculation_store','inference','caption_read','caption_edit','caption_export','save_settings')),
                             from_config(data['ensemble'],load=True) if 'ensemble' in data else None,
                             (data.get('save_settings') or {}).get('coordinate_profiles'))


NODE_CLASSES = [WDTaggingOptions, WDRegionRules, WDYOLODetector, WDSAMLoader, WDSAMSource,
                WDSAMSegment, WDLoadFolder, WDTagFolder, WDPreview, WDCombineDetectors, WDCombineSAMSources,
                WDSaveConfig, WDLoadConfig, WDSaveResult, WDSaveRegionResults, WDSaveBatchResults, WDResultSaveSettings]

from .comfy_pipeline_nodes import NODE_CLASSES as PIPELINE_CLASSES
NODE_CLASSES += PIPELINE_CLASSES
from .comfy_persistent_nodes import NODE_CLASSES as DATASET_CLASSES
NODE_CLASSES += DATASET_CLASSES
from .comfy_optimizer_nodes import NODE_CLASSES as PROFILE_CLASSES
NODE_CLASSES += PROFILE_CLASSES
from .comfy_rule_nodes import NODE_CLASSES as RULE_CLASSES
NODE_CLASSES += RULE_CLASSES
from .comfy_ensemble_nodes import NODE_CLASSES as ENSEMBLE_CLASSES
NODE_CLASSES += ENSEMBLE_CLASSES
NODE_CLASSES.append(WDCoordinateSettings)
from .comfy_review_nodes import CompareTags, ReleaseReference
NODE_CLASSES.extend([CompareTags, ReleaseReference])
