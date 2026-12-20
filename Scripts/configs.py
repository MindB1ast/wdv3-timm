"""Serializable detector settings and public notebook options."""

# Файл для классов конфигов
from dataclasses import dataclass, InitVar, asdict
from copy import deepcopy
from typing import List, Optional

from simple_parsing import field as sp_field

from .types import PathInput, Scores


# класс конфига для настройки раьоты yolo моделей + параметров работы теггера в найденой области
@dataclass
class DetectorConfig:  # pylint: disable=R0902  # Public configuration fields.
    """Settings and independent tag rules for one detector."""

    name: str  # Как будет отображатся название модели в результате
    model_path: str  # Путь до помдели
    confidence: float = 0.25  # Confedence для определения областей
    classes: Optional[List[int]] = None  # Классы определяемые моделью, если может в несколько
    remove_tags_from_full: Optional[List[str]] = (
        None  # Для удаления тегов с предсказания с полной картинки при использовании этой модели
    )
    remove_tags_from_region: Optional[List[str]] = (
        None  # Удаление тегов из предсказаний в области определенной этой моделью
    )
    add_tags_to_region: Scores | None = None  # Добавляет теги в этот регион
    exclude_from_region: Optional[List[str]] = None
    # specific_excluded_tags: List[str] = None
    region_gen_threshold: Optional[float] = None  # Порог для общих тегов в регионах
    region_char_threshold: Optional[float] = None  # Порог для тегов персонажей в регионах
    only_from_source: Optional[List[str]] = None
    allowed_tags: Optional[List[str]] = None
    device: str = "auto"
    download_missing: bool = True
    full_image_only_tags: Optional[List[str]] = None
    remove_tags_from_full_regex: Optional[List[str]] = None
    remove_tags_from_region_regex: Optional[List[str]] = None
    exclude_from_region_regex: Optional[List[str]] = None
    only_from_source_regex: Optional[List[str]] = None
    allowed_tags_regex: Optional[List[str]] = None
    full_image_only_tags_regex: Optional[List[str]] = None
    children: InitVar[dict | None] = None
    wd_view: InitVar[dict | None] = None
    custom_rules: InitVar[list | None] = None

    def __post_init__(self, children=None, wd_view=None, custom_rules=None):
        from .custom_rules import rules
        self.custom_rules = rules(custom_rules) if custom_rules is not None else []
        if wd_view is not None:
            from .sam_config import wd_config
            wd_config(wd_view)
        self.wd_view = deepcopy(wd_view)
        self._children = deepcopy(children)
        if self.classes is None:
            self.classes = [0]
        if self.remove_tags_from_full is None:
            self.remove_tags_from_full = []
        if self.remove_tags_from_region is None:
            self.remove_tags_from_region = []
        if self.add_tags_to_region is None:
            self.add_tags_to_region = {}
        if self.exclude_from_region is None:
            self.exclude_from_region = []
        from .tag_utils import parse_tags
        self.only_from_source = parse_tags(self.only_from_source)
        self.allowed_tags = parse_tags(self.allowed_tags)
        if self.full_image_only_tags is not None:
            self.full_image_only_tags = parse_tags(self.full_image_only_tags)
        from .tag_utils import REGEX_RULE_FIELDS, parse_regex, rule_matcher
        for field in REGEX_RULE_FIELDS:
            setattr(self, field + '_regex', parse_regex(getattr(self, field + '_regex')))
            rule_matcher(self, field)

    def to_dict(self):
        value = asdict(self)
        if self.custom_rules:
            value['custom_rules'] = deepcopy(self.custom_rules)
        if self.wd_view is not None:
            value['wd_view'] = deepcopy(self.wd_view)
        if self._children is not None:
            value['children'] = deepcopy(self._children)
        return value

    @classmethod
    def from_dict(cls, values):
        config=cls(**values)
        if 'classes' in values:
            config.classes=values['classes']
        return config


#        if self.specific_excluded_tags is None:
#            self.specific_excluded_tags = []


# Пример конфига для настройки yolo моделей и обработки рещультата областей, должен быть в формате
# json и передан в BatchWork параметром detectors_config, пример конфига detectors.json
EXAMPLE_DETECTORS_CONFIG = [
    {
        "name": "person_detector",
        "model_path": "yolov8n.pt",
        "confidence": 0.25,
        "classes": [0],
        "remove_tags_from_full": [
            "1girl",
            "1boy",
        ],  # Удалить теги полной области при нахождении моделью области
        "remove_tags_from_region": ["multiple views"],  # удалить теги из найденой области
        "add_tags_to_region": {
            "person": 1.0
        },  # Добавление тега в теги области при нахождении области на картинки
        "exclude_from_region": ["close-up", "cowboy_shot", "full_body"],
        # "specific_excluded_tags": [],
        "region_gen_threshold": 0.4,
        "region_char_threshold": 0.8,
    },
    {
        "name": "face_detector",
        "model_path": "yolov8n-face.pt",
        "confidence": 0.3,
        "classes": [0],
        "remove_tags_from_full": ["face"],
        "remove_tags_from_region": ["full body"],
        "add_tags_to_region": {"face": 1.0},
        "exclude_from_region": ["1girl", "portrait", "upper_body"],
        "specific_excluded_tags": ["blue_eyes", "green_eyes", "yellow_eyes", "smile"],
        "region_gen_threshold": 0.5,
        "region_char_threshold": 0.85,
    },
]


@dataclass
class ScriptOptions:  # pylint: disable=R0902  # Public configuration fields.
    """Legacy notebook and command-line batch options."""

    ImageFolder: PathInput = sp_field(positional=True)  # pylint: disable=C0103
    model: str = sp_field(default="vit")
    gen_threshold: float = sp_field(default=0.35)
    char_threshold: float = sp_field(default=0.75)
    batch: int = sp_field(default=1)
    recursive: bool = sp_field(default=False)
    model_folder: PathInput = sp_field(default="./models/taggers/")  # Для моделей тегирования
    yolo_model_dir: PathInput = sp_field(default="./models/yolo/")  # Для YOLO моделей
    detectors_config: PathInput = sp_field(default="detectors.json")
    output_file: PathInput | None = sp_field(default="results.json")
    save_txt: bool = sp_field(default=True)  # Сохранять ли теги в TXT файлы
    append_txt: bool = sp_field(default=True)  # Добавлять ли теги к существующим TXT файлам
    add_tags_before: str = sp_field(default="")  # Теги для добавления в начало
    add_tags_after: str = sp_field(default="")  # Теги для добавления в конец
    remove_tags: str = sp_field(default="")  # Теги для удаления
    sam_config: PathInput | None = sp_field(default=None)
    sam_python: PathInput | None = sp_field(default=None)
    regions_output_dir: PathInput = sp_field(default="./region_runs")
    sam_batch_size: int = sp_field(default=1)
    region_batch_size: int = sp_field(default=8)
    sam_timeout: float = sp_field(default=300.0)
    schedule: str = sp_field(default="frame")
    low_memory_mode: bool = sp_field(default=True)
    cache_mode: str = sp_field(default="reuse")
    cache_dataset_root: PathInput | None = sp_field(default=None)
    cache_refresh: str = sp_field(default="")
    reserve_mib: int = sp_field(default=768)
    tree_limit_mib: int = sp_field(default=4608)
    poll_seconds: float = sp_field(default=0.25)
