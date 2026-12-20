# Каталог оптимизатора WDV3: примеры, модели и диагностика

Модуль `manager/optimizer_catalog.py` — read-only каталог для оптимизатора
(`openspec/changes/add-wdv3-optimizer`, задачи 2.1 и 2.2). Он:

- описывает пять версионированных примеров графов из `examples/` с
  закреплёнными sha256, назначением, ветками, связями, изменяемыми полями,
  ограничениями, зависимостями и примером разбора результата;
- ищет примеры, карточки моделей и внешние находки по цели (например,
  `bow` / `ribbon`);
- различает найденный, установленный, неполный и проверенный источник;
- блокирует несовместимый снимок графа с явным диагнозом без молчаливой
  замены модели, без изменения исходного графа и без исполнения кода.

Ограничения модуля:

- только стандартная библиотека (`copy`, `hashlib`, `json`, `pathlib`, `re`);
  нет импорта ComfyUI, torch, requests или huggingface_hub;
- исходные файлы `examples/comfyui_wdv3_*.json` только читаются; модуль не
  записывает их и не создаёт копии;
- модуль не скачивает и не устанавливает веса; отсутствующая модель — это
  диагностика `missing_model`, а не автоматическая загрузка или подмена;
- проверка модели по умолчанию не заявляет, что хеш весов, классы,
  совместимость или стоимость подтверждены: для этого нужен явный манифест
  проверки (`verification`).

## Публичный API

Импорт: `from manager import optimizer_catalog as catalog`.

### Примеры и графы

| Функция | Назначение |
| --- | --- |
| `verify_examples()` | Сверяет все пять файлов с закреплёнными sha256; возвращает `ok`, `checked_at`, список записей. |
| `example_checksums()` | Список записей `{id, file, path, exists, pinned_sha256, actual_sha256, matches}`. |
| `example_integrity(example_id)` | Запись контрольной суммы одного примера. |
| `list_examples(verify_hash=False)` | Метаданные пяти примеров без графа; при `verify_hash=True` расхождение хеша вызывает `HashMismatchError`. |
| `load_example(example_id, verify_hash=True)` | Метаданные примера плюс разобранный граф (`graph.nodes`, `graph.links`, `graph.parameters`, `graph.diagnostics`). |
| `parse_graph(workflow)` | Разбор UI-снимка ComfyUI: узлы, виджеты, слоты, связи, параметры и структурные диагностики. Снимок не мутируется. |

Известные id примеров: `pipeline_yolo`, `multi_yolo`, `multi_sam`,
`evidence`, `tag_rule_preset`. Для неизвестного id выбрасывается
`UnknownExampleError`.

### Карточки моделей и статусы

| Функция | Назначение |
| --- | --- |
| `list_model_cards(kind=None, *, roots=None, verification=None, comfyui_root=None)` | Все карточки (или только `wd`, `yolo`, `sam`, `external`) с локальным статусом. |
| `get_model_card(identifier, *, roots=None, verification=None, comfyui_root=None)` | Одна карточка по id, имени репозитория или алиасу (`vit`, `person_yolov8m-seg.pt`, ...). Неизвестный идентификатор — `KeyError`. |
| `model_status(card_or_identifier, *, roots=None, verification=None, comfyui_root=None)` | Статус готовности карточки без побочных эффектов. |
| `resolve_roots(roots=None, comfyui_root=None)` | Упорядоченный список корней поиска без дублей. |
| `research_notes()` | Копия исследовательских заметок (включая поиск детекторов bow/ribbon). |

`roots` — корень проекта или список корней (по умолчанию `ROOT`); пути
`models/...` проверяются относительно каждого корня. `comfyui_root` —
необязательный путь (или список путей) к установке ComfyUI, то есть каталог,
содержащий `models/`; он добавляется к `roots` и позволяет найти модели в
раскладке ComfyUI без жёстко заданных абсолютных путей:

- WD-теггеры: `models/wdv3/taggers/<slug>` (и `SmilingWolf`/`animetimm`),
  а также `models/taggers/...`;
- YOLO: `models/wdv3/yolo`, `models/yolo`, `models/ultralytics/bbox|segm`;
- SAM 3.1: `models/sam3` (относительно переданного корня).

Например, `get_model_card("yolo-person-yolov8m-seg", roots=[project_root],
comfyui_root=comfyui_root)` проверяет оба корня и возвращает
`location_relative="models/wdv3/yolo"`, если файл лежит в раскладке ComfyUI.
Если передан только `comfyui_root`, проект `ROOT` всё равно ищется первым;
если передан `roots`, используется он, затем `comfyui_root`. Неподдерживаемая
раскладка (файл не в одном из ожидаемых `local_locations`) не угадывается:
карточка остаётся `discovered`, а `expected_locations` перечисляет
проверенные пути. `verification` — словарь или путь к JSON-манифесту проверки
(см. ниже).

Карточка содержит: `id`, `kind`, `name`, `title`, `aliases`, `url`,
`license`, `version`, `revision`, `published_at`, `provenance`, `capabilities`,
`detects`, `search_terms`, `anime_suitability`, `limitations`, `integration`,
`required`, `local_locations`, `weights_file`, `gated`, `manual_only`,
`usable_for_wdv3`, а также вычисляемые поля:

- `discovered` — источник известен каталогу (всегда `True`);
- `installed` — обязательные файлы найдены в одном из `roots`;
- `verified` — установленная модель подтверждена манифестом проверки;
- `ready` — установленная модель без проваленной проверки (для
  `discovered`/`incomplete` всегда `False`);
- `state` — `discovered` | `incomplete` | `installed` | `verified`;
- `location`, `location_relative`, `expected_locations`, `present_files`,
  `missing_requirements`, `partial_locations`;
- `verification` — `{state, checked, hash_checked, hash_ok, files,
  classes_or_prompts, compatibility, cost, source, notes}`;
- `unknowns` — какие сведения не подтверждены: `weights_sha256`,
  `classes_or_prompts`, `compatibility`, `cost_by_measurement`, `revision`.

Значения `state`:

- `discovered` — карточка известна, но обязательные файлы не найдены (или
  внешний кандидат не является локальной установкой);
- `incomplete` — в каталоге установки есть часть обязательных файлов, но не
  все; `missing_requirements` перечисляет недостающее;
- `installed` — обязательные файлы на месте; хеш весов/классы/совместимость
  не подтверждены (`verification.state = "unverified"`), поэтому
  `ready=True`, но `verified=False` и `unknowns` не пуст;
- `verified` — файлы на месте, хеши из манифеста совпали, совместимость не
  `False`; `verified=True`, `ready=True`.

`verification.state` также принимает `not_installed` (модель не установлена),
`not_applicable` (внешний кандидат без локальной установки) и `mismatch`
(хеш или совместимость не совпали; тогда `ready=False`).

Требования к файлам задаются группами альтернатив. Например, для SAM 3.1
нужны `model.safetensors`, `config.json`, `processor_config.json` **или**
`preprocessor_config.json`, а токенизатор — `tokenizer.json` **или**
`vocab.json` + `merges.txt`. Для WD-теггеров SmilingWolf нужны
`config.json`, `selected_tags.csv` и `model.safetensors` или
`pytorch_model.bin`; для animetimm дополнительно `preprocess.json`.

### Манифест проверки

Без манифеста карточка честно остаётся `installed` с
`verification.state="unverified"`. Манифест передаётся как словарь или путь
к JSON:

```json
{
  "models": {
    "yolo-person-yolov8m-seg": {
      "weights_sha256": "<sha256 файла person_yolov8m-seg.pt>",
      "classes": [0],
      "compatibility": true,
      "cost": {"cold_seconds": 12.4}
    },
    "SmilingWolf/wd-vit-tagger-v3": {
      "files": {"model.safetensors": "<sha256>"},
      "classes": "selected_tags.csv",
      "compatibility": true,
      "cost": {"refilter_seconds": 0.8}
    }
  }
}
```

Ключом может быть `id`, `name` или алиас карточки. Поддерживаются
`weights_sha256`/`sha256` (и необязательный `weights_file`) либо `files` как
отображение относительных имён файлов в ожидаемые sha256. `classes`/`prompts`,
`compatibility` и `cost` записываются в `verification` и убирают
соответствующие пункты из `unknowns`. Проверка только читает файлы.

### Совместимость снимка

`diagnose_compatibility(snapshot=None, *, example_id=None, roots=None,
verification=None, comfyui_root=None)` принимает JSON-объект графа, путь к
JSON-файлу, id примера или `example_id` при `snapshot=None`. Параметр
`comfyui_root` действует так же, как в карточках моделей, и проверяет
раскладку ComfyUI вместе с корнем проекта. Возвращает:

```json
{
  "ok": false,
  "blocked": true,
  "checked_at": "2026-12-18",
  "example_id": "pipeline_yolo",
  "source_path": "...",
  "hash_ok": true,
  "version": 0.4,
  "diagnostics": [{"code": "missing_model", "severity": "error", "...": "..."}],
  "errors": ["..."],
  "warnings": ["..."],
  "models": ["..."],
  "auto_substitutions": []
}
```

Исполнение считается заблокированным (`blocked=True`, `ok=False`), если есть
хотя бы одна диагностика с `severity="error"`. Предупреждения (`warning`) не
блокируют, но показывают неизвестность или непроверенный пресет.

Коды диагностик:

| Код | Серьёзность | Когда возникает |
| --- | --- | --- |
| `unsupported_workflow_version` | error | `version` не входит в `(0.4,)`. |
| `unsupported_layout` | error | Нет массивов `nodes`/`links`, узел/связь неверного формата, ошибка чтения JSON, отсутствует файл снимка (`snapshot_not_found` — отдельный код). |
| `snapshot_not_found` | error | Переданный путь к файлу не существует. |
| `unsupported_node_layout` | error | Неожиданное число widgets, имена/порядок входов или выходов не совпадают со схемой (допускаются только префиксы объявленных сокетов). |
| `unknown_node` | error | Неизвестная операция/тип узла; в поле `operation` указан тип. |
| `duplicate_node_id` / `duplicate_link_id` | error | Повторяющиеся id узлов или связей. |
| `dangling_link` | error | Связь ссылается на отсутствующий узел/несуществующий слот или фактический сокет не содержит эту связь. |
| `type_mismatch` | error | Тип связи/сокета не совпадает с типом, ожидаемым схемой. |
| `duplicate_source_name` | error | Два YOLO/SAM источника имеют одинаковое `source_name`. |
| `example_hash_mismatch` | error | Файл с именем закреплённого примера имеет sha256, отличный от закреплённого. |
| `missing_model` | error | Карточка модели в состоянии `discovered`/`incomplete` или локальный путь (`local_model_path`, `custom_model_path`) неполон. В `suggestions` перечислены установленные кандидаты, но `auto_substituted=False`. |
| `unknown_model` | error | Идентификатор модели отсутствует в каталоге и не найден локально для YOLO. |
| `model_verification_failed` | error | Манифест проверки сообщил о несовпадении хеша или `compatibility=false`. |
| `missing_dependency_file` | error | Пресет `Example: <name>` не найден в `configs/<name>.json`. |
| `uncatalogued_model` | warning | YOLO-файл найден в `models/yolo`, но карточки для него нет. |
| `model_not_verified` | warning | Модель установлена, но манифест проверки не подтверждает хеш/классы/совместимость. |
| `unverified_preset` | warning | Пресет `Saved: ...` хранится в пользовательской папке ComfyUI и здесь не проверяется. |

Модуль не подменяет модели: при `missing_model` поле `suggestions` лишь
перечисляет установленные альтернативы с пометкой о необходимости явного
изменения графа, а `auto_substitutions` всегда пуст. Входной словарь графа не
изменяется — это проверено тестом на глубоком сравнении до и после.

### Поиск по цели

`search_catalog(goal, *, roots=None, verification=None, include_external=True,
include_examples=True, include_models=True, include_research=True)` возвращает:

- `tokens` — нормализованные токены запроса;
- `examples` — подходящие примеры с полными метаданными, `integrity` и
  `match={score, matched_terms}`;
- `models` — подходящие карточки с локальным статусом и `match`;
- `detector_options` — id найденных карточек по видам `yolo`, `sam`,
  `external`;
- `route_summary` — id примеров по маршрутам `yolo_examples`,
  `sam_examples`, `crop_change_examples`, `filter_examples`;
- `research` — исследовательские заметки;
- `missing_capabilities` — явные пробелы (например, отсутствие публичных
  специализированных аниме YOLO-весов для bow/ribbon) с вариантами и
  требованиями, `auto_install=False`;
- `notes` — пояснения, что ничего не устанавливается автоматически.

`catalog_summary(*, roots=None, verification=None)` даёт компактную сводку:
`examples_ok`, `example_ids`, `model_counts`, `ready_models`, `roots`.

Запрос `bow` (и `ribbon`, и русские `банты`/`ленты`) расширяет токены
синонимами `bow`/`ribbon`/`accessory`, чтобы вместе показать YOLO-примеры,
SAM-примеры, изменение вырезки и фильтров.

## Пять версионированных примеров

sha256 закреплены в модуле и проверяются при `load_example` /
`verify_examples` / `diagnose_compatibility`:

| id | Файл | sha256 | Назначение |
| --- | --- | --- | --- |
| `pipeline_yolo` | `examples/comfyui_wdv3_pipeline_yolo.json` | `11bdb6751ee320fba2e01ae0ea628c1950ff7b068a1cb61aa1a1c60118f66adc` | Базовый проход: WD тегирует полный кадр и один YOLO-источник `person` (bbox-вырезки); ветки `full_frame`, `yolo_person`, `preview`. |
| `multi_yolo` | `examples/comfyui_wdv3_multi_yolo.json` | `70cdd5430d15b76b7b7d00cc9136c0714fcb882d7234ac8190c09b675d97abb9` | Два независимых YOLO-источника (`person` и `face`) объединяются через `WDV3CombineDetectors`; отдельные `WDV3RegionRules` и пороги, разные `confidence`. |
| `multi_sam` | `examples/comfyui_wdv3_multi_sam.json` | `2c1d42cc8091a86f7e10af061ad5c4bbf973024e1ef4e36e29599675dacb0585` | SAM 3.1 с тремя запросами (`person_detail`, `person_context`, `cup`), разными `prompt`, `confidence`, `view_mode` (`mask`/`bbox`) и `padding_px`; `WDV3CombineSAMSources`. |
| `evidence` | `examples/comfyui_wdv3_evidence.json` | `5b179c8d5b1c8d7ae09542add998d83f6df17ebf25605ea5acd715cf898f02ae` | `CollectEvidence` (сырые WD-оценки person+face) → `ApplyFilters` (пороги/правила без повторного inference) → `Inspect` → `ExportReport` (JSON/HTML/TXT). Цепочка `previous_detectors`, правило `face` с `add_to_regions` и `require_full_confirmation`. |
| `tag_rule_preset` | `examples/comfyui_wdv3_tag_rule_preset.json` | `077a58933fb85ebfcbe5e3f652bffdbe1850e85ac32553ce6089d2c6c2c71cdf` | Без моделей и изображений: `WDV3CustomTagRule` (`face-copy`, `.*_eyes`, `copy`, `aggregate`) и `RegionRules` → `TagRuleExample` → `FilterTagSets` → `MergeTagSets` → `Inspect`; параллельно `LoadConfig` (`Example: custom_rule_demo`) и `SaveConfig` (`face_copy_demo`). |

Для каждого примера в `load_example` доступны:

- `branches` — именованные ветки с id узлов и описанием;
- `editable` — узлы, изменяемые поля и пояснения (что меняет inference, а что
  только показ/экспорт);
- `constraints` — ограничения (например, `person_yolov8m-seg.pt` отсутствует
  локально; имена источников уникальны; `ApplyFilters` требует тот же набор
  имён источников; `SaveConfig` пишет пользовательский пресет);
- `dependencies` — модели, ноды и файлы;
- `result_parsing` — выходы (`tags`, `results_json`, `evidence`, `report`),
  поля JSON-результата и пример чтения;
- `graph` — `version`, `nodes` (тип, заголовок, `widgets`, слоты),
  `links` (`[id, from_node, from_slot, to_node, to_slot, type]`),
  `parameters` (значения виджетов по узлам), `diagnostics`.

Схемы нод (`LoadImage`, `WDV3ModelLoader`, `WDV3Options`, `WDV3RegionRules`,
`WDV3YOLODetector`, `WDV3CombineDetectors`, `WDV3SAMLoader`, `WDV3SAMSource`,
`WDV3CombineSAMSources`, `WDV3Tagger`, `WDV3Preview`, `WDV3CollectEvidence`,
`WDV3ApplyFilters`, `WDV3FilterTagSets`, `WDV3MergeTagSets`, `WDV3Inspect`,
`WDV3ExportReport`, `WDV3CustomTagRule`, `WDV3TagRuleExample`,
`WDV3SaveConfig`, `WDV3LoadConfig`) заданы в модуле. В примерах сохранены
более старые (короткие) варианты сокетов, поэтому проверка допускает
префиксы объявленных входов/выходов; для `WDV3RegionRules` допустимы 17 или
21 виджет.

### Проверка на локальной установке (2026-12-18)

- Без переданного корня ComfyUI `pipeline_yolo`, `multi_yolo`, `evidence`
  **заблокированы** в корне проекта: `missing_model` для
  `person_yolov8m-seg.pt` (узел 7/12/7). В `models/yolo` проекта установлен
  только `person_yolov8s-seg.pt`; он предлагается в `suggestions`, но не
  подменяется молча.
- При передаче `comfyui_root` (каталог установки ComfyUI, содержащий
  `models/wdv3/yolo/person_yolov8m-seg.pt`) вместе с `roots=[корень проекта]`
  все три графа **проходят** с предупреждениями `model_not_verified`: файл
  найден в `models/wdv3/yolo`, хеш/классы не подтверждены без манифеста.
  Конкретный абсолютный путь установки в коде и документации не хранится.
- `multi_sam` — **проходит** с предупреждениями `model_not_verified`
  (WD `vit` и SAM `unsloth/sam3.1` установлены, но манифест проверки не
  передан).
- `tag_rule_preset` — **проходит** без предупреждений: модели не нужны,
  `configs/custom_rule_demo.json` существует.

## Карточки моделей

Все карточки проверены 2026-12-18 по Hugging Face API / Civitai API и
файлам репозитория; веса не скачивались.

### Локальные WD-теггеры (`kind=wd`)

| id | Источник | Лицензия | Версия/revision | Требуемые файлы | Локально |
| --- | --- | --- | --- | --- | --- |
| `wd-vit-tagger-v3` | https://huggingface.co/SmilingWolf/wd-vit-tagger-v3 (алиас `vit`) | apache-2.0 | `7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f` | `config.json`, `selected_tags.csv`, `model.safetensors`/`pytorch_model.bin` | `models/taggers/wd-vit-tagger-v3` — installed |
| `wd-eva02-large-tagger-v3` | https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3 (алиас `big`) | apache-2.0 | `b25b82a03f7282e41aa2f257a52c7583b710bd1c` | то же | `models/taggers/wd-eva02-large-tagger-v3` — installed |
| `caformer-b36-dbv4-full` | https://huggingface.co/animetimm/caformer_b36.dbv4-full | gpl-3.0 | `aac0699c88553d50eb673b41a81d8222936b22b2` | плюс `preprocess.json` | `models/taggers/animetimm/caformer_b36.dbv4-full` — installed |
| `convnextv2-huge-dbv4-full` | https://huggingface.co/animetimm/convnextv2_huge.dbv4-full | gpl-3.0 | `18177355d1448a69bafb0410a0608e144f714e8b` | плюс `preprocess.json` | `models/taggers/animetimm/convnextv2_huge.dbv4-full` — installed |

Все четыре — теггеры Danbooru/аниме-тегов, а не детекторы: они не локализуют
`bow`/`ribbon`. У animetimm upstream gated (`auto`), лицензия GPL-3.0 требует
проверки условий использования. Снимок каталога также сохранён в
`Scripts/tagger_models.json` (2026-11-02) и `docs/tagger-models.md`.

### YOLO-детекторы (`kind=yolo`)

| id | Файл / источник | Лицензия | Локально | Назначение и ограничения |
| --- | --- | --- | --- | --- |
| `yolo-face-yolov9c` | `face_yolov9c.pt`, https://huggingface.co/Bingsu/adetailer | apache-2.0 | `models/yolo/face_yolov9c.pt` — installed | Лица (bbox), один класс; bow/ribbon не детектирует. |
| `yolo-person-yolov8s-seg` | `person_yolov8s-seg.pt`, Bingsu/adetailer | apache-2.0 | `models/yolo/person_yolov8s-seg.pt` — installed | Person (класс 0 COCO); `-seg` не даёт маску в WDV3 — вырезка по bbox. |
| `yolo-person-yolov8m-seg` | `person_yolov8m-seg.pt`, Bingsu/adetailer | apache-2.0 | **discovered** в корне проекта; **installed** при переданном `comfyui_root` с `models/wdv3/yolo/person_yolov8m-seg.pt` | Модель, выбранная в `pipeline_yolo`/`multi_yolo`/`evidence`; без доступного корня с файлом эти графы заблокированы. |
| `yolo-yolov8x6-animeface` | `yolov8x6_animeface.pt`, https://huggingface.co/Fuyucchi/yolov8_animeface | agpl-3.0 | `models/yolo/yolov8x6_animeface.pt` — installed | Аниме-лица; заявленные автором mAP50≈0.953 не перепроверялись; только лица. |

Bingsu/adetailer revision закреплён как
`53cc19de382014514d9d4038601d261a7faa9b7b`. Классы/точность локальных весов
в этом каталоге не измеряются (пункт `unknowns`).

### SAM (`kind=sam`)

| id | Источник | Лицензия | Версия/revision | Локально |
| --- | --- | --- | --- | --- |
| `sam3.1-unsloth` | https://huggingface.co/unsloth/sam3.1 (производная `facebook/sam3.1`, `Sam3Model`/`Sam3Processor`, BF16 ~1.68 GB) | other: SAM License (`license_name=sam-license`) | `cd3538905f98152ba184d2791fc5aa5d06e2ae45` | `models/sam3` — installed |
| `sam3.1-facebook` | https://huggingface.co/facebook/sam3.1 (upstream, gated manual) | other: SAM License | `daa63191845a41281374e725f4c9e51c7a824460` | discovered (не установлен) |

SAM 3.1 — открытый словарь текстовых запросов: `WDV3SAMSource` с
`prompt='bow'` или `'ribbon'` возвращает маски/bbox/confidence. Это не теггер:
теги вырезок распознаёт WD, а сама маска не подтверждает тег. Модель не
специализирована на аниме-аксессуарах; точность на мелких украшениях не
проверена. Лицензия SAM License (не Apache/MIT) требует ознакомления.
Для `sam3.1-unsloth` обязательны `model.safetensors`, `config.json`,
`processor_config.json` (или `preprocessor_config.json`) и токенизатор
(`tokenizer.json` или `vocab.json` + `merges.txt`).

### Внешние кандидаты и исследование bow/ribbon (`kind=external`)

Специализированные публичные YOLO-веса именно для `bow`/`ribbon` в
аниме-стиле, готовые для `WDV3YOLODetector` и установленные локально, **не
найдены**. Выполненные проверки (без скачивания весов): поиск Hugging Face
API по `anime accessory`, `ribbon detection`, `accessories detection`,
`hair ornament` (пусто); `Bingsu/adetailer` (только face/hand/person/
deepfashion2); детекторы автора `deepghs` (face/head/censor/monochrome и др.,
без bow/ribbon); поиск Civitai (в основном LoRA/персонажи, не детекторы).

Найденные варианты:

| id | Ссылка | Лицензия/условия | Что известно | Ограничения |
| --- | --- | --- | --- | --- |
| `civitai-head-accessories-99coins` | https://civitai.com/models/1089176 (`99coins_headWear_v20_seg.zip`, v1.0) | Кастомные условия Civitai: `allowNoCredit=true`, `allowCommercialUse=[Image, RentCivit, Rent, Sell, SellMerge]`, `allowDerivatives=true`, `allowDifferentLicense=true` (не SPDX) | ADetailer Head Accessory Segmentation / 99coins; обучение на 816 аниме-изображениях; YOLOv8-seg; в списке «What Can Be Detected?» есть Ribbons, Hairband, Hair Ornaments, Hats, Tiaras, Crowns и др. | Нет отдельного класса `bow`; возможны ложные срабатывания на узлах/лентах; поставляется ZIP-архивом для ADetailer, не готовым `.pt` для прямого выбора в WDV3 — нужно ручное извлечение и проверка class ids/совместимости; стиль semi-realistic не проверялся. |
| `civitai-jewelry-detector-leopard9` | https://civitai.com/models/2762281 (`jewelryDetector_v021.pt`, v0.2.1) | Кастомные условия Civitai (те же разрешения, не SPDX) | Jewelry detector (ADetailer), YOLO11s-seg, аниме-украшения; классы `gem_jewelry`, `loop_jewelry`, `bracelet`, `long_jewelry`, `ribbon_accessory`, `bell`, `emblem_accessory`, `necklace`, `heart_emblem`, `cross_emblem`; ~190 обучающих изображений; валидация 34 изображения / 107 объектов: Box P=0.730, R=0.632, mAP50=0.685, mAP50-95=0.560 (по описанию автора) | Alpha-версия; мелкие/тонкие ленты и цепочки могут пропускаться или неверно классифицироваться; отдельного класса `bow` нет; `.pt` совместим с YOLO-форматом, но пригодность для WDV3 требует ручной проверки; semi-realistic/stylized аниме не проверялся. |
| `grounding-dino-base` | https://huggingface.co/IDEA-Research/grounding-dino-base | apache-2.0 | Zero-shot детекция bbox по текстовому запросу (потенциально `bow`, `ribbon`) | Не нода WDV3/ComfyUI — нужен внешний адаптер/исполнитель; не установлен; точность на аниме-аксессуарах не проверена. |
| `owlv2-base-patch16-ensemble` | https://huggingface.co/google/owlv2-base-patch16-ensemble | apache-2.0 | Zero-shot детекция по текстовым запросам | То же: вне WDV3, не установлен, точность на аниме не проверена. |
| `fashionpedia-yolo8-recipe` | https://huggingface.co/louisJLN/yolo8-fashionpedia | Репозиторий MIT; датасет `detection-datasets/fashionpedia` — CC-BY-4.0 | `fashionpedia.yaml` содержит классы `bow` (38) и `ribbon` (41) среди 46 классов Fashionpedia | **Веса не опубликованы**: в `tree/main` только notebooks, yaml, результаты и скрипты, без `.pt`/`.onnx`. Это рецепт обучения, а не готовый детектор; Fashionpedia — фотографии модной одежды, пригодность на аниме низкая. |

Итог поиска (поле `research[0].finding` и `missing_capabilities` в
`search_catalog("bow")`):

1. **SAM 3.1** (`unsloth/sam3.1`, локально установлен) — доступная
   open-vocabulary опция с `prompt='bow'/'ribbon'`, но точность не
   гарантирована; сравнить `mask`/`bbox` и `padding_px` на `multi_sam`.
2. **Внешние Civitai-кандидаты** (99coins — Ribbons среди головных
   аксессуаров, ZIP/ADetailer; leopard9 — `ribbon_accessory`, alpha) —
   требуют ручного извлечения, проверки совместимости и соблюдения кастомных
   условий Civitai.
3. **Zero-shot Grounding DINO / OWLv2** — Apache-2.0, но не интегрированы в
   WDV3.
4. **Fashionpedia** — классы bow/ribbon есть, но веса не опубликованы.

Ни одна из находок не скачивается и не устанавливается автоматически;
`search_catalog` возвращает `missing_capabilities[].auto_install=false` и
предупреждает, что отсутствующая модель блокирует исполнение без молчаливой
замены.

## Семантика поиска

Для цели `bow`/`ribbon`/`банты`/`ленты` поиск показывает:

- примеры: все пять (маршруты `yolo_examples` — `pipeline_yolo`,
  `multi_yolo`, `evidence`; `sam_examples` — `multi_sam`;
  `crop_change_examples` — `pipeline_yolo`, `multi_yolo`, `multi_sam`,
  `evidence`; `filter_examples` — `evidence`, `tag_rule_preset`);
- карточки-модели: `civitai-head-accessories-99coins`,
  `civitai-jewelry-detector-leopard9`, `sam3.1-unsloth`,
  `sam3.1-facebook`, `grounding-dino-base`, `owlv2-base-patch16-ensemble`,
  `fashionpedia-yolo8-recipe` с их локальными статусами;
- исследовательскую заметку с источниками и пробел
  `specialized_anime_bow_ribbon_yolo`.

Штатные карточки WD и YOLO (face/person/animeface) не попадают в выдачу по
`bow`, потому что не содержат таких классов; упоминание `bow` в их
ограничениях не считается совпадением.

## Тесты и проверка

Тесты: `python -m unittest audit.test_optimizer_catalog` (24 теста).

Покрытие:

- полнота метаданных и закреплённых sha256 всех пяти примеров; разбор
  связей, веток, параметров (`WDV3YOLODetector`, `WDV3SAMSource`,
  `WDV3ApplyFilters`, `WDV3CustomTagRule` и др.);
- поиск по `bow`, `ribbon`, `ленты`, `filters`, `padding`, `preset`,
  `person`, `sam`; наличие YOLO/SAM/вырезки/фильтров, внешних карточек,
  исследовательской заметки и пробела возможностей;
- неизменность исходных `examples/comfyui_wdv3_*.json` после всех операций,
  `HashMismatchError` при подмене закреплённого хеша и диагностика
  `example_hash_mismatch` для изменённой копии;
- блокировка при отсутствующей модели (`person_yolov8m-seg.pt`) без
  молчаливой замены, при неизвестной ноде, неподдерживаемой версии/схеме,
  неверном типе/висящей связи, дублирующемся имени источника, неполной
  установке SAM, отсутствующем пресете и проваленной проверке; входной граф
  не мутируется;
- статусы `discovered`/`incomplete`/`installed`/`verified` на синтетических
  полной и неполной установках (WD, YOLO, SAM с альтернативным токенизатором),
  манифест проверки из словаря и файла, неизвестные поля (`unknowns`),
  возврат копий карточек;
- совместная проверка корня проекта и переданного `comfyui_root` с раскладкой
  `models/wdv3/yolo/person_yolov8m-seg.pt`: карточка и
  `diagnose_compatibility` находят файл, `resolve_roots` объединяет корни без
  дублей, а неподдерживаемая раскладка не угадывается и остаётся
  `discovered`;
- модуль импортирует только stdlib и не содержит сетевых/тяжёлых
  зависимостей.

Тесты не требуют сети и не скачивают веса; для диагностики примеров
используются временные синтетические корни установки, а реальные локальные
файлы только читаются.
