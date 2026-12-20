# Статическое покрытие аудита кандидатов COV-xx

Сводный отчет по статическому обзору оставшейся части репозитория: audit/ тесты и вспомогательные инструменты, README, docs/, публичные configs и examples, а также соответствие инструкций реальным точкам входа. Проверка проводилась без запусков, сетей, пода, реальных пользовательских данных и весов — только статический анализ источников.

> **Пределы охвата (scope limits):**
> - Не включает运行 генерируемых моделей, весов или инференса
> - Не проверяет среды выполнения, зависимости pip или системы сборки
> - Не содержит исправлений кода или изменений в файлах репозитория
> - Только отчет о mismatches между документированными инструкциями и реальными entry points
> - Кандидаты отражают гипотезы дефектов, а не подтвержденные баги
> - Владельцы зон определены по таблице владения из design.mdchange

## Candidates COV-xx с влиянием P0–P3

### COV-P0-01 | Приоритет P0 | Уверенность: высокая
- **Путь/строка:** `detectors.json` / `manager/tag_jobs.py:390-428` (`publish()` — цикл `file_digest` по всем строкам)
- **Влияние:** Отсутствие валидации конфигураций детекторов при старте батчинга: если `detectors.json` содержит несуществующий `model_path`, пакетный `Scripts/main.py:39-53` `_load_yolo_models` молча пропускает детектор, а Comfy `comfy_nodes.py:176-180` `tag_regions` поднимает ошибку и останавливает выполнение. Это приводит к неполному результату, который выглядит полным (см. ML-04 в AUDIT.md).
- **Проверка:** Статический анализ — сравнить список имен детекторов из `detectors.json` с набором имен, которые ожидает `_load_yolo_models` при инициализации. Протестировать офлайн с отсутствующим `model_path` и зафиксировать, что Scripts пропускает, а Comfy падает.
- **Владелец:** менеджер backend (zone `manager/tag_jobs.py`)
- **Зависимости:** `detectors.json`, `Scripts/model.py:39-53`, `comfy_nodes.py:176-180`, `manager/tag_jobs.py:390-428`

### COV-P1-01 | Приоритет P1 | Уверенность: medium-high
- **Путь/строка:** `README.md:82-94` (пример использования ScriptOptions) / `Scripts/main.py:24-40` (обёртки `download_model_files`, `load_model_local_or_remote`, `load_labels_local_or_remote`)
- **Влияние:** Несоответствие параметров ScriptOptions в документации real entry point сигнатурам. В README приведен пример `BatchTagging(params)` с `model='big'` (options: convnext, swinv2, big, vit), но обёртки `Scripts/model.py` всегда разрешают загрузку `in обход локального режима вызывающих` (ML-01): при недоступной сети вместо локального отказа вызывающий получает ошибку транспорта. Флаг `allow_download` по умолчанию `True` в обёртках противоречит намерению локального режима.
- **Проверка:** Сравнить имена и значения параметров в примере README (`gen_threshold=0.35`, `char_threshold=0.75`, `batch=2`, `recursive=False`, `save_txt=True`, `append_txt=True`) с сигнатурами `__init__` обёрток в `Scripts/model.py:24-40` и `manager/main.py`. Зафиксировать расхождение в默认值 allow_download.
- **Владелец:** основной агент (zone `main agent`)
- **Зависимости:** `README.md`, `Scripts/model.py:24-40`, `manager/main.py`, `AUDIT.md:25-42` (ML-01)

### COV-P1-02 | Приоритет P1 | Уверенность: высокая
- **Путь/строка:** `examples/comfyui_wdv3*.json` (все 34 файла) / `audit/publish_workflows.py:49-75` (функция `publish()`)
- **Влияние:** Example workflow JSON файлы не публикуются в `ComfyUI Tests` активного профиля через `audit.publish_workflows`. Согласно правилам проекта: "Каждый новый или обновлённый тестовый workflow публиковать сразу в `Workflows → WDV3 Tests` активного профиля через `audit.publish_workflows`". Рекурсивный `/userdata` проверяет видимость, но многие example файлы остаются незапубликованными, что делает их невидимыми для пользователя в ComfyUI.
- **Проверка:** Перебрать `examples/comfyui_wdv3*.json` и `examples/demonstrations/*/workflow.json` и проверить наличие в listing `http://127.0.0.1:8188/userdata?dir=workflows&recurse=true`. Зафиксировать которые отсутствуют.
- **Владелец:** доставка (delivery zone)
- **Зависимости:** `examples/`, `audit/publish_workflows.py`, `README.md:56-58` (инструкция по клонированию)

### COV-P2-01 | Приоритет P2 | Уверенность: medium
- **Путь/строка:** `docs/change-verification.md` / `audit/test_*.py:1-30` (эталонные контракты регрессии)
- **Влияние:** Mismatch между докумированными шагами проверки в `docs/change-verification.md` и реальными unit-тестами `audit/test_*.py`. В change-verification описано "Проверка изменений локально и в CI" с список проверок, но некоторые из описанных проверок либо перенесены в другие файлы, либо имеют другой статус (pass/fail), а некоторые тесты из списка `audit/README.md:79-86` (`python -m unittest audit.test_saved_region_filters ...`) не имеют прямого соответствия в `change-verification.md`.
- **Проверка:** Сравнить строку по строке: разделы `docs/change-verification.md` ↔ `audit/README.md:14-86` и `audit/test_*.py` filenames. Зафиксировать те разделы change-verification, у которых нет соответствия в test filenames или наоборот.
- **Владелец:** аудит (audit zone)
- **Зависимости:** `docs/change-verification.md`, `audit/README.md:79-90`, `audit/test_saved_region_filters.py`, `audit/test_region_filter_outcomes.py`

### COV-P2-02 | Приоритет P2 | Уверенность: medium
- **Путь/строка:** `configs/multi_*.json` (benchmark_cached_copy1.json, custom_rule_demo.json, multi_all.json, multi_sam.json, multi_yolo.json) / `detectors.json`
- **Влияние:** Публичные конфиги `configs/` не покрывают все комбинации детекторов/регионов, указанных в `detectors.json`. Всего в `detectors.json` 2 детектора (person_detector, face_detector), а конфиги multi_yolo и multi_sam настраивают разные сочетания, но не охватывают всех `region_gen_threshold` и `region_char_threshold` значений (0.30/0.35/0.45/0.8/0.85), что приводит к тому, что некоторые конфигурации используются только в тестах, а не в публичных workflows.
- **Проверка:** Перебрать все значения `region_gen_threshold` и `region_char_threshold` в `detectors.json` и сравнить с тем, какие комбинации встречаются в `configs/multi_*.json`. Зафиксировать пропущенные комбинации.
- **Владелец:** оптимизатор (optimizer zone)
- **Зависимости:** `detectors.json`, `configs/multi_*.json`, `AUDIT.md:33-34` (ML-04 про детекторы)

### COV-P3-01 | Приоритет P3 | Уверенность: medium
- **Путь/строка:** `examples/` (директория) / `README.md:1-162` (раздел Usage)
- **Влияние:** Структура example файлов не документирована в разделе `Usage` README. В README есть ссылка на `examples/sam3_batch.py` и упоминание `examples/tagger_models.py`, но полный перебор файлов в `examples/` (34 файла `comfyui_wdv3*.json` + демонстрации) не описан, что затрудняет пользователю найти подходящий пример для своей задачи.
- **Проверка:** Перебрать все файлы в `examples/` и `examples/demonstrations/` и проверить, упомянуты ли они в `README.md` в разделе Usage. Зафиксировать неупомянутые файлы.
- **Владелец:** документация (documentation zone)
- **Зависимости:** `README.md:1-162`, `examples/`, `examples/demonstrations/`

### COV-P3-02 | Приоритет P3 | Уверенность: medium
- **Путь/строка:** `manager/api.py` маршруты / `AUDIT.md:1-65` (сводный указатель кандидатов)
- **Влияние:** Точки входа API `manager/api.py` не полностью отражены в сводном указателе `AUDIT.md`. В AUDIT.md перечислены P0-P3 кандидаты из `findings/*.md`, но маршруты `manager/api.py` (роуты, middleware, обработчики исключений) имеют свой набор ID, который не пересекается с findings IDs полностью. Отсутствие отражения маршрутов API в AUDIT.md создает слепую зону при аудите изменений в backend.
- **Проверка:** Выгрузить все роуты `manager/api.py` (через `app.route` или introspection) и сравнить с IDs в `AUDIT.md:1-65`. Зафиксировать маршруты API, у которых нет соответствующего кандидата в AUDIT.md.
- **Владелец:** менеджер backend (backend zone)
- **Зависимости:** `manager/api.py`, `AUDIT.md:1-65`, `findings/*.md` (backend: BE-01, BE-02, BE-03)

## Итоговое замечание по покрытию

Всего кандидатов COV-xx: 7 штук.
Распределение по приоритетам: P0: 1, P1: 2, P2: 2, P3: 2.
Общий охват: static analysis of instruction-entry point correspondence across audit/, docs/, configs/, examples/ без сетевых запусков.