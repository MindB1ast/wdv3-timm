# Приёмка `add-wd-ensemble-and-model-scheduling` — 14.12.2026

## ComfyUI

`audit.publish_workflows` опубликовал `WDV3 Tests/09 WD Ensemble.json` в профиле
`default` установленной ComfyUI. Проверены рекурсивный `/userdata` и файл графа.
Для HTTP использован временный запуск на 8199 с тем же каталогом пользователя.
`/prompt` принял граф без ошибок, `/history` вернул `success` для
`1adb95cb-1e74-4539-9e11-1af76aff76d4`. Три Inspect вернули ожидаемые значения:
max — hat 0,875 и smile 0,75; среднее — hat 0,5625 и smile 0,4375;
selected B — hat 0,875. Сравнение оценок в тесте с точностью 6 десятичных
знаков, наборов тегов — точное. [Команда и подключение](../wd-ensemble.md).

- `audit.run_preflight_acceptance`: 59 схем, 39 недопустимых конфигураций.
- `test_ensemble_ui`: 3 теста через Python ComfyUI, включая PromptExecutor,
  проверку рейтинга, Save/Load и `reuse_only` с запретом вызова scorer.
  Ветки parallel и auto сформировали параллельную группу, sequential — две
  последовательные. При загрузке пресета исправлена нестабильная идентичность
  тестового transform. Для проверки переноса используются фиксированные модели.
- `test_comfy_nodes` — 6, `test_custom_rules_ui` — 4, `test_workflow_snapshot` — 5.
  Каталог портов совпал с API: 59 нод, 28 типов. Подсказки подключений прошли.
- 80 тестов проектной `.venv`: `audit.test_ensemble`, `test_automatic_cache`,
  `test_comfy_evidence`, `test_cascade_runtime`, `test_nested_detectors`,
  `test_cascade_tags`, `test_region_padding`, `test_comfy_processing`,
  `test_artifact_store`, `test_result_package`. Включают отмену и имитацию
  OOM с повтором батча 2 как 1+1. SAM проверен с тестовым worker, батчи 2+1;
  разные checkpoint проверены на подменённом адаптере детекции.

## Измерения на CPU

Один кадр `TestTagPic/tag_managing1.png`, без детекторов, локальные
`SmilingWolf/wd-eva02-large-tagger-v3` и `SmilingWolf/wd-vit-tagger-v3`.
Время от начала сбора до завершения фильтрации, без начальной подготовки
метаданных моделей. По 8106 исходных оценок general на участника.

| Запуск | Время | Загрузки WD | Прошли порог general |
|---|---:|---:|---:|
| sequential, refresh, max | 22,89 с | 2 | 16 |
| reuse_only, weighted_mean | 3,60 с | 0 | 15 |

После каждого запуска обе ссылки `_network` пусты. Пик рабочего набора
процесса Windows (`peak_wset`) — 2417 МиБ за весь эксперимент. Это один
замер разных операций, не измерение ускорения параллельного инференса.

Отдельно на том же кадре реальный `person_yolov8s-seg.pt` и два тестовых
WD дали одинаковые региональные записи, происхождение и caption `hat, smile`
в sequential и parallel. Bbox `[3, 4, 470, 464]`. При повторе auto/reuse_only
получено пять попаданий: детекция и по две оценки кадра и региона.

Дополнительная проверка `Tag Image / Regions` на CPU со всеми тремя реальными
моделями вместе: YOLO `person_yolov8s-seg.pt`, EVA02 Large и ViT последовательно.
После сериализации и загрузки настроек ансамбля через JSON вызовы детекции
и WD были запрещены. `reuse_only` дал пять попаданий. Совпали caption,
общий набор (18 general), все записи регионов и полного кадра. Обе сети
освобождены, пик рабочего набора процесса — 2571 МиБ.

Реальные SAM-веса, совместная работа двух больших WD в parallel, GPU и
пиковая VRAM в этом change не измерялись.

`openspec validate add-wd-ensemble-and-model-scheduling --strict` — PASS.
