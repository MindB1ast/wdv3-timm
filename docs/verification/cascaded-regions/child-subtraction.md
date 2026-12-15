# Проверка `subtract_from_parent` — 13.12.2026

Windows, CPU. [Подключения и пример](../../cascaded-regions.md#как-вычесть-лицо-из-человека).

В `audit.test_child_subtraction` одни и те же оценки двух людей и их лиц
обрабатывались тремя способами. У первого человека остались:

| Режим | Итог `aggregate.general` |
|---|---|
| separate | blue_eyes, open_mouth, shirt |
| merge_to_parent | blue_eyes, open_mouth, shirt, smile |
| subtract_from_parent | shirt |

У лица остались `blue_eyes`, `open_mouth`, `smile`. У второго человека теги
не изменились: у его лица `blue_eyes` получил 0,10 при пороге 0,35.
В истории первого человека `blue_eyes` снят с оценкой 0,80 по свидетельству
его лица с оценкой 0,95. Проверены ключи обеих сторон в Inspect, JSON и экспорте.
Повторная сборка из сохранённого evidence прошла с запретом загрузки WD/YOLO,
сбора evidence и выполнения WD. Команда `python -B -m audit.test_child_subtraction`
создаёт `temp/child-subtraction/comparison.md` и три JSON после успешных тестов.

Проверки:

- 79 тестов прошли: `test_cascade`, `test_cascade_runtime`, `test_cascade_tags`,
  `test_nested_detectors`, `test_child_subtraction`, `test_comfy_evidence`,
  `test_conditional_tags`, `test_folder_postprocessing`, `test_comfy_export`,
  `test_result_package`, `test_saved_region_filters`, `test_verify_change`.
- `audit.test_child_subtraction_ui` — отдельный тест прошёл. Встроенный валидатор
  и PromptExecutor установленного ComfyUI выполнили три ветки из
  `examples/comfyui_wdv3_child_subtraction.json` с фиксированными рамками и
  оценками; проверены выходы всех трёх Viewer.
- `audit.run_cascade_acceptance` — Tag Image / Regions, Tag Folder, Collect Evidence,
  сохранение и загрузка пресета. `audit.run_preflight_acceptance` — 49 схем,
  28 отрицательных конфигураций, старые значения и новый режим.
- Проверены `audit/test_region_rule_defaults.mjs`, `audit/test_connection_catalog.mjs`
  с фактическими портами, синтаксис `web/results.js` и строгая проверка OpenSpec.

Реальные веса и отрисовка редактора в браузере не проверялись. Сохранённый
пользовательский пример `separate` и его TXT не менялись.
