# Проверка отступов WD — 13.12.2026

[Инструкция и команда запуска](../region-padding.md). Windows, CPU, установленная ComfyUI.

- 107 тестов прошли: `test_region_padding`, `test_sam_regions`, `test_sam_pipeline`,
  `test_tagger_preprocessing`, `test_cascade`, `test_cascade_runtime`, `test_cascade_tags`,
  `test_nested_detectors`, `test_comfy_processing`, `test_automatic_cache`,
  `test_persistent_runtime`, `test_comfy_evidence`, `test_child_subtraction`,
  `test_result_package`, `test_verify_change`.
- ComfyUI: `test_comfy_nodes` (6), `test_child_subtraction_ui` (1 старый граф),
  `test_padding_ui` (2 новых графа). `run_cascade_acceptance` проверил сохранение
  и загрузку настроек, `run_preflight_acceptance` — 49 схем и 31 неверную конфигурацию.
  Проверены восстановление виджетов, каталог портов, синтаксис Viewer и HTML-отчёта.
- `PromptExecutor` выполнил оба графа на красном кадре 300×200 с фиксированными
  детекциями и подменой WD. YOLO: окно `[0,30,240,170]`, без синего поля.
  SAM: 360×240, синие поля и фон вне расширенной маски; исходная маска совпала
  с эталоном. PNG Inspect и Export Report после декодирования совпали побайтово
  с RGB на входе `score_batch`. Проверено сообщение при отсутствии пикселей.
- Проверены три изображения в двух батчах Tag Folder, дробный bbox, дочерний поиск
  в исходном bbox, отказ `reuse_only` при отсутствии новых оценок WD и повторное
  использование геометрии. Для legacy clip хеш сравнивался с результатом из HEAD.
- Публикация: `WDV3 Tests/03 YOLO Padding.json` и `WDV3 Tests/04 SAM Padding.json`.
  Оба пути найдены в рекурсивном `/userdata`, скачанные файлы совпали с примерами.
  Строгая проверка `openspec validate add-configurable-region-padding --strict` прошла.

Реальные веса и отрисовка в браузере не проверялись. Сервер Desktop на момент
публикации обслуживал прежнюю схему: перед запуском графов нужен перезапуск.
