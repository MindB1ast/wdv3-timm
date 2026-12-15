# Проверка файлового сохранения — 13.12.2026

Локально, Windows, CPU. Проверены [инструкции и демонстрационный граф](../result-files.md).

Итоговый профиль `comfy`: 100 тестов в 16 группах прошли, OpenSpec — `pass`.
Первый запуск прервал `test_region_filter_outcomes` по тайм-ауту 180 с.
Отдельный прогон занял 197,838 с. После увеличения лимита этой группы до 360 с
полный профиль прошёл. Отдельно прошли 6 тестов исполнителя `audit.test_verify_change`.

| Проверка | Результат |
|---|---|
| `audit.test_result_files`, `audit.test_result_catalog`, `audit.test_comfy_export` | 34 теста прошли. Две перекрывающиеся маски проверены по пикселям, теги и родитель по ключам. Перенос пакета, разные подпапки с `one.png`, контроль внешней правки, отказ до замены манифеста, повтор после частичного успеха и повреждённые или отсутствующие ресурсы. |
| Повторный экспорт из `.wdv3` | В отдельном процессе импорт `torch` запрещён. Первая версия `8287930a00…` записана с `error`, `skip` сохранил её, `overwrite` переключил на `dde53873af…`. У лица `hair: 0.7` сменился на пустой набор. Проверено побайтовое совпадение обеих масок с загруженной версией. |
| `audit.test_result_files_ui` | Два теста прошли в установленном ComfyUI. `validate_prompt` и `PromptExecutor` выполняют ветку примера с детерминированным источником. Проверены версия, теги, пиксели масок, обзор, вырезки и сохранение/загрузка пресета. |
| `audit.run_workflow_snapshot_acceptance`, `audit.run_save_txt_acceptance` | Прежний Tag Folder с метаданными редактора и без них, TXT только из tags, отрицательная проверка отсутствующего JSON и компактный экспорт прошли. |
| Регрессии | `test_caption_files`, `test_comfy_evidence`, `test_persistent_evidence`, `test_persistent_runtime`, `test_verify_change` — 39 тестов. Отдельно `test_comfy_processing`, `test_comfy_nodes`, `test_tag_regex`, `test_result_package`, `test_automatic_cache` — 39 тестов. Группы пересекаются с общим профилем. |
| Схемы и связи | `audit.export_connection_catalog` и `node audit/test_connection_catalog.mjs temp/connection-node-defs.json` — 49 нод, 24 типа с источниками и потребителями. `node audit/test_connection_suggestions.mjs` прошёл. В Node.js проверено скрытие и восстановление виджетов без потери значений. |
| OpenSpec | `openspec validate revise-result-saving-and-add-local-database --strict` прошёл. |

Настоящие веса WD/SAM/YOLO не запускались. Исполнитель ComfyUI настоящий,
входы фиксированные; отдельный вызов Tag Image / Regions использовал тестовый
SAM. Отрисовка редактора в браузере не проверялась. Обзор PNG проверен визуально
на синтетическом примере. Ноды БД из задачи 4.2 отложены.
