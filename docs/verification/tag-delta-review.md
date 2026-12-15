# Приёмка `add-tag-delta-review`

## Данные и решения

`.venv/Scripts/python.exe -B -m audit.run_tag_review_acceptance` — PASS.
На временной копии `Test_Yolo_WD` проверены хеши изображений, соответствие
положительных TXT архивному `truth`, 108 кадров, четыре TXT без изображения.
Повторная оценка с новой версией и возврат к исходной выполнены при запрете
импорта torch, timm, ultralytics и transformers. Отдельно проверены два
экспортированных пакета без TXT, включая оценку участника для вырезки.

Сравнение `full → regional` архивного опыта, не новый запуск моделей:

| Наблюдение | Количество |
|---|---:|
| Изменившиеся кадры | 64 |
| Восстановленные пары кадр–тег | 372 |
| Потерянные пары | 2 |
| Добавления без подтверждения | 234 |
| Исчезновения без подтверждения | 8 |

Потери: `Normal/test2.png` → `fang_out`, `Wide_shot/Onmd7jR.png` →
`yellow_eyes`. На `Wide_shot` для `hoodie` в браузере видны 10 изменений,
после фильтра «Не проверен» — 7. На тестовой сессии проверены три разных
решения, скачивание, закрытие страницы и загрузка JSON: восстановлены три
события и одна отложенная карточка. Строка с `</script>` показана как текст.
Архив не содержит покадровой трассировки оценок для каждой вырезки.

## ComfyUI

- `audit.publish_workflows` и рекурсивный `/userdata` на 8188 подтвердили
  `WDV3 Tests/11 Tag Delta Review.json`. В отдельном процессе установленной
  ComfyUI на 8199 граф из `/userdata` загружен через `app.loadGraphData`,
  преобразован через `graphToPrompt` и выполнен вместе с обоими Preview Any.
  `/history/a0d1cdcc-4723-4a96-a9f7-7d30155eb968`: success;
  3 изменения `circle` без проверки, одна потеря `square`.
- `audit.run_preflight_acceptance` — 62 схемы, 44 недопустимые конфигурации.
  `audit/test_connection_catalog.mjs` проверен по `/object_info`: 29 типов,
  `audit/test_connection_suggestions.mjs` — PASS.
- В Python установки ComfyUI через `audit.verify_change --worker` прошли
  `test_tag_review_ui` и `test_result_files_ui` (по два теста).
- В проектной среде прошли 62 теста `audit.test_tag_review`, `test_result_package`,
  `test_comfy_export`, `test_result_files`, `test_result_catalog`, `test_coordinates`,
  `test_ensemble`. `git diff --check` и `openspec validate add-tag-delta-review --strict` — PASS.
