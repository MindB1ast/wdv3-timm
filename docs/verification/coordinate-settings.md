# Приёмка `add-region-coordinate-export`

`audit.publish_workflows` опубликовал `WDV3 Tests/10 Coordinate Settings.json`
в профиле `default` установленной ComfyUI. Проверены рекурсивный `/userdata`
и совпадение SHA-256 с `examples/comfyui_wdv3_coordinate_settings.json`.

Во временном запуске ComfyUI на 8199 граф из `/userdata` загружен через
`app.loadGraphData`, сериализован через `graphToPrompt` и отправлен в `/prompt`
с тестовой папкой `temp/coordinate-check`. `/history`:
`703f472a-d25a-4a0f-97f6-8279dc3ade76` — success. В полученном файле проверены
три массива `face #1` и сформированная строка из [инструкции](../coordinate-settings.md).
В браузере также проверена смена пресета на MOSS Layout: порядок `y1,x1,y2,x2`,
пиксели, центр и `outward`. Итоговые значения передаются в API.

- 102 теста проектного Python: `audit.test_coordinates`, `test_result_package`,
  `test_result_files`, `test_comfy_export`, `test_result_catalog`, `test_cascade_tags`,
  `test_nested_detectors`, `test_region_padding`, `test_cascade_runtime`,
  `test_automatic_cache`, `test_comfy_evidence`, `test_comfy_processing`.
  Проверены 72 перестановки, 9 якорей, EXIF, фильтр глубины, отдельная вырезка,
  MOSS, точное пересохранение после округления и ссылки на маски и preview.
- В Python установки ComfyUI: `test_coordinates_ui` — 3 теста и
  `test_result_files_ui` — 2. Проверены граф, Save/Load Pipeline Config,
  Save Result, Tag Folder и прежний граф сохранения. Для YOLO с правой
  границей 8,5 подтверждены фактическая граница Pillow 8 и граница пакета 9.
- `audit.run_preflight_acceptance`: 60 схем и 42 недопустимые конфигурации.
  `audit/test_connection_catalog.mjs` и `audit/test_connection_suggestions.mjs`:
  29 типов портов, совпадение с `/object_info` и рекомендации подключений.
- `openspec validate add-region-coordinate-export --strict` — PASS.

Повторить целевые проверки из корня проекта, где `$c` — папка ComfyUI:

```powershell
.venv/Scripts/python.exe -B -m unittest audit.test_coordinates
& "$c\.venv\Scripts\python.exe" -B -m audit.verify_change --worker test_coordinates_ui temp/coordinates-ui.json $c
```
