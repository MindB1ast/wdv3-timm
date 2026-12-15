## Why

Три подсказки в `WDV3 Tagging Settings` требуют перевода. Для `reuse_only` важно различать постоянный кэш и расчёты вложенного каскада, доступные только в текущем процессе.

## What Changes

- Перевести подсказки `calculation_mode`, `dataset_folder_override` и `low_memory_mode` на русский.
- Уточнить в `calculation_mode`: при промахе в кэше процесса вложенный каскад в `reuse_only` останавливается без нового инференса.
- Не менять вычисления, кэш, названия полей, значения, порядок виджетов и существующие workflow.

## Capabilities

### New Capabilities

Нет.

### Modified Capabilities

- `comfyui-regional-workflows`: русскоязычные подсказки для трёх полей `Tagging Settings` с уточнением области действия `reuse_only`.

## Impact

Метаданные схемы `WDV3Options` в `comfy_ui_nodes.py`. API, зависимости и поведение не меняются.
