# Pod standalone R3 — проверка на Windows

`add-pod-compute-pipeline`, задачи 1.7 и 3.4. На Windows проверены сборка
R3, локальный план доставки и импорт из готового пакета. Точный состав
и SHA-256 исходников определяет `standalone.json` R3 с внешним пином.

Два отдельных изменения относительно [R2](pod-standalone-r2.md):

- Полосная обработка подходящих JPEG применяется только на этапе `prepare`.
  `report_preview.py` не передаёт `prepare=True` и не использует этот режим.
- Доставка превью в Docker lifecycle включается только по явному запросу
  (opt-in).

## Состав и внешние SHA-256

| Объект | Результат | SHA-256 |
| --- | --- | --- |
| `%TEMP%/opencode/wdv3-standalone-cu126-r3/standalone.json` | 83 исходных файла, 72 колеса из `wdv3-standalone-cu126-r1/wheels` | `51427ef8b4d05a0b380b5f24c0f3e38b207eaae9fc788c6e4cb05743d8f5bb66` |
| `%TEMP%/opencode/wdv3-tenant-check-r3/check.sha256` | Проверяющий комплект идентичен R2 | `b7e1aa62d4d3fd70d38b12ec1988ce72051337f510bf01b49ea3e784240ed141` |
| `models.json` | Комплект моделей идентичен R2 | `38625c8adaec3c7181f553a3512ce9b408d18bbcf28ab06d00b35af72fa63edf` |
| Манифест `delivery.plan` | 172 файла, `wire_bytes` = 3 826 841 217 байт | `b73e54d80eda478419c2d2ff0957e29634ff43dc058300bb21e8aed74c3bd5ff` |

## Результаты

Минимумы доступной RAM зафиксировал локальный монитор
`%TEMP%/opencode/wdv3_52_lowmem.py`. Оба теста запущены вместе одним
вызовом `unittest` через интерпретатор `.venv-manager`. Время и минимум
памяти в последней строке относятся ко всему прогону.

| Проверка | Результат | Время | Минимум доступной RAM |
| --- | --- | ---: | ---: |
| `audit.pod_standalone_bundle assemble` | Пакет R3 собран | — | 1312 МиБ |
| `audit.pod_tenant_delivery plan` | План рассчитан | — | 1473 МиБ |
| `audit.test_pod_tenant_delivery.ReleasePlanTests` + `audit.test_pod_release_imports` | 2/2 | 9,524 с | 1557 МиБ |

`ReleasePlanTests` сверил план с внешними пинами. После проверки пакета
по пину R3 изолированный дочерний Python импортировал `standalone`,
`tenant_series`, `cuda_preview`, `report_preview` и `report_preview_route`
из `app` релиза без checkout и внешнего `PYTHONPATH`. FastAPI предоставил
интерпретатор `.venv-manager`.

## Офлайн-прогноз `version_pin` V2

Для R3, CUDA и `animetimm/caformer_b36.dbv4-full` операторский CLI
`audit.pod_tenant_version` рассчитал два ожидаемых `versions_sha256`.
Схема — `pod-inference-jsonl-v2`, плановый workspace в байтах:
`ram=1073741824`, `vram=2147483648`.

| Режим | Ожидаемый `version_pin` (SHA-256) |
| --- | --- |
| Full | `9d42cfa52c34d32c55b9af9c31869d669453c0530b375554f309107760c8779f` |
| Full+Person+Face | `c867a397e52cfe5318e2480bd96f173a4faf2ec94298520fb9e79272a6d6319d` |

Источник: `%TEMP%/opencode/wdv3-version-r3-414781ba0ba94b7bac4b84c060166252.log`.
Минимум доступной RAM по выборкам при расчёте CLI — 1348 МиБ.
После исправлений последний прогон `unittest -fv audit.test_pod_tenant_version`
с `WDV3_REAL_TENANT_VERSION=1` прошёл **6/6 за 19,657 с**, минимум
доступной RAM — **1497 МиБ**. На закреплённых пакетах R3 тест воспроизвёл
оба значения из лога. На синтетической поставке проверены совпадение
со штатным `version_pin` для обоих режимов и отказ при дрейфе исходников
или подмене `METADATA` даже с пересчитанными хешами.

**Границы прогноза.** Расчёт проверяет поставки по независимым пинам
`standalone.json` и `models.json` и предполагает чистую установку по lock R3.
Версии четырёх движков сверены с `METADATA` колёс; для отсутствующего
в lock `transformers` принято `None`. При смене workspace нужен новый расчёт.
Значения workspace не измеряют потребление памяти. CLI не исполняет код
из пакета, не импортирует `torch` и не подключается к узлу. Фактический
`version_pin` должен проверить сам сервер. Прогноз не подтверждает
установку, доступность CUDA или успешный инференс на tenant.

## Смета приложения для двух слотов tenant

Результат `audit.test_pod_restart_budget`: 12/12 за 0,026 с, минимум
доступной RAM — 1395 МиБ. Расчётный тест R3 использует `wire_bytes`
из сохранённого снимка `delivery.plan` и не проверяет поставку повторно.

Две отдельные порции `tag`, каждая с JPEG до 32 МиБ и архивом до 8 МиБ.
Для обеих действует значение `Portion.input_retries=0` по умолчанию:
одна попытка передачи входа без повторов. В расчёт установки входят
аттестация, bootstrap до 4 МиБ, доставка с кодом приёмника, установка
и журналы двух слотов (4 194 480 байт). **Допущение сметы:** по 64 КиБ
на запрос `exec` для каждого из трёх последних обменов сверх резерва
`exchange`.

| Статья R3 | Смета, байт | Лимит, байт | Остаток, байт |
| --- | ---: | ---: | ---: |
| Установка, к узлу | 3 836 323 634 | 4 500 000 000 | 663 676 366 |
| Вся серия, к узлу | 4 572 962 048 | 7 000 000 000 | 2 427 037 952 |
| Вся серия, от узла | 96 223 319 | 100 000 000 | 3 776 681 |

Доставка R3 больше R2 на 8 901 байт. Смета серии в обоих случаях
включает весь лимит установки. В обратном направлении на подготовку
заложены 802 819 байт и ещё 16 МиБ, из которых на ответы трёх обменов
приходится 393 219 байт.

**TCP ACK и допуск.** Объём обратных TCP ACK при загрузке на узел и их
учёт провайдером неизвестны. Смета приложения не доказывает, что остатка
3 776 681 байт хватит на тарифицируемый обратный трафик. Допуска к
платному запуску нет.

## Команды воспроизведения (PowerShell)

Из корня проекта. Заранее задать `$env:MODELS_DIR` — каталог прежнего
комплекта с `models.json`. Использовать независимые пины из квитанции.

```powershell
$py = '.\.venv-manager\Scripts\python.exe'
$root = Join-Path $env:TEMP 'opencode'
$monitor = Join-Path $root 'wdv3_52_lowmem.py'
$env:CODE_DIR = Join-Path $root 'wdv3-standalone-cu126-r3'
$env:CHECK_STAGE = Join-Path $root 'wdv3-tenant-check-r3'
$env:CODE = '51427ef8b4d05a0b380b5f24c0f3e38b207eaae9fc788c6e4cb05743d8f5bb66'
$env:CHECK = 'b7e1aa62d4d3fd70d38b12ec1988ce72051337f510bf01b49ea3e784240ed141'
$env:MODELS = '38625c8adaec3c7181f553a3512ce9b408d18bbcf28ab06d00b35af72fa63edf'
$env:WDV3_DELIVERY_SHA256 = 'b73e54d80eda478419c2d2ff0957e29634ff43dc058300bb21e8aed74c3bd5ff'
```

Для повторной сборки нужны исходники R3 и новые каталоги назначения.
Для готового комплекта пропустить этот блок.

```powershell
& $py -B $monitor -m audit.pod_standalone_bundle assemble --bundle $env:CODE_DIR `
    --wheels "$root\wdv3-standalone-cu126-r1\wheels" --expected-manifest-sha256 $env:CODE
& $py -B -m audit.pod_tenant_check_bundle build $env:CHECK_STAGE
& $py -B -m audit.pod_tenant_check_bundle verify $env:CHECK_STAGE $env:CHECK
```

Локальный план и совместный прогон проверок готового R3:

```powershell
& $py -B $monitor -m audit.pod_tenant_delivery plan --standalone $env:CODE_DIR --standalone-sha256 $env:CODE `
    --models $env:MODELS_DIR --models-sha256 $env:MODELS --check $env:CHECK_STAGE --check-sha256 $env:CHECK
$env:WDV3_REAL_DELIVERY = '1'
$env:WDV3_RELEASE_DIR = $env:CODE_DIR
$env:WDV3_RELEASE_SHA256 = $env:CODE
& $py -B $monitor -m unittest -fv audit.test_pod_tenant_delivery.ReleasePlanTests audit.test_pod_release_imports
& $py -B $monitor -m unittest -f audit.test_pod_restart_budget
```

## Границы проверки

`wire_bytes` — расчёт локального плана. Эти результаты не подтверждают
передачу на узел, установку и запуск на Linux, инференс на реальном GPU
или сквозную доставку превью в production через Docker lifecycle.
Результат `uv pip install --dry-run` из R2 на R3 не переносится.
