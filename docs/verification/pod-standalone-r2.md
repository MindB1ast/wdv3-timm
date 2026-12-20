# Pod standalone R2 — проверка на Windows

`add-pod-compute-pipeline`, задачи 1.7 и 3.4. На Windows проверены состав
R2, локальный план доставки и импорт из готового пакета. Целевая среда
поставки — Linux x86_64, CPython 3.11, CUDA 12.6. [R1](pod-standalone-r1.md)
сохранён как отдельный неизменяемый снимок.

## Состав и внешние SHA-256

База сборки — `HEAD` `aea04d8f93cc22fbd7eb1455020b01f3439459d6`
с неопубликованными изменениями. Одного checkout этого коммита недостаточно
для воспроизведения сборки. Точный состав и SHA-256 исходников поставки
определяет только манифест R2 `standalone.json` с указанным ниже внешним пином.

| Объект | Результат | SHA-256 |
| --- | --- | --- |
| `%TEMP%/opencode/wdv3-standalone-cu126-r2/standalone.json` | 83 исходных файла, 72 колеса из `wdv3-standalone-cu126-r1/wheels` | `a7f482823586c53e3733e89f50035abfc1fd717b2b7dc0e07acf20a1944aaa06` |
| `%TEMP%/opencode/wdv3-tenant-check-r2/check.sha256` | `build` и `verify` прошли | `b7e1aa62d4d3fd70d38b12ec1988ce72051337f510bf01b49ea3e784240ed141` |
| `models.json` | Прежний комплект моделей R1 | `38625c8adaec3c7181f553a3512ce9b408d18bbcf28ab06d00b35af72fa63edf` |
| Манифест `delivery.plan` | 172 файла, `wire_bytes` = 3 826 832 316 байт | `e5cc65f7cfba1502b92c3c7dc4a44ca79012373d816760bd6322aca464004de4` |

В R2 добавлены `wdv3_server/cuda_preview.py`, `report_preview.py` и
`report_preview_route.py`. Для кода и проверяющего комплекта нужны свои
пины R2. При изменении состава или содержимого требуется новый снимок
и повторная проверка.

## Результаты

Минимумы доступной RAM во всех трёх прогонах зафиксировал локальный
монитор `%TEMP%/opencode/wdv3_52_lowmem.py`. Через него интерпретатор
`.venv-manager` запускал `unittest`.

| Проверка | Прошло | Время | Минимум доступной RAM |
| --- | ---: | ---: | ---: |
| `audit.test_pod_tenant_delivery.ReleasePlanTests`, внешние пины | 1/1 | 4,852 с | 1350 МиБ |
| `audit.test_pod_release_imports`, готовый R2 | 1/1 | 4,870 с | 1344 МиБ |
| `wdv3_server.test_cuda_preview` + `audit.test_pod_cuda_wire_chain`, синтетические данные в checkout | 11/11 | 9,204 с | 1234 МиБ |

Изолированный дочерний Python на Windows импортировал `standalone`,
`tenant_series`, `cuda_preview`, `report_preview` и `report_preview_route`
из проверенного `app` R2 без checkout и внешнего `PYTHONPATH`. FastAPI
взят из интерпретатора `.venv-manager`. Тест сверил происхождение модулей
и не обнаружил загрузки модельных библиотек или открытия файлов весов.

`uv pip install --dry-run` с параметрами R1 разрешил все 72 пакета для
CPython 3.11.14 (`x86_64-manylinux_2_28`).

## Команды воспроизведения (PowerShell)

Из корня соответствующего checkout. Заранее задать `$env:MODELS_DIR` —
каталог прежнего комплекта с `models.json`. Пины передавать извне,
не вычислять их из проверяемых файлов.

```powershell
$py = '.\.venv-manager\Scripts\python.exe'
$root = Join-Path $env:TEMP 'opencode'
$env:CODE_DIR = Join-Path $root 'wdv3-standalone-cu126-r2'
$env:CHECK_STAGE = Join-Path $root 'wdv3-tenant-check-r2'
$env:CODE = 'a7f482823586c53e3733e89f50035abfc1fd717b2b7dc0e07acf20a1944aaa06'
$env:CHECK = 'b7e1aa62d4d3fd70d38b12ec1988ce72051337f510bf01b49ea3e784240ed141'
$env:MODELS = '38625c8adaec3c7181f553a3512ce9b408d18bbcf28ab06d00b35af72fa63edf'
$env:WDV3_DELIVERY_SHA256 = 'e5cc65f7cfba1502b92c3c7dc4a44ca79012373d816760bd6322aca464004de4'
```

Только для воспроизведения сборки в **новых** каталогах. Для готового R2
пропустить этот блок.

```powershell
& $py -B -m audit.pod_standalone_bundle assemble --bundle $env:CODE_DIR `
    --wheels "$root\wdv3-standalone-cu126-r1\wheels" --expected-manifest-sha256 $env:CODE
& $py -B -m audit.pod_tenant_check_bundle build $env:CHECK_STAGE
```

Проверка готового комплекта, плана и импортов:

```powershell
& $py -B -m audit.pod_standalone_bundle verify --bundle $env:CODE_DIR --expected-manifest-sha256 $env:CODE
& $py -B -m audit.pod_tenant_check_bundle verify $env:CHECK_STAGE $env:CHECK
& $py -B -m audit.pod_standalone_models verify --bundle $env:MODELS_DIR --expected-manifest-sha256 $env:MODELS
& $py -B -m audit.pod_tenant_delivery plan --standalone $env:CODE_DIR --standalone-sha256 $env:CODE `
    --models $env:MODELS_DIR --models-sha256 $env:MODELS --check $env:CHECK_STAGE --check-sha256 $env:CHECK
$env:WDV3_REAL_DELIVERY = '1'
& $py -B "$env:TEMP/opencode/wdv3_52_lowmem.py" -m unittest -v audit.test_pod_tenant_delivery.ReleasePlanTests
$env:WDV3_RELEASE_DIR = $env:CODE_DIR
$env:WDV3_RELEASE_SHA256 = $env:CODE
& $py -B "$env:TEMP/opencode/wdv3_52_lowmem.py" -m unittest -v audit.test_pod_release_imports
```

Разрешение зависимостей без установки и синтетические тесты из checkout:

```powershell
$fresh = Join-Path $root ([guid]::NewGuid().ToString())
uv pip install --dry-run --python-version 3.11.14 --python-platform x86_64-manylinux_2_28 `
    --no-cache --offline --no-index --no-build --require-hashes --target $fresh `
    --find-links "$env:CODE_DIR\wheels" -r "$env:CODE_DIR\requirements-cuda.lock"
& $py -B "$env:TEMP/opencode/wdv3_52_lowmem.py" -m unittest -v wdv3_server.test_cuda_preview audit.test_pod_cuda_wire_chain
```

## Границы проверки

`wire_bytes` — расчёт плана, фактической передачи на узел не было.
На Linux не проверялись установка, запуск сервера и `health`. Реальный
GPU и CUDA-инференс не использовались. Синтетические проверки из checkout
не подтверждают сквозную production-интеграцию превью в R2, доставку
результата в Manager или сохранение отчёта после Stop.
