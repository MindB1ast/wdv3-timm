# Офлайн-комплект Python 3.11 / cu126 — задача 1.7

Установка в WSL прошла. **На поде прошёл CUDA smoke, запуск WDV3 не подтверждён.** Автоматического
развёртывания нет. Приложение WDV3 и модели поставляются отдельно.

## Сборка

Для `audit.pod_python_pack` укажите каталог R3 `%TEMP%/opencode/wdv3-standalone-cu126-r3`
в `--release`, локальный [архив CPython 3.11.17](https://releases.astral.sh/github/python-build-standalone/releases/download/20261003/cpython-3.11.17%2B20261003-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz)
в `--runtime` и новый каталог вне R3 в `--output`. Ожидаемые SHA-256:

- `--release-sha256` (`standalone.json`): `51427ef8b4d05a0b380b5f24c0f3e38b207eaae9fc788c6e4cb05743d8f5bb66`.
- `--runtime-sha256` (подтверждён метаданными uv 0.12.23): `aadcba18994cb8f9ee752aceb31d61e04f75b5d900d76fb575c6fbfabadec434`.

Собранный `%USERPROFILE%/.wdv3/python-cu126-r1`: 3 241 222 327 байт,
76 файлов, включая 72 wheel-пакета.

## Установка на Linux x86_64

1. Перенесите комплект в доверенный каталог. **До исполнения** вычислите
   SHA-256 `install.py` системной утилитой `sha256sum` и сравните с
   `c6e6ff7c3e9ed1c8cb7e7b3efa181af0a162d054876dea6c9f1e5ce53b30e9e0`.
   При несовпадении остановитесь.
2. Под непривилегированным пользователем с glibc ≥ 2.28 запустите проверенный
   `install.py` системным Python ≥ 3.10 с флагами `-ISB`. Передайте в
   `--manifest-sha256` значение `9fb61da9a4a731b7e73100ffcb557330dda7ec8c5873de9eb3d7b1c849b56176`,
   в `--output` — новый каталог в своём домашнем каталоге. Предусмотрите место
   для временной копии wheel-пакетов.
3. На NVIDIA при установке добавьте `--cuda-smoke`: проверка умножает матрицы
   на `cuda:0` и сверяет результат. Критерий успеха — `cuda_smoke=passed`.

## Фактическая проверка в WSL Ubuntu

Системный Python 3.14.4, в `/home/nikita/wdv3-cu126-r1/venv` — 3.11.17.
Весь каталог установки занял 6,1 ГиБ. Установка — 132,53 с, минимум доступной
RAM **Windows** — 1079,24 МиБ. Журнал:
`%TEMP%/opencode/wdv3-linux-install-8c40b5ad771447eeb290b9138ee70e7e.log`.

- `pip check` и повторный импорт прошли: torch 2.7.1+cu126, torchvision
  0.22.1+cu126, timm 1.0.19, FastAPI 0.168.1, cv2 4.12.0. `cuda_smoke=unverified`.
- Linux: `audit.test_pod_python_install` — 8/8. При `umask 077` прошёл
  `wdv3_server.test_cuda_service.CudaServiceTest.test_real_factories_lifespan_health_and_wrong_journal`
  (только ASGI).
- Отдельный `StandaloneTest.test_loopback_lifespan_auth_and_eof` остановлен
  до запуска: в WSL с 896 МиБ памяти `LowRamMonitor` зафиксировал
  365 912 064 байта доступной RAM при минимуме 805 306 368. Loopback не проверен.

## Аренда gen28 (`xaf238z1`) и подготовка R4 — задачи 1.7/4.2

Передано 168 файлов (3 857 515 829 байт) за 1302,453 с. Сторож восстановился
после сбоя на этапе `permissions`. CUDA smoke прошёл, но до запуска WDV3
проверка `cgroup_available` завершилась ошибкой. Точная причина не записана.
Под уничтожен, итог — 1223 коп.

Для R4 обновлено только приложение. SHA-256 `standalone.json` закреплён
в `audit.pod_model_pack`: `5654ee49f8247fbe1bce021ecbc170c6f474555020b4caed865d1f9ceb37b091`.
Локальная проверка с прежними комплектами Python и моделей (PowerShell):

```powershell
python -m audit.pod_python_live --check-only `
  --pack "$env:USERPROFILE/.wdv3/python-cu126-r1" `
  --manifest-sha256 9fb61da9a4a731b7e73100ffcb557330dda7ec8c5873de9eb3d7b1c849b56176 `
  --install-sha256 c6e6ff7c3e9ed1c8cb7e7b3efa181af0a162d054876dea6c9f1e5ce53b30e9e0 `
  --release "$env:TEMP/opencode/wdv3-standalone-cu126-r4" `
  --models "$env:TEMP/opencode/wdv3-models-38625c8a"
```

При удалённом запуске перед отправкой файлов клиент ждёт ACK `WDV3-RAM-OK-v1`.
Приёмник сверяет пути из `/proc/self/cgroup` и `/proc/self/mountinfo`, проверяет
PID в `cgroup.procs` и учитывает лимиты группы и видимых предков до точки
монтирования. Для ACK нужно не менее **2,75 ГиБ** доступной RAM с учётом
`MemAvailable` и остатка каждого конечного лимита. При нехватке — `memory_low`,
при непрозрачной иерархии или отсутствии видимого конечного лимита — `memory_unknown`.
В `memory.error` возвращается код причины (например, `denied`, `invalid`,
`unbounded`) без путей и текста исключений. `--check-only` не подтверждает
совместимость R4 с реальным подом.

## Отдельная проверка cgroup в WSL Ubuntu на этом ноутбуке (896 МиБ)

`python3 -B -m unittest -v wdv3_server.test_cgroup audit.test_pod_python_receiver`:
22 теста прошли, `test_model_stream` пропущен — объём доступной памяти
не подтверждён.

При запуске через `systemd-run -p MemoryMax=384M -p User=65534 -p Group=65534`
вызов `cgroup_available(8<<30)` от UID 65534 вернул **391 335 936 байт**.
GPU в этой проверке не использовался. Временный `.wslconfig` удалён, WSL остановлена.
