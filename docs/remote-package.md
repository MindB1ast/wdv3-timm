# Локальная сборка исполнителя

`python -m audit.remote_package ./code-bundle` из корня проекта создаёт новый
каталог в существующем доверенном родителе. `kind=code` — только исходники
для проверки импорта. Список `CODE` фиксирован, читается рабочее дерево,
а не Git. Проверьте сами разрешённые исходники перед отправкой: сборщик
не распознаёт секрет, вручную вставленный в код. Во время сборки дерево
должно быть неподвижным; ссылки, в том числе hardlink и junction, запрещены.

`plan.json` — JSON `wdv3-remote-v1`, ключи отсортированы, ASCII без пробелов
и перевода строки. `files` сопоставляет каждому относительному POSIX-пути
размер `bytes` и SHA-256 в hex; `code/` — корень импорта. `device` и `limits`
задают предварительный профиль (секунды, вызовы, загрузки, вырезки, МиБ).
CLI печатает `plan_sha256` от точных байтов плана, лимиты и `transfer_bytes`
для полной отправки с манифестом без накладных расходов протокола.
Сохраните хеш локально. При доставке сверяйте его и каждый файл, берите
только перечисленные пути. План не даёт разрешения на передачу или расчёт.

## Бесплатный план четырёх кадров

`python -m audit.remote_package ./pilot-bundle --pilot ./local-job.json`
работает без сети и загрузки моделей. Локальный JSON содержит ровно:

- `catalog` — каталог с `catalog.sqlite3`, `split` — ID раздела,
  `snapshot_sha256` — ранее закреплённый `snapshot_digest(search_snapshot(db, split))`;
- `baseline_profile`, `bounds` — объекты из одноимённых файлов локального
  пилота A–F, с `person`, `face` и `animetimm/caformer_b36.dbv4-full`;
- `settings` — объект с `dataset_root`, `wd_models` (ID → каталог),
  `yolo_models` (ключ профиля → файл). Пути относительно рабочего каталога.

Сборщик принимает только проверенные байты `config.json`, `preprocess.json`
и `tagger-source.json` CAFormer по `CONFIG_PINS`. Любое изменение, включая
добавление поля, требует новой проверки и обновления эталона; переписывание
JSON нарушило бы идентичность движка. На выходе `kind=pilot`,
`profiles` A–F, `snapshot_sha256`, `frames` в порядке снимка с непрозрачным
`id` относительно `inputs/`, хешами байтов и RGBA, шириной и высотой.
`models/wd/` содержит ресурсы CAFormer, `models/` — два файла YOLO.
`inputs/` содержит оригиналы с их метаданными, требует отдельного согласия
после самопроверки узла. Перед каждой фазой доставки вызвать локально
`audit.remote_package.verify_before_delivery(directory, plan_sha256, job)`.
Она сверяет текущий `search_snapshot`, разрешённые пути и байты дерева,
входов, моделей и всего пакета. Успех — `True`, ошибка блокирует отправку.
`job` — словарь из `local-job.json`; ни файл, ни словарь не передаются.

### Отключённый SAM и локальные hardlink YOLO

Оставьте исходные `baseline_profile`, `bounds` и все SHA без изменений.
Помимо person/face разрешён только `accessory_sam` с `kind=sam` и явным
`enabled=false` в исходном профиле. `delivery_profiles` строит A–F дважды:
на исходном профиле и без отключённого SAM. Для каждой буквы проверяет
неизменность SAM и побайтовое равенство канонических профилей после удаления
только этого детектора. В поставке ключи локальных путей `person` и `face`
заменяются именами файлов. Локально воспроизводите исходные A–F с исходными
`settings`: исполнитель пропускает отключённые детекторы до выбора ресурсов.

Если у весов несколько жёстких ссылок, используйте локальный помощник
внутри доверенной временной папки `workspace`. `job` — исходный словарь,
`destination` — новый каталог вне временных копий:

```python
from audit.remote_package import build_package, verify_before_delivery
from audit.remote_package_yolo import independent_yolo

with independent_yolo(job, parent=workspace) as prepared:
    summary = build_package(destination, pilot=prepared)
    verify_before_delivery(destination, summary["plan_sha256"], prepared)
```

Для повторной проверки создайте новый контекст из того же `job` и передайте
`prepared` в `verify_before_delivery` с ранее сохранённым SHA плана.
Помощник принимает только два известных имени файлов YOLO и ключи
`person`/`face` либо соответствующие имена файлов. Он отклоняет симлинки
и reparse points во всём пути, сверяет открытый источник с профильным
SHA-256 до и после потокового копирования, проверяет независимость,
единственную ссылку и SHA-256 копии. Временный каталог удаляется и при
исключении. Сам сборщик и проверка доставки по-прежнему запрещают hardlink.
Помощник не входит в поставку.

Регрессия: `python -B -m unittest audit.test_remote_package_resources`.
На синтетических стадиях проверяются ключи моделей и вычислений, результаты
`reuse_only` для A–F, отсутствие вызовов моделей и отказ при подменах.

## Linux

Цель — Linux x86_64, CPython 3.11, CUDA 12.6. Прямые зависимости
закреплены в `code/audit/remote_package_linux.lock` (не транзитивный lock).
В чистом окружении с заранее подготовленными колёсами, включая cu126:

```sh
python -m pip install --no-index --find-links=/opt/wheels -r code/audit/remote_package_linux.lock
HF_HUB_OFFLINE=1 YOLO_OFFLINE=true python -I -B code/audit/remote_package_import.py
```

Для проверки достаточно пакета `kind=code` без репозитория и данных.
Проверка импорта не запускает инференс и не доказывает доступность GPU.

Отдельная CPU-фикстура: чистая Ubuntu x86_64, CPython 3.11, новый venv.
Заменить **только в окружении фикстуры** сборки Torch и torchvision
на `torch==2.7.1+cpu`, `torchvision==0.22.1+cpu`. В каталоге с одним
распакованным пакетом выполнить:

```sh
env -i HOME="$PWD" PATH=/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 "$VIRTUAL_ENV/bin/python" -I -B code/audit/remote_package_import.py --cpu-fixture
```

Скрипт сверяет версии, расположение модулей и backend. Из исходного дерева
тот же сценарий с новой сборкой запускается через
`WDV3_CPU_IMPORT=1 python -m unittest audit.test_remote_package.CodePackageTest.test_isolated_linux_import`.
CPU-фикстура не проходит производственную проверку CUDA.

Проверено в Ubuntu WSL, CPython 3.11.17. Минимальный набор для импорта
в новом venv с локально проверенными колёсами (`--no-index --no-deps`):
прямые зависимости из lock с указанной заменой CPU и дополнительно
`opencv-python-headless==4.12.0.88`, `filelock==3.19.1`,
`typing-extensions==4.15.0`, `sympy==1.14.0`, `networkx==3.5`, `jinja2==3.1.6`,
`fsspec==2025.9.0`, `mpmath==1.3.0`, `markupsafe==3.0.2`,
`python-dateutil==2.9.0.post0`, `pytz==2025.2`, `six==1.17.0`,
`docstring-parser==0.17.0`, `charset-normalizer==3.4.3`, `idna==3.10`,
`urllib3==2.5.0`, `certifi==2025.8.3`, `packaging==25.0`, `pyyaml==6.0.2`,
`tqdm==4.67.1`. Это набор для импорта, не для выполнения YOLO.
