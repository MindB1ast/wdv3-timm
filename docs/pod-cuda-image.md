# CUDA-образ для tag/search (1.2.1/2.4): изолированный build-контекст

Отдельный от CPU-стенда (`wdv3_server/Dockerfile`, `audit/pod_container.py`)
контекст собирается `audit.pod_cuda_image`: staging → публикация только
при полной проверке, Docker при этом не вызывается. В образе — только
явный allowlist из корня проекта с сохранением пакетных путей: модули
сервера `wdv3_server` (инференс-путь и обязательный CLI-модуль
`cuda_service.py`), `Scripts/*` по ранее проверенному списку
`audit.remote_package` (включая файлы `version_pin`/`observed_versions`:
`optimizer_executor`, `optimizer_versions`, `workflow_api`,
`artifact_store`, `optimizer_contract`/`planner` через manager-минимум),
корневые `comfy_*.py` бэкенда (`_runtime`/`runtime_module()` коренит
динамический пакет в корне приложения, поэтому пути обязаны совпадать) и
ровно три файла `manager/optimizer_{contract,planner,evaluation}.py`.
Сервер Manager (`manager/api.py`, каталоги, grants), секреты, личные
данные, веса моделей и `selected_tags.csv` в контекст не попадают и
верификатором отклоняются; CPU-only `simulation`/`bench` и тесты
исключены сознательно (`replay`/`replay_projection` входят ради
reuse-пути 3.3 поверх `archive_semantics`).

Точка входа образа без аргументов ждёт сигнала остановки, не запуская API.
Явные аргументы передаются без оболочки в `python -m wdv3_server.cuda_service`.
Рецепт один: **CPython 3.11 + CUDA 12.6** на базе
`python:3.11-slim`. Все RUN-шаги сборки закрыты от сети
(`--network=none` в каждом RUN, включая smoke): digest базы зашит прямо
в `FROM` Dockerfile (дословно тот же, что в `audit/pod_cuda_linux.lock`
`base` — `python:3.11-slim@sha256:…`, свободного build-arg нет), колёса
и native-библиотеки в образ не копируются, а bind-монтируются из
внешних каталогов (`--mount=type=bind,from=wheels` / `from=debs`) и
проверяются по хешам до установки. Важная граница: BuildKit
`--network=none` действует только внутри RUN и **не блокирует запросы
к registry вне RUN** (pull базового образа и резолюция named build
contexts происходят вне RUN-шагов), поэтому точный digest базы должен
уже лежать в локальном кэше хоста (`docker pull` нужного digest —
отдельный онлайн-шаг до сборки); закрытость относится к содержимому
образуемых слоёв, а не к pull.

Native libs устанавливаются **полным проверенным составом из
`SHA256SUMS`** (прямые и транзитивные `.deb`: `libgl1` тянет
`libglvnd0` и `libglx0`/`libglx-mesa0`, glib — это `libglib2.0-0` на
bookworm или `libglib2.0-0t64` на trixie-базе, имя диктует выбранная
база), без glob по непроверенным файлам: список для `dpkg --unpack` строится
только из записей `SHA256SUMS`, а сам файл `SHA256SUMS` привязан
отдельным digest — `assemble` записывает его в основной контекст
(`deb-sums.sha256` + поле манифеста `deb_sums_sha256`). Внешний
`--expected-deb-sums-sha256` обязателен для `assemble` и admission-`verify`.
Stage подготовки базы сверяет digest `SHA256SUMS` с `deb-sums.sha256`
до установки. Подмена бандла
вместе с его `SHA256SUMS` между verify и build поэтому отклоняется
на сборке. После распаковки всех пакетов выполняются `dpkg --configure -a`,
проверка пустого вывода `dpkg --audit` и `apt-get check`. Все эти команды
работают без сети; любая ошибка останавливает сборку.
Бандл готовится **отдельным шагом на Linux-хосте** из
Debian snapshot в локальный `.deb`-бандл с `SHA256SUMS` и передаётся
сборке каталогом, содержащим ровно эти файлы. Smoke на сборке образа
(явно `--network=none`) импортирует torch (с проверкой
`torch.version.cuda == "12.6"`), `cv2`, `fastapi`, `uvicorn`,
`Scripts.optimizer_executor._runtime`,
`wdv3_server.inference_core`, `wdv3_server.lifecycle` +
`wdv3_server.lifecycle_cuda.CudaInference` (резидентная серия;
`lifecycle_cuda.py` обязан быть в allowlist, иначе образ падает
только при serve) и реальные фабрики из
`wdv3_server.cuda_service`/`inference`.
Права дерева `/app`: контекст сборки при umask 077 даёт файлы
0600/каталоги 0700, и COPY сохранял бы их под root — smoke до
`USER` это маскировал. Поэтому сразу после COPY офлайн-RUN
нормализует дерево без права записи для runtime: владелец
`root:root`, каталоги 0755, файлы 0644; затем после `USER
10001:10001` отдельный offline-smoke строгим обходом (ошибки
перечисления не проглатываются) читает **каждый** файл до EOF
(`hashlib.file_digest`) как 10001:10001 с непригодным
`HOME=/nonexistent-home` и проверяет каталоги/файлы на отсутствие
write-доступа, а также absence ссылок и спецфайлов. Это доказывает
только сам обход и лёгкие импорты `lifecycle_cuda`/`archive_semantics`/
`replay`/`replay_projection` под этим HOME;
отсутствие HOME-зависимости у torch/cv2 (root-smoke выше с обычным
HOME) этим не заявлено. Верификатор контекста по-прежнему
хэширует только содержимое файлов (режимы в манифест не входят и
на пин не влияют) — нормализация живёт только в слое образа;
фактические права доказывает именно build-smoke на Linux-хосте
сборки, здесь без Docker это не запускалось.
Временный каталог: у `linux-cuda-v1` корневая ФС read-only, и
Python/ML-библиотекам нужен записываемый tmp. После всех
build-smoke (включая under-USER) и непосредственно перед
ENTRYPOINT образ задаёт `ENV TMPDIR=/state` — приватный writable
volume конкретной роли (дополнительных монтирований не добавляется).
Семантика выбора — не «TMPDIR или отказ»: `tempfile` перебирает
кандидатов по порядку `TMPDIR`, `TEMP`, `TMP`, `/tmp`, `/var/tmp`,
`/usr/tmp`, текущий каталог и берёт первый существующий и
доступный на запись; отказ — лишь если не подошёл ни один. В этом
образе `TEMP`/`TMP` не заданы, а `/tmp`, `/var/tmp`, `/usr/tmp` и
cwd (`/app`) лежат на read-only rootfs, поэтому при смонтированном
volume первым пригодным будет именно `TMPDIR=/state`, а при
отсутствующем/недоступном томе пригодных кандидатов не останется
и `tempfile` откажет. Различать два уровня: `/state` — корень
volume роли целиком (сюда указывает TMPDIR; журналы разных планов
роли живут под ним рядом), а `/state/<plan.sha256>/` — каталог
конкретного плана (журнал, staging, экспорт). Строгий явный `dir`
для spool replay (`/state/<plan.sha256>/export`, без fallback) —
отдельная гарантия самого replay, а не следствие ENV: ENV её не
даёт и не ослабляет. Требования к тому: смонтирован и доступен на
запись UID 10001 (0700). Свободное место того же тома делят
журналы, экспорт и spool replay: объём обязан покрывать архив +
spool + временные файлы пика одновременно (limits `disk` в
lifecycle-контракте считается по этому же тому).

Контекст публикуется только после `verify_context` на staging-дереве.
Манифест сверяется со строгим фиксированным ALLOWLIST (а не с самим
собой) и с внешним пиннингом канонического digest (`manifest_sha256`;
физический SHA файла — отдельно `manifest_file_sha256`): согласованная
подмена файлов+манифеста отклоняется. Пины обязательны: assemble
требует независимый `--expected-deb-sums-sha256` (digest `SHA256SUMS`
из отчёта подготовки бандла, никогда — из самого бандла), admission
`verify` требует оба внешних пина; без пина проверяется лишь
самосогласованность, и такой verify отклоняется. Формат `SHA256SUMS`
строгий в обеих фазах (Python и awk в Dockerfile совпадают по форме):
ASCII hex64 + ровно два пробела + безопасный basename `.deb` без
пробелов/glob/путей, LF, без пустых строк и дублей; Debian-версии с
`+`/`~`/`%` допустимы. Повторный `verify` с внешними каталогами также
строг: лишние файлы, подкаталоги и ссылки, появившиеся после assemble,
отклоняются.

## Wheel-lock: единственный путь 3.11

`audit/pod_cuda_linux.lock` — полный offline recipe: база
`python@sha256:…` (снята с метаданных Docker Hub, amd64) и **72 колеса**
с независимыми SHA-256 на каждое: версии — `remote_package_linux.lock`
+ транзитивное замыкание `remote_bootstrap` + ASGI-замыкание
(fastapi/starlette/uvicorn/pydantic(+core)/anyio/…), хеши конкретных
файлов — из PyPI API (только чтение метаданных), torch/torchvision
2.7.1+cu126/0.22.1+cu126 — проверенные пины `remote_bootstrap._CUDA`.
Конфликт `typing-extensions` разрешён поднятием до 4.16.0 (требование
pydantic/anyio), остальные пины взаимно сверены скриптом генерации по
`Requires-Python` (3.11) и спецификаторам. Самозамеренные SHA не
принимаются: у пина без независимого digest сборка отказывает.

**CPython 3.12 заблокирован полностью**, пока не появится такой же
полный проверенный lock; молчаливой замены torch 2.7.1+cu126 на другую
семью (например 2.10 из comfy-lock) не происходит — в lock жёстко
требуется именно `torch==2.7.1+cu126`.

## Команды (Linux, из корня репозитория)

Отдельная [подготовка deb-бандла через Buildx](pod-cuda-bundles.md)
даёт каталог `.deb` с `SHA256SUMS` и внешний пин; она выполняется до сборки.

```bash
.venv/bin/python -B -m audit.pod_cuda_image assemble \
  --context /tmp/pod-cuda-ctx --wheels /path/to/wheelhouse \
  --debs /path/to/deb-bundle --python 3.11 \
  --expected-deb-sums-sha256 <pin-from-preparation-record>
# manifest_sha256 и deb-pin зафиксировать вне контекста/бандла и сверять при verify (оба пина обязательны):
.venv/bin/python -B -m audit.pod_cuda_image verify \
  --context /tmp/pod-cuda-ctx --wheels /path/to/wheelhouse \
  --debs /path/to/deb-bundle \
  --expected-manifest-sha256 <manifest_sha256> \
  --expected-deb-sums-sha256 <pin-from-preparation-record>
docker build --network=none --platform=linux/amd64 \
  --build-context wheels=/path/to/wheelhouse \
  --build-context debs=/path/to/deb-bundle \
  -f /tmp/pod-cuda-ctx/Dockerfile.cuda \
  -t wdv3-cuda:dev /tmp/pod-cuda-ctx
```

(Внешние каталоги строгие: wheelhouse — ровно колеса из lock, deb-бандл —
ровно файлы из его `SHA256SUMS`; лишние файлы/подкаталоги/ссылки
отклоняются и при assemble, и при повторном verify. Admission-`verify`
требует обе директории и оба пина; `--tree-only` проверяет только дерево
контекста и возвращает `admission: false` — допуском к сборке это не
является. Пин-файл `deb-sums.sha256` пишется только ASCII-байтами с LF
на Windows и Linux. Базовый образ должен уже быть в локальном кэше хоста
(pull по digest — шаг вне RUN и вне `--network=none`): digest зашит в
FROM, build-arg для базы не существует.)

Лёгкие тесты контекста на фейковом дереве (без Docker/сети/GPU):

```bash
.venv/bin/python -B -m unittest -v audit.test_pod_cuda_image
```

## Реальные пробелы до Linux-сборки

1. **`cuda_service.py`, `resident_models.py`, `lifecycle_cuda.py`,
   `archive_semantics.py`, `replay.py` и `replay_projection.py`
   уже в дереве**
   (`init`/`serve`, фабрики `create_tag_app`/`create_search_app`,
   `ResidentModels` подключён из `inference.py`, резидентная серия
   импортирует `CudaInference` из `lifecycle_cuda`, reuse-путь 3.3 —
   `replay`/`replay_projection` поверх чистой семантики
   `archive_semantics` с функциями `caption`/`weights_identity`):
   все модули в allowlist и в smoke-импортах образа (smoke импортирует
   эти модули и проверяет доступность функций; под USER с непригодным
   HOME — только лёгкий список импортов корня, replay-импорт тяжёлых
   зависимостей вглубь не тянет на импорте); локальные относительные
   импорты `lifecycle_cuda` и замыкание replay-пути покрыты
   allowlist'ом (AST-регрессии в тестах контекста: относительные,
   `Scripts.*`, `manager.optimizer_*` и формы `import
   manager.pod_client` / `from manager import pod_client` — replay
   уже переключён на локальный `archive_semantics`, исключений нет;
   динамические importlib-вызовы статически не доказываются). Добавление трёх файлов
   меняет состав контекста: манифест пересчитывается при assemble,
   старые внешние пины `manifest_sha256` для образов без них
   отклоняются — оператор перезакрепляет пин по новому манифесту.
   Поставка этих библиотек в образ — не автономная приёмка 3.3:
   реальный reuse_only replay настоящего архива на чистом поде
   (без Manager) ещё не выполнялся. Непроверено остаётся GPU warm-reuse на
   несколько планов поверх этого контекста (модели per process/plan у
   `cuda_service`, см. его docstring и п. 3 в `docs/pod-session.md`
   1.2.1) — это пробел 2.4, а не этого контекста. Если будущий модуль
   `resident_models.py` изменится по составу импортов, allowlist/smoke
   пересматриваются вместе с ним.
2. **Digest базы в lock и в FROM есть** (`python:3.11-slim` по
   метаданным Docker Hub), но доступность именно этого digest в
   локальном кэше хоста и совместимость драйвера с CUDA 12.6 на
   Linux-цели ещё не проверены — первая сборка на хосте это
   подтверждает или lock переснимается.
3. **.deb-бандл ещё не подготовлен:** точное замыкание Debian snapshot
    для `libgl1/libglib2.0-0t64/libgomp1` на trixie-базе (имена файлов и
    версии) предстоит собрать через Buildx на Linux-хосте; до этого assemble без
   валидного бандла честно отказывает. Python/pip в slim-базе
   присутствуют — предположений о ПО `nvidia/cuda` образ не делает.
4. **cp312 заблокирован** (см. выше); `transformers`, который
   `observed_versions` наблюдает, в lock отсутствует (engine=None) —
   если CLI-author он понадобится, пин добавляется отдельно.
5. **Lazy-ветки comfy** (nodes/ensemble/staged и т.п. вне
   `remote_package.CODE`) не включены; импорт-смоук на сборке ловит
   только ошибки на импорте, не внутри функций.
6. **Модели не в образе:** веса WD/YOLO и `selected_tags.csv`
   монтируются read-only в рантайме по SHA-256 из профилей/манифестов
   доставки; реальная доступная VRAM/cgroup RAM и запрет CPU-fallback —
   ответственность `cuda_service` и `wdv3_server.runtime` (сейчас
   `runtime.available()` возвращает VRAM=0), отдельная доработка 2.4.
7. На ноутбуке сборок, скачиваний и GPU-проверок не выполнялось.
