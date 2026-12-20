# CUDA-точка входа пода: `python -m wdv3_server.cuda_service` (2.4)

`wdv3_server/cuda_service.py` — отдельная производственная точка
входа для **одного закреплённого задания** tag или search поверх
существующих фабрик `wdv3_server.inference.create_tag_app` /
`create_search_app`. Имя модуля (`python -m wdv3_server.cuda_service`)
передано разработчику образа; wiring в `Dockerfile` (COPY нового
модуля и его зависимостей из inference-стека, ENTRYPOINT/CMD) — его
сторона и этим изменением не делается: текущий образ по-прежнему
стартует prepare-entrypoint из `__main__`.

```sh
python -m wdv3_server.cuda_service init  /run/secrets/pod.json /state/tag/jobs.sqlite
# напечатает journal_id; оператор сохраняет его и кладёт в serve-конфиг
python -m wdv3_server.cuda_service serve /run/secrets/pod.json /state/tag/jobs.sqlite
# слушает только 127.0.0.1:8189, workers=1, без access log и proxy headers
```

Отказ на любой проверке — exit 2 с обобщённым сообщением в stderr
(без путей, значений и трейсбэков); ничего не стартует и не
переключается на CPU.

## Одно задание, а не резидентная серия

Модуль обслуживает ровно один план на процесс и журнал: один
`Inference` spec, одна роль (`tag` — один готовый профиль; `search` —
один или несколько профилей с общей WD/словарём), один FIFO-journal.
Резидентная серия (`wdv3_server.lifecycle.Resident`: prepare-слоты за
Unix-control-socket, прогрев и переиспользование между порциями
одной роли, session guard, watchdog) сюда **не подключена** и не
имитируется: по умолчанию (CLI `serve`, `resident=None`) модели
грузятся адаптером инференса заново на процесс, тёплого
переиспользования между планами нет.

Опциональный Python-API владелец моделей: `build_app(raw, journal_path,
*, resident=None)` принимает caller-owned `ResidentModels` и при
заданном владельце прокидывает его в настоящие фабрики
(`create_tag_app`/`create_search_app` → `inference_adapter(..., resident=)`
ровно с его существующей проверкой; при `resident=None` kwarg
`resident` в фабрику вообще не передаётся — одноразовый путь прежний
байт-в-байт). Владелец — только аргумент Python API: в JSON-конфиге
ключа `resident` быть не должно (точные наборы ключей отклоняют его,
как и `hooks`), CLI не принимает resident-параметров и работает как
раньше (`main` зовёт `build_app` без resident). Проверка владельца —
до запуска, до фабрики: точный тип `ResidentModels`, `role` равен роли
плана, `device` равен device настроек (`cuda`), владелец не закрыт
(`snapshot()["closed"]` ложен) — зеркально проверке
`inference_adapter`, которая остаётся второй линией в фабрике.
`cuda_service` сам порции не открывает и владельца не закрывает:
begin/end/abort порций — дело адаптера/исполнителя, время жизни
владельца — вызывающего. Один владелец может обслуживать два
приложения разных слотов (журналов) одной роли в одном процессе;
сессии, guard и жизненный цикл резидентной серии по-прежнему
отдельная задача поверх lifecycle (другие авторы).

## Конфигурация (точный набор ключей)

JSON с запретом дублирующихся ключей. Лишние ключи — отказ; в
частности запрещены `hooks` в любом месте верхнего уровня и
`schema` (архивная схема не выбирается: всегда V2).

Общие ключи (`init` и `serve`):

| ключ | проверка |
|---|---|
| `role` | только `"tag"` или `"search"` |
| `plan` | объект `Plan` из `contract.py` как есть; `role` плана равен `role`; протокол `pod-compute-v1` |
| `entries` | непустой список `Original` (ref/image/size/ext/ширина/высота, опц. `cdn_md5` в пределах лимитов манифеста) |
| `profiles` | непустой список объектов; для tag ровно один |
| `grants` | точное разрешение `authorize((plan,), grants)` на этот один план |
| `cdn_pins` | в точности `{ref: commitment}` для входов с `cdn_md5` |
| `directory` | абсолютный путь приватного каталога архива |
| `workspace` | `{ram, vram}` — положительные int, верхняя оценка моделей/буферов (см. ограничения) |
| `settings` | ровно `{wd_models, yolo_models, device}`; `device` обязан быть `"cuda"` |
| `ssh_user`, `host_pin`, `volume` | изоляционный probe: абсолютный путь тома (см. ниже) |

Только `serve` дополнительно: `token` (формат bearer-токена
`app.create_app`, 32–256 символов) и `journal_id` (32 hex) — именно
тот ID, что напечатал `init`. В `init`-конфиге их быть не должно
(как в prepare-контуре `__main__`).

## Проверки до старта (fail closed, без CPU fallback)

1. **Версии, веса, профили и детекторы.** Живой pin
   `inference.version_pin(settings, workspace, schema=V2)` обязан
   равняться `plan.versions_sha256` — и при `init`, и перед `serve`.
   Каждый `profiles[]` проходит реальный
   `manager.optimizer_contract.validate_profile` (обязательные
   `gen_threshold` **и `char_threshold`**, формы детекторов/порогов/
   правил); нормализованная форма ведёт проверки ниже, сырая остаётся
   закреплённой в плане (калькуляторы нормализуют идемпотентно).
   Для каждого профиля: каталог его WD-модели из `settings` содержит
   веса, `config.json` и `selected_tags.csv`; хэш CSV равен
   `plan.vocabulary_sha256` (и pin ярлыков профиля, если задан);
   `config.json` согласован со словарём (`num_classes`, порядок
   `tags`, `pretrained_cfg.input_size`, для SmilingWolf также
   mean/std/interpolation; `preprocess.json` обязателен вне
   SmilingWolf — как в штатном загрузчике), а `architecture`
   принадлежит семейству модели (`vit_*`/`swinv2_*`/`convnext_*`/
   `eva02_*` по репозиторию); pin весов профиля сверяется с файлом
   (семантика штатного `_preflight_wd`: первый существующий —
   `model.safetensors`, иначе `pytorch_model.bin`).
   Штатный словарь несёт дополнительные измерительные колонки
   (у проверенной поставки CAFormer — 21 колонка): они принимаются
   байт-в-байт без изменения (хэш словаря от этого не меняется),
   но `name`/`category` обязаны быть однозначны (без дублей
   заголовков и имён), а каждая строка — полной и с категорией
   `0`/`4`/`9`. Реальная форма `config.tags` — полный упорядоченный
   список всех имён: обязан точно совпадать с порядком CSV, а
   `num_classes` — числу уникальных имён.
   Для репозитория `animetimm/caformer_b36.dbv4-full` дополнительно
   (семантика повторяет `audit/remote_package.py` и загрузчики
   `Scripts/tagger_resources.py`/`optimizer_executor` локально, без
   runtime-импорта audit): `architecture` ровно `caformer_b36`,
   `input_size` ровно `[3, 384, 384]`, применимый `preprocess.json`
   (`test` равен `val`, операции ровно
   pad_to_size/resize/center_crop/maybe_to_tensor/normalize с
   валидными mean/std), `tagger-source.json` обязателен и обязан
   совпадать точным байтовым pin'ом поставки
   (`55ac3d56…b44a665b9ae`, тот же, что в `CONFIG_PINS` у
   `remote_package`; зеркалится константой без runtime-импорта
   audit — отсутствие или подмена байтов, даже при том же parsed
   JSON, отклоняется), содержимое — ровно
   `{"repo_id": "animetimm/caformer_b36.dbv4-full"}`, а pin'ы весов и
   ярлыков профиля обязательны. Revision сверяется по фактической
   поставке: источник — `revision` из `tagger-source.json`, иначе
   первая строка `.cache/huggingface/download/config.json.metadata`
   (как в `load_tagger_metadata`); pin профиля живёт в
   `tagger.preprocess["revision"]` (все профили обязаны соглашаться,
   40 hex). Закреплённый pin при отсутствующем или расходящемся
   фактическом revision отклоняется до принятия; для CAFormer
   отклоняется и незакреплённый профиль при существующей cache-записи
   (правило доставки `remote_package`). Каждый закреплённый ключ
   `tagger.preprocess` сверяется с выводимой метаданной
   применённого transform (repo/input_size/RGB/operations/
   fingerprint/revision…), как в `_preflight_wd`.
   Включённые детекторы обязаны быть YOLO `person`/`face` с
   `model_path` из `settings.yolo_models` (единственный вид, который
   допускают калькуляторы; SAM/прочие имена отклоняются до
   постановки), pin модели при наличии сверяется с файлом.
   Каждый `yolo_models` — существующий файл `.pt`/`.pth`.
2. **CUDA, RAM/cgroup и workspace-admit.** `device="cuda"`
   обязателен; доступность — `torch.cuda.is_available()` на старте
   `init`/`serve` и на каждом admission-вызове `available()`:
   свободная VRAM — живой `torch.cuda.mem_get_info()`, свободная
   RAM — `runtime.available()` с учётом cgroup на Linux. Нет
   CUDA/torch — отказ, CPU-пути нет. До запуска дополнительно
   `available().admit(workspace)`: живой свободной памяти должно
   хватить на операторский workspace сверх резерва 768 МиБ.
3. **Изоляция (реальный probe) и привязка init→serve.**
   `runtime.observe_environment` (Linux mount-точка, метка
   `.wdv3-volume` вне пода, boot ID, SSH/host pin) +
   `same_storage(volume, <родитель журнала>)` и
   `same_storage(volume, <каталог архива>)` — фактическая
   принадлежность обоих каталогов пробованному тому
   (device/inode/mount-id), не префикс пути. Для search
   probe-функция передаётся в фабрику и вызывается заново на каждый
   `/v1/environment`; для tag HTTP-probe запрещён фабрикой, поэтому
   probe — только на старте. При `init` пишется неизменяемая
   привязка `<journal>.cuda-environment`:
   `{environment_sha256: env.commitment, plan_sha256, journal_id}`
   (commitment покрывает ssh/host/port/boot/volume = node).
   При `serve` привязка перечитывается и обязана точно совпасть с
   текущим probe, планом и `journal_id` конфига; смена boot/тома/
   узла или подмена файла отказывает до фабрики. Статический объект
   из конфигурации наблюдением не считается.
4. **Пути и журнал; единственный владелец открытия — lifespan.**
   Каталог архива и родитель журнала создаются/проверяются как
   приватные (`private_directory`; на serve родитель обязан уже
   существовать — журнал там лежит). Журнал для `serve` обязан
   существовать вместе с `<journal>.bindings` и environment-
   привязкой, не symlink; `init` отказывает на существующих
   журнале/bindings/привязке (повторный genesis запрещён).
   `build_app` журнал **не открывает**: `inode`/`db` у `Journal`
   появляются только внутри `serve()`, а открывает его ровно один
   раз lifespan приложения при старте сервера. Именно там неверный
   журнал (identity/bindings/inode) отказывается при входе в
   lifespan — предварительная транзакция до `serve()` падала бы и
   означала второе открытие под exclusive-lock'ами.
5. **Произвольное выполнение запрещено.** Ключи конфига точны,
   `hooks` отклоняется на уровне конфига, а фабрикам никакой hook
   не передаётся (фабрика инференса это тоже требует); теневых
   маршрутов и CLI-аргументов, влияющих на исполнение сверх
   action/config/journal, нет.

## Границы и реальные ограничения

- **Тесты не запускали CUDA и настоящих моделей.** Основной набор
  подменяет torch фейком, фабрики — моками, version pin и isolation
  probe — seams; отдельный тест гоняет настоящие
  `create_tag_app`/`create_search_app` и `Journal` через реальный
  ASGI lifespan до `/v1/health` (in-memory ASGI без сокетов; нужен
  интерпретатор с FastAPI — `.venv-manager`, иначе тест пропускается).
  Сеть, Docker, аренда и живые БД не затрагиваются; журналы —
  временные каталоги. Импорт модуля лёгкий (stdlib +
  contract/manifest/archive_stream): torch, FastAPI, uvicorn,
  Scripts и manager-контракт импортируются лениво в точках
  использования.
- **Workspace — оценка оператора, не измерение.** `workspace.ram/
  vram` входит в version pin и в формулы admission адаптера; это
  верхняя оценка буферов, а не измеренный пик на конкретной GPU.
  Свободные RAM/VRAM при этом измеряются живые на каждый вызов.
- **Одно устройство CUDA по умолчанию.** `mem_get_info` берёт
  текущее устройство torch; выбора GPU индексом в конфиге нет.
  Многокарточные/partitioned (MIG) конфигурации этим входом не
  покрыты и требуют отдельной проверки перед арендой.
- **Холодный старт на процесс (по умолчанию).** CLI-путь
  (`resident=None`) не держит модели между заданиями: каждое задание —
  новый процесс `serve` после `init`, калькуляторы строятся адаптером.
  При явной передаче `ResidentModels` через Python API модели могут
  оставаться у владельца между порциями/приложениями одной роли
  (capture делает адаптер после публикации архива); этот модуль
  порции не открывает и владельца не закрывает.
- **Изоляция опирается на оператора.** Метка тома создаётся вне
  пода оператором; probe проверяет её и факты среды, но не
  аттестует площадку сам по себе и не заменяет проверку образа/
  туннеля перед арендой (см. под-container/pod-server).
- **Паритет 2.4 не доказывается этим входом.** Совпадение геометрии,
  тегов и причин со штатным Python на одинаковых входах — предмет
  существующих inference-тестов и приёмки на реальном поде; здесь
  проверены только wiring, проверки и fail-closed поведение точки
  входа.

## Версионные границы CLI/runtime и Dockerfile.cuda

- **CLI:** `python -m wdv3_server.cuda_service {init,serve} CONFIG
  JOURNAL` (оба пути обязательны); `--help` не требует конфига и
  тяжёлых импортов. `init` печатает новый `journal_id` ровно один
  раз; `serve` слушает только `127.0.0.1:8189` (workers=1).
- **Runtime:** HTTP-стек запиннен в
  `wdv3_server/requirements-linux.txt` (FastAPI 0.168.1, Starlette
  1.10.0, uvicorn 0.58.0, Pillow 13.0.0, psutil 7.2.2, pydantic
  2.14.4). Версии torch/timm/ultralytics в этот lock не входят: их
  фиксирует сам план через version pin (`observed_versions` снимает
  версии установленных движков; отсутствующий движок даёт `None` и
  расходится с операторским пином — отказ, а не молчаливая замена).
  Актуальная база CUDA-образа — **CPython 3.11 + CUDA 12.6**
  (`cu126`-колёса torch): совместимость площадки с CUDA проверяется
  до аренды отдельно (см. pod-server). Существующий prepare-
  `Dockerfile` ассертит Python 3.12 — это другая граница, не путать.
- **Dockerfile.cuda ещё не существует** (нынешний `Dockerfile` —
  prepare-образ с ENTRYPOINT `wdv3_server prepare`, он этим входом
  не меняется). Будущий `Dockerfile.cuda` должен: пинить digest базы
  CPython 3.11/CUDA 12.6 runtime; ставить колёса только по хэшам
  (`--require-hashes`, без сети при сборке), включая CUDA-torch
  (cu126), timm и ultralytics тех версий, на которые выдан
  операторский version pin; копировать по allowlist
  `cuda_service.py` вместе со всем inference-стеком (`inference*`,
  `archive_stream`, `app`, `contract`, `journal`, `manifest`,
  `prepare`, `delivery`, `receipts`, `runtime`, `uploads`) и
  файловым closure из `version_pin` (Scripts- и manager-модули,
  перечисленные там); запускаться от UID 10001 с ENTRYPOINT
  `python -m wdv3_server.cuda_service`, CMD `serve
  /run/secrets/pod.json /state/<role>/jobs.sqlite`; монтировать
  `/state` приватным томом, секрет и веса — read-only; порт не
  публиковать (доступ только через SSH-туннель на loopback).

## Проверка

```sh
python -B -m unittest wdv3_server.test_cuda_service                # без FastAPI: lifespan-тест пропускается
.venv-manager\Scripts\python.exe -B -m unittest wdv3_server.test_cuda_service  # полный набор
```

Синтетика на временных каталогах: лёгкость импорта, нормализация и
отказы конфигурации (роль, токен/init-serve ключи, `hooks`, ключ
`resident` в JSON, CPU
device, лишние settings, отсутствующие веса/config.json,
архитектура и словарь WD, неверный version pin, профиль без
`char_threshold`, SAM/чужие/непривязанные детекторы и неверный pin
модели при включённых, нулевой workspace, относительные пути,
grants, CDN pins, два профиля у tag, ключ `schema`), независимая
синтетика 21-колонного словаря (принимается как есть; дубли
колонок/имён, плохие категории, лишние/пропущенные поля и неверный
порядок `config.tags` отказывают), чистая синтетическая поставка
CAFormer только из метаданных в temp (минимальная revision-строка
как при доставке, полный preprocessing-pin со штатным fingerprint;
неверный fingerprint, потеря любого метаданного файла и подмена
байтов `tagger-source.json` отказывают; настоящие веса не
копируются), регрессия на настоящих
локальных метаданных CAFormer + штатных Person/Face (стриминговые
хэши файлов, веса в torch не загружаются; отсутствие поставки —
skip) с негативами по revision, fail-closed без CUDA и при нехватке
workspace-admit на фейковом torch, композиция RAM(cgroup)+VRAM
замеров, изоляционный probe обоих каталогов, привязка environment
init→serve (смена среды и подмена файла отказывают), init/serve
обеих ролей через моки фабрик с обязательным V2 и search-probe-вызовом,
loopback-only serve, main init/serve и отказ без старта — плюс
реальный init→build_app→ASGI lifespan→`/v1/health` на настоящих
`create_tag_app`/`create_search_app` и отказ lifespan на неверном
журнале; прокидывание одного `ResidentModels`-владельца в два
приложения разных слотов одной роли (тот же объект в обоих вызовах
фабрики, владелец не закрыт и порция не открыта после сборки),
отказы владельца с неверной ролью/device/закрытого/не того типа до
фабрики, отсутствие kwarg `resident` в одноразовом пути и реальная
фабрика с владельцем в lifespan-тесте. 22 теста, секунды (реальный
CAFormer — секунды на стриминговых хэшах), запас 768 МиБ не
затрагивается; без доступного резерва тесты не запускаются.
