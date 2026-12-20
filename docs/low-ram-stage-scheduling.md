# Low RAM: план по моделям, потоковая сборка и API группы

## 3.2 ComfyUI Tag Folder: расписание `staged_cpu`

Теггинг Settings (`WDV3 Tagging Settings`) получил четыре новых поля,
добавленных **в конец** существующих inputs (позиции старых 16 полей не
изменены): `schedule` (`frame`/`staged_cpu`, по умолчанию `frame`),
`reserve_mib` (768), `tree_limit_mib` (4608), `poll_seconds` (0.25). Подсказки
различают системную RAM (резерв и лимит дерева в МиБ), `low_memory_mode`
(освобождение WD перед SAM в кадровом пути) и VRAM/`--lowvram`; последние два
параметра не управляют VRAM. Новые поля проходят `comfy_config.validate_config`
через `Scripts/low_ram_mode.py` и сохраняются/читаются пресетами (`options` в
`configs/*.json`). Старые графы и пресеты без `schedule` работают как раньше:
`frame`, прежние значения `low_memory_mode` и позиции виджетов. JS-миграция
(`web/tagger_options.mjs`) дописывает defaults новым `WDV3Options` (включая
старые 12/16-значные значения), `web/tagging_settings.mjs` восстанавливает
пустые/битые значения новых полей, не включая скрытый fallback для
несовместимого `low_memory_mode=false`.

`comfy_processing.tag_folder` оставляет старый покадровый путь без изменений и
при `schedule=staged_cpu` направляет вызов в `comfy_staged_folder.py`:

- `staged_settings(...)` — preflight **до** плана, store и тяжёлых стадий:
  проверяет `low_memory_mode=true`, `cache_mode` в `reuse`/`reuse_only`/
  `refresh` (не `off`), существующий dataset root (`cache_dataset_root` или
  `files.root`), нахождение выбранных кадров внутри root вне `.wdv3`,
  совместимость ресурсов (только ленивый `DeferredWDRuntime` без загруженной
  `_network`, локальные веса WD, незагруженные YOLO-детекторы с локальными
  файлами и CPU/auto, локальная папка Transformers SAM с CPU/auto). Причина и
  требуемая настройка показываются до запуска моделей; скрытого перехода на
  `frame` нет.
- `build_staged_inference(...)` строит те же ленивые ключи, что
  `comfy_automatic_cache.cached_evidence`: WD — pinned
  `model_identity(runtime)` + `local_path` (для загрузки в worker без смены
  identity), YOLO/SAM — те же `files`/`adapter`/`compute`/`settings`. Это даёт
  совместимые артефакты с кадровым кэшем в обе стороны.
- `run_staged_folder(...)` планирует и исполняет через
  `comfy_persistent_runtime.SeriesRunner` (по умолчанию реальные отдельные
  процессы под монитором; `hooks`/`runner_factory` — только доверенный seam
  тестов). План показывается до стадий; события `plan`/`group_start`/
  `group_end` пишутся в отчёт и передаются в `status_callback` (в ComfyUI —
  websocket-событие `wdv3_staged_status` для виджета `web/staged_folder.js`).
  Прогресс идёт через `ProgressBar` и проверяет прерывание ComfyUI; отмена
  через `cancel`/`comfy_cancelled` останавливает текущее дерево группы,
  сохраняет завершённые артефакты, не пишет TXT/JSON неполной папки и даёт
  `StagedFolderCancelled`/`InterruptProcessingException`; повторный запуск в
  `reuse` переиспользует готовое. Ошибка модели/диска даёт
  `StagedFolderError` с отчётом (`diagnosis`, `cache`, `groups`, `monitor`),
  также без финальных файлов.
- `report` получает запись `kind="staged_cpu"`: `status`,
  `plan` (`groups` по loader/wave/stages/sources, reused/missing/deferred,
  estimated_calls), `progress`, `last_stage`, `groups` с execution/counters/
  monitor, `monitors`, `memory` (пики private/RSS, min available, фазы),
  `cache` (`reused`/`computed`/`failed`), `counters`/`model_calls`,
  `geometry_attempts`, `issues`, `diagnosis`. `WDTagFolder` возвращает это в
  `ui["wdv3_staged"]` и JSON в `ui["text"]`; старый путь возвращает прежний
  `ui` без `wdv3_staged`.
- Отмена/ошибка не публикуют итоговые TXT/JSON/package; evidence и стадии
  остаются в `.wdv3` для продолжения. При полном кэше и изменённом правиле
  второй запуск даёт нулевые вызовы/загрузки и совпадает с Python-путём по
  тегам; проверка сравнением с покадровым `tag_folder` (без кэша) на
  фикстурах.
- Лёгкие тесты покрывают события `plan`/`group_start`/`group_end` через
  `status_callback`, реальные дочерние процессы с монитором (PID, пик
  private/RSS, повтор без нового worker), отмену с завершением дерева
  процессов и без финальных файлов, ошибку модели с сохранением готового и
  продолжением, а также `reuse_only` без кэша: без вызовов моделей и с
  диагнозом `missing`/`deferred`.

### Проверка реального `SamWorker` при переиспользовании

Добавлен тест `SamWorkerReuseTests`: реальный `Scripts.sam3_adapter.SamWorker`
(JSONL-протокол, отдельный процесс) работает с лёгким тестовым worker-скриптом
вместо тяжёлых весов. В одной SAM-группе с двумя запросами (`eye`/`skirt`)
проверено, что:
- создаётся один экземпляр/процесс `SamWorker` (не новый на каждый кадр);
- в каждом `segment`-запросе реально передаются актуальные `prompt`,
  `confidence`, `mask_threshold`, `min_mask_area_px`, `max_regions` из
  обновлённого `worker.config`, а не старая ссылка/кэш;
- `_SamGroupSession.close()` закрывает worker и завершает его процесс после
  группы (PID не остаётся).

### Проверки 3.2

```powershell
.venv/Scripts/python.exe -B -m unittest audit.test_low_ram_comfy -v
# UI-тесты требуют ComfyUI API; запускаются Python из установленного ComfyUI
<ComfyUI>/.venv/Scripts/python.exe -B -m unittest audit.test_low_ram_comfy_ui -v
node audit/test_tagger_options.mjs
node audit/test_tagging_settings.mjs
node --check web/staged_folder.js
```

Также проверяются существующие неизменённые графы (`examples/comfyui_wdv3_*.json`):
16 старых значений `WDV3Options` отображаются на прежние поля, новые поля
получают defaults; `WDV3 Tag Folder` сохраняет последний optional input
`save_workflow`. Тестовые workflow не добавлялись и не изменялись, поэтому
публикация в `WDV3 Tests` не требуется.

Change `add-low-ram-stage-scheduling`. Разделы 1.1–1.3 ниже описывают
реализованный слой планирования и потокового исполнения через
`ArtifactStore`; контроль памяти дерева процессов/резерва RAM (2.1),
изоляция и таймауты/отмена (2.2), загрузчики Huge/SAM (2.3–2.4) и
ComfyUI Tag Folder (3.2) описаны в соответствующих разделах выше и в
`docs/low-ram-monitor.md`, `docs/low-ram-loaders.md`,
`docs/low-ram-integration.md`.

## 1.1 Исходный baseline

Скрипт `audit/low_ram_baseline.py` воспроизводит текущий путь
`CandidateExecutor.run` на трёх синтетических кадрах с лёгкими hooks и
сохраняет счётчики в `docs/verification/low-ram-baseline.json`. Протокол
сравнения, таблица счётчиков и отдельная пометка об исторических реальных
замерах №3177 — в
[`verification/low-ram-baseline.md`](verification/low-ram-baseline.md).

```powershell
.venv/Scripts/python.exe -B -m audit.low_ram_baseline `
  --out docs/verification/low-ram-baseline.json
```

## 1.2 План по моделям и уровням зависимостей

`Scripts/inference_plan.py`:

- `stage_loader(stage)` — семейство загрузчика (`yolo`, `sam`, `wd`);
- `stage_levels(stages)` — уровни DAG по явным `Stage.dependencies`;
- `plan_groups(store, stages, *, mode='reuse', refresh=(), carry=(), deferred=(), uses=None)`
  — расширение существующего `plan`: те же `computation_key` и статусы, плюс
  `groups`, `reused`, `missing`, `skipped`, `deferred`, `shared`,
  `estimated_calls`, `levels`;
- `cascade_stages(image_id, pixels, cascade_plan, model_specs)` — строит
  упорядоченные `Stage` для скомпилированного `Scripts.cascade.CascadePlan`
  без I/O и загрузки сетей; модели задаются явными `model_specs` (pin или
  локальные файлы). Дочерняя стадия зависит от ключа родителя.

Правила расписания:

1. Планирование не вызывает загрузчики/инференс; читаются только store,
   локальные метаданные и хеши для идентичности модели.
2. Независимые источники уровня 0 идут в порядке **YOLO → SAM → WD**. Внутри
   уровня одинаковые веса с совместимым загрузчиком образуют одну группу;
   разные `confidence`, `classes`, `prompt`/пороги SAM дают **разные**
   `computation_key`, но могут делить группу модели (одна загрузка на группу).
3. `wd_full` и `wd_crop` имеют общую финальную WD-стадию (волна после
   геометрии): на одну модель WD приходится одна группа, содержащая и полные
   кадры, и вырезки. Это не меняет их ключи.
4. `deferred` хранит только причины и ссылки на будущую геометрию; ключи
   вырезок не придумываются, пока совместимой геометрии нет. После появления
   геометрии планирование повторяется и ключи вырезок появляются из реальных
   пикселей.
5. Каскад: дочерняя стадия с отсутствующим/пересчитываемым родителем
   получает `deferred`/`dependency_pending`. Если кэшированный родитель пуст
   (`payload.regions == []`), дочерняя стадия получает `skipped` с причиной
   `no_parent_regions`: группа и вызов модели для неё не создаются; пустой
   родитель не порождает фиктивную вырезку.
6. В `reuse_only` `groups` всегда пуст: видны `missing`/`deferred` ключи и
   затронутые потребители (`consumers`: кадр/вариант), но исполнимых групп
   нет. `refresh` помечает выбранные стадии/источники/ключи и зависимые от них
   действия `invalidated`; одинаковый ключ в одном плане встречается один раз.
7. `carry` используется потоковым координатором, чтобы не инвалидировать
   повторно уже запрошенные `refresh`-ключи на следующем цикле.

## 1.3 Потоковая сборка через `ArtifactStore`

`comfy_persistent_runtime.py`:

- `SeriesRunner(store, variants, open_frame=None, hooks=None, group_runner=None,
  options=None, limits=None, python=None, worker_module='Scripts.stage_worker',
  cwd=None, env=None, timeout=None, cancel=None, monitor_factory=None, temp_root=None)`
  — общий план и исполнение для списка авторизованных кадров и набора
  вариантов `{name: {inference, options}}` (или простого inference-конфига).
  Без `group_runner` и `hooks` каждая группа исполняется реальным отдельным
  процессом через `Scripts.low_ram_runner.ProcessGroupRunner` и
  `Scripts.low_ram_monitor.LowRamMonitor`; `hooks` — явный доверенный in-process
  seam для лёгких фикстур (не производственный путь).
  - `plan(frames, mode='reuse', refresh=(), carry=())` — декодирует не более
    одного кадра за раз (окно по умолчанию 1), строит общие стадии
    `PersistentCalculator._stages`, освобождает изображения/вырезки после
    каждого кадра; возвращает JSON-совместимый план.
  - `run(frames, mode='reuse', refresh=(), run_id=None, assemble=True)` —
    исполняет группы последовательно (`groups[0]`), после группы повторно
    планирует оставшиеся/отложенные ключи; `reuse`/`reuse_only`/`refresh`
    поддержаны. Явный `refresh` выполняется один раз на ключ в рамках плана.
    При `assemble=True` каждый кадр/вариант повторно собирается из кэша через
    `PersistentCalculator.compute_image(mode='reuse_only')` с прежним порядком
    фильтрации/экспорта; результат содержит `evidence`, `assembly`, `groups`,
    `counters`, `geometry_attempts`, `issues`, `complete`.
- `run_group_request(request, *, hooks=None, store=None, progress=None)` — исполняет одну
  готовую группу. Группа получает один экземпляр `PersistentCalculator` на
  процесс/вызов, то есть одну загрузку совместимой модели; после группы
  `calculator.close()` освобождает ссылки. Декодирование кадров идёт по одному,
  вырезки готовятся порциями не больше `region_batch_size` и закрываются после
  публикации. Перед публикацией заново проверяются ключ действия/вырезки,
  зависимости и владение claim; неполные/упавшие действия освобождают claim и
  не публикуются. Уже готовый артефакт переиспользуется без вызова модели.
  `progress(phase, model)` сообщает фазы `prepare`/`load`/`inference`; при
  ошибке записи `ENOSPC`/`disk_full` действие получает `failure="disk_full"`,
  группа останавливается без публикации неполного результата, уже завершённые
  артефакты остаются. Для SAM без hooks в группе создаётся один
  `_SamGroupSession` с одним `SamWorker` на все кадры/действия группы:
  `segment_frames(..., worker_factory=...)` переиспользует уже загруженный
  worker, меняя только `worker.config` для проверки источника, и закрывает его
  после группы.
- `build_group_request(store, plan_document, group, *, frames=None, options=None)`
  — JSON-совместимый запрос без пикселей: только `dataset_root`/`store_path`,
  ссылки кадров (`relative_path`, `image_sha256`), ключи/действия группы,
  спецификации моделей и`source_spec`/`geometry_ref` для отложенных вырезок.
  Для действий со статусом `invalidated` выставляется `force` (refresh один
  раз; worker вызывает `store.claim(..., refresh=True)`).

`Scripts/optimizer_executor.py`:

- `CandidateExecutor.plan_series(profiles, frames, *, mode='reuse', refresh=(), low_ram=None)`
  — профили передаются словарём `{имя: profile}`; проверяются
  `validate_profile`, права/ресурсы профиля, явный отбор кадров с SHA-256.
  Возвращает общий план плюс `profiles[имя]` со статусом готовности/оценкой.
- `CandidateExecutor.run_series(profiles, frames, *, mode='reuse', refresh=(), run_id=None, low_ram=None)`
  — потоково считает общие стадии, затем для каждого профиля и кадра
  пересобирает результат через `reuse_only` прежним путём
  (`_CandidateCalculator`, `_check_cached`, `_attempt`, `policy_options`,
  `comfy_evidence.apply_filters`) и возвращает
  `{run_id, plan, groups, complete, results: {имя: результат формата run()}, costs, issues}`.
  Общие затраты модели считаются один раз в `series['costs']` / `groups`; в
  `results[имя]['costs']` остаются время пересборки и нулевые вызовы моделей.
  `low_ram` — необязательный словарь параметров `SeriesRunner`
  (`limits`, `python`, `worker_module`, `cwd`, `env`, `timeout`, `cancel`,
  `monitor_factory`, `temp_root`), чтобы 3.1 не заходил в приватные поля.
  Старые `plan()`/`run()` не изменены и работают покадрово по вариантам.

## 2.2 Изолированные группы и монитор

`Scripts/low_ram_runner.py` (`ProcessGroupRunner`) связывает группу с
`Scripts/low_ram_monitor.py`:

- на каждую группу создаётся отдельный `LowRamMonitor(LowRamLimits)` и
  запускается один реальный дочерний процесс `python -B -m <worker_module>
  request.json` (по умолчанию `Scripts.stage_worker`); родитель весов не
  загружает и пишет только временный JSON запроса/прогресса/результата;
- `request.json` содержит только `dataset_root`/`store_path`, ссылки кадров,
  ключи/действия группы, `source_spec`/`geometry_ref` и случайный
  `claim_owner`; пиксели не передаются. Worker пишет прогресс фаз в
  `progress_path` (`prepare`/`load`/`inference`, счётчики load/call) и
  итоговый JSON в `result_path` атомарно;
- watcher переключает фазы монитора (`monitor.set_phase`) и учитывает
  `record_load/record_call` по прогрессу; в отчёте каждой группы есть
  `report['monitor']` с фазами, пиками private/RSS, доступной памятью,
  `containment` и `stop_reason`;
- `handle.wait(timeout=..., cancel=...)` обрабатывает таймаут (`timeout`),
  отмену (`cancelled`), отказ до старта (`reserve_below_minimum`,
  `telemetry_unavailable`), превышение лимита (`private_limit_exceeded`/
  `rss_limit_exceeded`); монитор убивает всё своё дерево (Job Object на
  Windows/process group на Linux + psutil-хвосты) до возврата из `run`, только
  затем `SeriesRunner` переходит к следующей группе;
- после `wait`/остановки родитель вызывает `store.release_owned(claim_owner,
  keys)`: зарезервированные, но не опубликованные claim убитого worker
  освобождаются по точному токену владения, не затрагивая чужие процессы.
  Опубликованные до остановки артефакты сохраняются и переиспользуются при
  следующем запуске; неполный результат не публикуется;
- при заполнении диска (симуляция `OSError(ENOSPC)` в тестовом worker,
  реальное заполнение не используется) `run_group_request` прекращает группу
  с `failure="disk_full"`, не публикует неполный артефакт, освобождает claim;
  уже завершённые артефакты и `SeriesRunner` останавливаются с причиной
  `disk_full`, продолжение после освобождения места переиспользует готовое;
- `report` группы содержит `pid` (PID worker, если известен), `root_pid`
  (PID корня монитора; на Windows venv launcher может быть отдельным
  родителем), `status` (`completed`/`failed`/`stopped`/`refused`),
  `failure`, `stop_reason`, `diagnosis`, `monitor`.

`Scripts/stage_worker.py`:

```powershell
python -B -m Scripts.stage_worker request.json
# request.json -> stdout: JSON-отчёт; exit 0 complete, 2 incomplete, 3 disk_full, 1 ошибка
```

- `write_group_request(request, path)`, `group_command(request_path, python=...,
  worker_module=...)`, `launch_group_process(...)` — прежний лёгкий запуск без
  монитора; `run_request(request, hooks=None)` — ядро worker с записью
  `result_path` и `progress_path`;
- Worker загружает только `Scripts.artifact_store`/runtime без
  `workflow_api`-стека и без torch до реального вызова модели (импорт
  `Scripts.types` и runtime сделаны лёгкими; тяжёлые загрузчики остаются в
  `_geometry_with_source`/`_wd_scores` на miss);
- `Scripts/optimizer_executor.py` принимает `low_ram` в `plan_series`/
  `run_series`; при `hooks` (фикстуры) сохраняется in-process путь 1.3, без
  hooks — реальные мониторимые процессы.

### SAM в группе

`comfy_processing.segment_frames` по умолчанию создаёт новый `SamWorker` на
каждый вызов, поэтому отдельный вызов на кадр перезагружал бы веса. Для
SAM-группы `run_group_request` создаёт один `_SamGroupSession` и передаёт его
`worker_factory` в `segment_frames`: первый кадр инициализирует один
`SamWorker` (одна загрузка модели), следующие кадры/действия группы вызывают
`worker.segment` уже загруженным worker'ом (меняется только
`worker.config` для валидации запроса), затем `worker.close()` освобождает
дочерний процесс до выхода группы. Это проверено лёгкой подменой именно
`SamWorker` (без тяжёлых весов), с прохождением реального пути
`segment_frames` → `PersistentCalculator._geometry_with_source` → store.

## API для 3.1–3.2

- **3.1 (Python/оптимизатор):** `CandidateExecutor.run_series(profiles, frames,
  mode='reuse'|'reuse_only'|'refresh', low_ram={...})`, где `limits` — словарь
  или `LowRamLimits`, `timeout` — секунды, `cancel` — `threading.Event` или
  callable. Смотреть `series['complete']`, `series['issues']` (причина
  `timeout`/`cancelled`/`disk_full`/лимит памяти и `diagnosis`),
  `series['groups'][i]['report']['monitor']` (фазы/пики/`containment`),
  `series['costs']`/`geometry_attempts`/`results`. Для повторного запуска после
  остановки достаточно нового `run_series(..., mode='reuse')` на том же store:
  готовые ключи reused, зависшие claim освобождены, незавершённые досчитаются.
  Для прямого планирования без worker: `plan_series(..., low_ram=...)`.
- **3.2 (ComfyUI Tag Folder):** использовать `SeriesRunner.plan` для
  предполётного плана (группы/фазы/отложенные вырезки), `SeriesRunner.run` с
  `cancel=threading.Event()`, `timeout`, `limits` и `worker_module` по
  умолчанию; `groups[].report['monitor']` даёт отчёт по фазам и причины
  остановки для UI; отмену передавать через `cancel`, не убивая чужие
  процессы. Старый граф без новых полей и `hooks` не менять; новые настройки
  графа и публикация workflow — отдельная задача 3.2.

### Пробелы 2.2

- Реальные тяжёлые веса Huge/SAM не загружались (2.3/2.4 и приёмка 4.x);
  проверка SAM шла через лёгкую подмену `SamWorker` на тех же вызовах API.
- Монитор выборочный: между сэмплами мгновенный пик не гарантирует жёсткий
  потолок; лимиты ОС/Job memory не выставляются.
- 3.1 (Python/оптимизатор) и реальные отчёты по RAM/диску на пилоте №3177
  остаются следующим задачам; ComfyUI-часть 3.2 реализована ниже.
- `result_path`/`progress_path` находятся во временном каталоге ОС; при полном
  заполнении того же диска запись отчёта тоже может не удаться — родитель
  диагностирует `worker_result_missing`/`disk_full` по доступным данным и не
  считает неполный результат готовым.

## Правила совместимости

Расписание не меняет существующие `computation_key` и не смешивает
несовместимые данные:

| Изменение | Совместимость / что пересчитывается |
|---|---|
| Только порог/правило/форматирование/фильтр | Raw WD/геометрия те же; меняются policy/text/экспорт; модели не вызываются |
| `confidence`, `classes`, `prompt`, `mask_threshold`, `min_mask_area_px`, `max_regions` | Меняется `geometry`-ключ соответствующего источника; зависимые вырезки — по новым пикселям |
| `padding`/`view_mode`/фон/`wd_view` | Геометрия того же источника сохраняется; меняются фактические пиксели вырезок и ключи `wd_crop`; WD только для новых ключей |
| Веса/словарь/preprocessor WD, адаптер/устройство/профиль модели | Меняется идентичность модели и ключи WD; геометрия может переиспользоваться |
| Другой YOLO/SAM-файл или другая идентичность | Другая группа модели (отдельная загрузка); одинаковые веса с разными confidence/query делят группу на одном уровне; разные SAM `settings` (backend/checkpoint/device) делят группу как несовместимый загрузчик |
| Остановка/отмена/таймаут/лимит RAM/disk_full | Дерево группы убивается до следующей группы; незавершённые claim освобождаются по `claim_owner`; готовые артефакты остаются reused, неполный результат не публикуется |
| Batch size, `cache_mode`, `low_memory_mode`, путь/перенос файла | Не входят в `computation_key`; инференс не требуется |
| Повреждённый артефакт/blob | `lookup` -> `invalidated/corrupt_artifact`; `reuse_only` не считает попаданием и не загружает модель; `reuse` пересчитывает только этот ключ |
| Каскад | Ключ child включает зависимость от parent; пустой родитель (`regions=[]`) -> `skipped/no_parent_regions`, вызов child не планируется |
| Варианты/кадры/потребители | Одинаковый ключ считается один раз; `consumers` и `shared` показывают всех потребителей; закрытые/чужие данные в план не попадают |
| Старый ComfyUI/CLI | Не меняются; новые поля/методы выбираются явно (3.x) |

Одинаковые пиксели (включая одинаковые вырезки из разных источников или
кадров) делят WD-артефакт по `pixel_identity`; разные пиксели/политики края
(`redistribute` fingerprint) не смешиваются. `reuse_only` на неполном кэше
возвращает `complete=false`, список `missing` и `deferred`, без скрытого
инференса и без успешного статуса.

## Проверки

```powershell
.venv/Scripts/python.exe -B -m unittest audit.test_low_ram_schedule -v
.venv/Scripts/python.exe -B -m unittest audit.test_low_ram_process -v
.venv-manager/Scripts/python.exe -m unittest audit.test_low_ram_monitor -v
.venv/Scripts/python.exe -B -m unittest `
  audit.test_inference_plan audit.test_artifact_store `
  audit.test_persistent_runtime audit.test_optimizer_executor -v
```

`audit/test_low_ram_process.py` (лёгкие реальные процессы через
`audit/low_ram_process_worker.py`, без весов) покрывает: отдельные PID на
группы и отсутствие перекрытия/повторных загрузок, фазы `prepare/load/
inference` в отчёте монитора, очистку дерева после каждой группы, отказ до
старта без запуска процесса, таймаут и отмену с очисткой worker+grandchild и
возобновлением без ожидающих claim, сохранение опубликованного при отмене,
симуляцию `ENOSPC` на публикации с возобновлением и без повторной детекции,
отказ при подмене пути/хеша кадра до работы модели, остановку по лимиту
памяти с очисткой дерева, и один `SamWorker` на все кадры/действия SAM-группы
через реальный `segment_frames`/`worker_factory` (лёгкая подмена `SamWorker`).

`audit/test_low_ram_schedule.py` покрывает:

- объединение одинаковых ключей и общую WD-стадию full+crop;
- смену confidence/classes/prompt/SAM-модели, группировку по модели;
- отложенные вырезки и каскад с пустым/непустым родителем без загрузки сетей;
- холодный потоковый прогон на трёх кадрах: порядок YOLO→SAM→WD, одна группа
  на модель, отсутствие перекрытия и повторной детекции, совпадение повторов;
- `reuse`, `reuse_only` (полный и неполный кэш), `refresh` стадии/вырезок,
  повреждённый артефакт, padding (только новые вырезки);
- `CandidateExecutor.plan_series/run_series`: совпадение `evidence_ref`,
  `merged_tags`, `geometry`, `regions`, `parity` с существующим `run()` через
  `reuse_only`, нулевые вызовы на полном кэше, refresh через executor;
- запрос группы без пикселей и запуск группы в отдельном процессе
  (`Scripts.stage_worker`), когда все действия уже в кэше: `pid` другой,
  счётчики нулевые.
