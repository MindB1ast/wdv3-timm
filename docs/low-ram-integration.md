# Подключение режима Low RAM: Python, очередь оптимизатора и 3.2

Задача `add-low-ram-stage-scheduling` 3.1. Режим выбирается **явно**:
`schedule="frame"` (по умолчанию, прежнее поведение) или
`schedule="staged_cpu"` (общий план по моделям, группы в отдельных
процессах через интерфейс `SeriesRunner`/`ProcessGroupRunner` из 2.2).
`staged_cpu` требует `low_memory_mode=true`, постоянного хранилища
`ArtifactStore` и работает на CPU. Настройка `schedule`, `low_memory_mode`
и лимиты не входят в ключи модельных/политических артефактов
(`Scripts.inference_plan.RESOURCE_FIELDS`), поэтому переключение режима
переиспользует совместимые расчёты.

## Общие параметры и проверки

`Scripts/low_ram_mode.py` (только стандартная библиотека; его можно
импортировать в Manager без torch/PIL/numpy):

- `normalize_schedule(schedule="frame", low_memory_mode=True)` — допустимы
  только `frame` и `staged_cpu`; `staged_cpu` без `low_memory_mode=true`
  отклоняется до чтения данных/загрузки моделей.
- `normalize_limits(reserve_mib=768, tree_limit_mib=4608, poll_seconds=0.25)`
  — неотрицательный целый резерв, положительный целый лимит дерева,
  положительный конечный интервал опроса.
- `schedule_settings(options=None, *, request=None)` — читает поля из
  `options` или запроса (расхождение — ошибка), возвращает
  `{schedule, low_memory_mode, limits}`.

`comfy_config.validate_config` принимает `schedule`, `reserve_mib`,
`tree_limit_mib`, `poll_seconds` в `options` и проверяет их; старые пресеты
без этих полей валидны и означают `frame`.

## Python BatchTagging (`Scripts/main.py`, `Scripts/configs.py`)

`ScriptOptions` дополнен полями в конце (порядок старых полей сохранён):
`schedule`, `low_memory_mode`, `cache_mode`, `cache_dataset_root`,
`cache_refresh`, `reserve_mib`, `tree_limit_mib`, `poll_seconds`.

Для `schedule="staged_cpu"` `BatchTagging` до загрузки моделей проверяет:
`low_memory_mode=true`, непустой существующий `cache_dataset_root` (папка
датасета; суффикс `.wdv3` нормализуется), `cache_mode` из
`reuse`/`reuse_only`/`refresh`, лимиты. `ImageFolder` должен находиться
внутри `cache_dataset_root`; кадры адресуются относительными POSIX-путями
с SHA-256. Локальные комплекты WD/YOLO/SAM обязательны (скачивания в
`staged_cpu` не выполняются; при отсутствии файлов — ошибка до стадии).

`Scripts/low_ram_batch.py` строит ленивый `inference` (WD, YOLO, при
наличии SAM из `sam_config`) и `options`, запускает
`comfy_persistent_runtime.SeriesRunner` (один процесс группы на модель,
если не переданы тестовые hooks) с лимитами, затем собирает прежние
`DetailedResult`/`MergedResult`, вызывает прежние `_postprocess_result`,
`_report_image`, `_save_batch_results` и возвращает те же два списка.
Полный кэш даёт ноль вызовов моделей; `reuse_only` на неполном кэше
бросает `StagedBatchError`, не публикуя частичный результат. При отмене/
остановке завершённые артефакты остаются в store для продолжения.

Для `sam_config` Python-ветка `staged_cpu` также создаёт совместимый
`RegionRunExport` (`region_runs/<run_id>`): канонический кадр, маски
`images/<image_id>/mask-N.png`, `record.json` с `detailed`/`merged`/
`orientation`/`source_sha256`, `manifest.json` со статусом `complete`.
Геометрия, `mask_sha256`, `view` (включая fingerprint, пересчитанный по
сохранённой геометрии), теги, владельцы и `merged_tags` совпадают с
legacy `run_sam_batch` на той же фикстуре; работают `load_region_record`,
`saved_region_input` и `retag_saved_region`, копирование экспорта и
повторный запуск из полного кэша (без вызова SAM/WD). `tagging_fingerprint`
строится по сохранённой в evidence идентичности модели персистентного
хранилища, а не по загруженному в родителе `RegionTagger.identity()`,
поэтому его значение отличается от legacy-записи, но стабильно между
запусками и режимами одного плана; `diagnostics` содержит
`sam_batch_metrics`, без счётчиков исходного SAM-воркера.

## Явный low-RAM загрузчик в реальном group worker

`comfy_persistent_runtime.PersistentCalculator._wd_scores` выбирает
загрузчик по доверенному `options.schedule` из group request:
`schedule="staged_cpu"` вызывает `Scripts.tagger_resources.load_tagger_low_ram`
(метаданные + `load_network_low_ram`: мета-модель timm и проверка
заголовка safetensors до чтения данных, затем `assign=True`), а
`frame` по умолчанию сохраняет прежний копирующий `load_tagger`/
`load_network` вместе с поддержкой смешанных dtype/int-буферов.
`load_tagger_low_ram` не принимает `backend` из запроса/настроек:
используется платформенный default (`pread` на Windows, `mmap` иначе),
а при отсутствии backend-параметра у `safetensors.torch.load_file`
вызывается отказ до создания весов/модели, без скрытого fallback на
`read_bytes`/обычный загрузчик. `workflow_api._staged_settings`
дополнительно отклоняет клиентский `backend` в options/request и
не-CPU `compute`/`settings.device` для `staged_cpu`.

## Python workflow API / CLI (`Scripts/workflow_api.py`, `scripts/workflow_cli.py`)

`plan(request)` и `execute(request, *, hooks=None, cancel=None)` понимают
`schedule`/`low_memory_mode`/лимиты в `request["options"]` или в
`request` (согласованность проверяется). При `staged_cpu`:

- `plan` строит общий план `SeriesRunner`, возвращает `entries`, `ready`,
  `groups`, `deferred`, `estimated_calls`, `limits`, `plan`; инференса нет.
- `execute` исполняет `SeriesRunner.run(..., assemble=True)` с
  `ArtifactStore` запроса, сохраняет идемпотентную операцию
  `operation_id`/`manifest`, возвращает `entries` (`status`, `evidence_ref`,
  `actions`), `plan`, `groups`, `costs` (`model_calls`/`geometry_attempts`),
  `counters`, `issues`, `complete`, `schedule`, `limits`.
- `cancel` — callback без аргументов, передаваемый в `SeriesRunner`/монитор;
  `cache_mode="off"` для `staged_cpu` отклоняется (нужно постоянное
  хранилище). `reuse`/`reuse_only`/`refresh` поддержаны.
- Ошибка/остановка оставляет только проверенные артефакты; повтор с тем же
  `operation_id` или новым id переиспользует store.

## Очередь оптимизатора

- `manager.optimizer_queue.LocalWorker` получил необязательные
  `schedule="frame"`, `low_memory_mode=True`, `reserve_mib=768`,
  `tree_limit_mib=4608`, `poll_seconds=0.25`. Проверка — через
  `Scripts.low_ram_mode` (импорт внутри `__init__`, Manager не тянет
  тяжёлые библиотеки). Для `staged_cpu` требуется `device="cpu"`,
  `low_memory_mode=true`; значения входят в `worker.settings` и
  `worker.identity`, то есть уже поставленную серию нельзя молча
  перевести на другое расписание/лимиты. Схема БД и права не менялись.
- `Scripts/optimizer_queue_worker._execute` по-прежнему сначала проверяет
  доступ к каталогу/выдаче, активный `optimizer_dispatches`, SHA-256
  байтов кадров через `verify_search_input` и версии; только затем лениво
  импортирует `CandidateExecutor`. Для `staged_cpu` быстрый план
  использует `plan_series`, а исполнение — `CandidateExecutor.run_staged`:
  один общий `SeriesRunner`-план, группы в изолированных процессах с
  лимитами; в квитанцию попадает `frames` результата кандидата (формат
  прежний для памяти/отчёта), `costs.model_calls` из фактической работы
  серии (общая работа считается один раз), `schedule="staged_cpu"`,
  `series` с планом/группами. Повтор кандидата на полном кэше даёт
  нулевые `model_calls`.
- `CandidateExecutor(..., schedule=..., low_memory_mode=..., reserve_mib=...,
  tree_limit_mib=..., poll_seconds=...)` хранит режим/лимиты; `run_series`
  передаёт их в `SeriesRunner` через `low_ram` (совместимо с интерфейсом
  2.2) и явный `options={"schedule": self.schedule}` в group request,
  `run_staged` возвращает run-совместимый отчёт. Прямой вызов
  `run_series` по-прежнему поддерживает несколько профилей и считает
  общие стадии один раз. `optimizer_versions.observed_versions` включает
  новые модули Low RAM в code digest.
- Бюджет: резервирование `attempt_seconds`/`max_attempts`/`max_candidates`
  остаётся в `OptimizerQueue` до выдачи; staged-воркер не обходит лимиты.
  Восстановление: прежние `reconcile`/квитанции/fencing и `ArtifactStore`
  переиспользуют завершённые стадии после обрыва; менять часть расписания
  в существующей серии нельзя из-за `worker_digest`/request digest.
  Закрытая часть выборки в очередь/воркер не передаётся; раскрытие после
  постановки блокирует выдачу прежним механизмом.
- Граница группировки: `OptimizerQueue.advance` выдаёт ровно одного
  кандидата за dispatch (одна попытка/квитанция/бюджетное резервирование
  на кандидата). Несколько вариантов профиля в одном вызове объединяет
  только `CandidateExecutor.run_series` (через общий `SeriesRunner`-план);
  в очереди каждый кандидат запускает свой `run_staged(profile)` и платит
  за попытку отдельно, но общие стадии/геометрия/маски/WD-оценки
  переиспользуются через общий `ArtifactStore`, поэтому повторный
  кандидат на полном кэше даёт `model_calls=0` и не публикует повторную
  работу. Квитанция хранит фактические `costs.model_calls` серии (работа
  считается один раз на реально вычисленную стадию), а не сумму по
  вариантам; двойного списания model_calls или attempt-usage нет.

## Как подключать в 3.2 (ComfyUI Tag Folder)

1. В `WDV3 Tagging Settings` / опции Tag Folder добавить поля
   `schedule` (`frame` по умолчанию, `staged_cpu`), `reserve_mib`,
   `tree_limit_mib`, `poll_seconds` в конец существующих виджетов/options и
   прокинуть их в пресет/`comfy_config.validate_config` (валидация уже
   принимает). Старые графы без полей должны читаться как `frame`; не
   менять порядок прежних полей и `low_memory_mode`.
2. Для `staged_cpu` до тяжёлых стадий проверить: `low_memory_mode=true`,
   постоянное хранилище (`cache_dataset_root`/`.wdv3`, `cache_mode != off`),
   отсутствие заранее загруженного несовместимого ресурса в процессе
   ComfyUI, и показать причину без скрытого перехода на `frame`.
3. В `comfy_processing.tag_folder`/новой ветке Tag Folder не запускать
   старый покадровый цикл `cached_evidence`: построить `inference` из
   выбранных WD/YOLO/SAM (аналогично `CandidateExecutor._resources`/
   `low_ram_batch.build_staged_inference`) и вызвать `SeriesRunner` с
   `ArtifactStore` из `cache_dataset_root` либо новый
   `workflow_api.plan/execute` с `options.schedule="staged_cpu"` и
   `limits`. Родительский процесс не должен держать веса.
4. План/прогресс/отчёт: отдавать пользователю `plan`
   (`groups`/`deferred`/`estimated_calls`), текущую стадию/группу,
   итоговые `costs`, `counters`, `issues`, `monitor`/`stop_reason`.
   Отмена — передать callback в `SeriesRunner.run(cancel=...)` (он убивает
   дерево группы) и сохранить завершённые артефакты; повторный запуск
   использует store. Для живого прогресса по группам/фазам в 3.2 нужен
   колбэк из `ProcessGroupRunner`/`SeriesRunner` (сейчас есть только
   `progress.json` внутри группы и итоговые отчёты групп) — это недостающая
   связь, не менять её в 3.1.
5. Для ComfyUI `WDTaggingOptions` также обновить схему виджетов/снимок
   пресета в 3.2; в 3.1 графы и UI не изменялись.

## Недостающие связи / ограничения

- 2.2 (`SeriesRunner`/`ProcessGroupRunner`/`stage_worker`) — внешний
  интерфейс; в 3.1 использован его текущий контракт (`limits`, `cancel`,
  `worker_module`, готовый отчёт группы). Реальный процессный путь
  проверяется тестами 2.2 и сквозным `advance` 3.1; здесь также
  проверены лёгкие обвязки с hooks и подменой исполнителя.
- У `workflow_api.execute` появился `cancel`, но живого callback прогресса
  и промежуточного отчёта до конца группы нет.
- Тяжёлые реальные веса (Huge/SAM 3.1) в 3.1 не запускались; проверки
  только на крошечной локальной timm-модели, fake SAM worker, синтетических
  изображениях и фикстурах. `tagging_fingerprint` Python staged SAM
  строится по персистентной идентичности модели (см. выше), а не по
  загруженному в родителе `RegionTagger`.

## Тесты

```powershell
.venv/Scripts/python.exe -B -m unittest `
  audit.test_low_ram_integration audit.test_low_ram_acceptance `
  audit.test_low_ram_schedule audit.test_low_ram_loaders `
  audit.test_tagger_resources audit.test_optimizer_queue `
  audit.test_optimizer_executor audit.test_workflow_api `
  audit.test_inference_plan audit.test_comfy_config `
  audit.test_sam_pipeline audit.test_low_ram_process -v
```

`audit/test_low_ram_integration.py` покрывает: валидацию расписания/лимитов
и исключение их из policy-ключей; `workflow_api` staged plan/execute,
полный кэш без вызовов, `reuse_only` отказ, отказ без low_memory_mode/
хранилища, отказ клиентского `backend` и не-CPU `compute`; Python
`BatchTagging` staged с локальной фикстурой и hooks (два кадра, YOLO→WD,
повтор из кэша без вызовов, `reuse_only` отказ); оптимизатор — серию из
`full`/`regional`/`repeat`, однократный учёт общих вызовов (2 YOLO + 4 WD),
`run_staged` с нулевыми вызовами на кэше, проверку `LocalWorker`
(лимиты/identity/ошибки), ветку `optimizer_queue_worker._execute` для
`staged_cpu` с сохранением проверки доступа/выдачи/бюджетного
резервирования и передачу `schedule` в group request.

`audit/test_low_ram_acceptance.py` (лёгкая приёмка 3.1 без тяжёлых
весов) покрывает: реальный group request через `_wd_scores` на крошечной
локальной timm-модели (`mobilenetv3_small_050`) — `staged_cpu` вызывает
`load_tagger_low_ram` при падении обычных `load_tagger`/`load_network`,
загрузка один раз на 2 кадра, совпадение баллов с `frame`, полный кэш
без запроса/загрузчика, отказ без safetensors backend до чтения весов,
отсутствие `backend` в сигнатуре; Python `BatchTagging` с `sam_config`
и `staged_cpu` — совпадение с legacy `RegionRunExport` по detailed/
merged/record/каноническому кадру/маскам/view fingerprint, работа
`load_region_record`/`saved_region_input`/`retag_saved_region`, перенос
экспорта, повтор из кэша без SAM-воркера; реальный `OptimizerQueue.advance`
на двух кандидатах `staged_cpu` через настоящий worker-процесс и
`ProcessGroupRunner` (холодный первый кандидат, второй без вызовов
моделей, `series.groups=[]`), восстановление после обрыва менеджера и
до-квитанционного обрыва с однократным учётом, границы `max_attempts`/
`max_candidates`, запрет закрытой выборки и повторная проверка после
раскрытия до создания store. Проверено 51+14+13+8 тестов (наборы
`low_ram_integration`/`acceptance`/загрузчики/очередь/исполнитель/
workflow API/план/конфиг; `sam_pipeline`; `low_ram_process`) — все зелёные.
