# Проверка эквивалентности frame/staged_cpu и отказа SAM · 18 декабря 2026

Задача `add-low-ram-stage-scheduling` 4.2. Независимая лёгкая проверка:
`audit/test_low_ram_parity.py`. Задача 4.1 (копия №3177) выполнялась
параллельно другой сессией; её файлы, рабочая копия №3177, тяжёлые веса,
рабочие данные, сеть, фоновые серверы и коммиты здесь не использовались.
**Этот отчёт не является доказательством поведения реальных Huge/SAM 3.1
или реального датасета**: проверены механика расписания, загрузчиков,
хранилища, экспорта и обработки отказа на маленькой воспроизводимой
фикстуре.

## Фикстура и границы

- Платформа: Windows AMD64, CPU; все тесты запущены последовательно,
  временные каталоги в `temp/` удаляются автоматически.
- Кадры синтетические RGB: для сравнения путей — два `24×18` кадра
  (`frame-a.png`, `frame-b.png`) с разными цветами и фигурами; для
  отказа/новой вырезки — два `12×10` кадра.
- WD — настоящая маленькая локальная timm-модель `mobilenetv3_small_050`
  в формате `local-dir` (`config.json`, `selected_tags.csv`,
  `preprocess.json`, `model.safetensors`). Вес файла 2 337 152 байта,
  SHA-256 начинается с `8eb9f1c13d5891d1`; инициализация
  детерминирована seed `20261218` в `torch.random.fork_rng()`. Метки:
  `bright`, `dark`, `ribbon` (general) и `safe` (rating).
- SAM — существующий детерминированный JSONL-фикстурный воркер
  `audit/fake_sam_worker.py` через настоящий `SamWorker`/`segment_frames`;
  реальные веса SAM 3.1 не загружались. Для отказа воркер получает имя
  checkpoint `native_oom` и принудительно завершается с сообщением
  `memory allocation of 2097152 bytes failed`.
- YOLO — детерминированный hook/фиктивная модель, возвращающая bbox
  `[1, 1, w-1, h-1]`; реальные веса YOLO не загружались.
- Правила владельцев/дополнений: `body.only_from_source=["bright"]`,
  `body.add_tags_to_region={"body_mark": 0.8}`,
  `sam_eyes.remove_tags_from_full=["dark"]`,
  `sam_eyes.add_tags_to_region={"eye_mark": 0.9}`; второй SAM-источник
  `empty` с промптом `nothing` даёт законную пустую детекцию.
- Реальные пути: `PersistentCalculator`, `SeriesRunner`, `ArtifactStore`,
  `ProcessGroupRunner`/`LowRamMonitor`/`stage_worker`, legacy Python
  `BatchTagging`/`run_sam_batch`, staged Python `BatchTagging`/
  `run_staged_batch`, `RegionRunExport`, `saved_region_input`/
  `retag_saved_region` и настоящие загрузчики WD `load_tagger` (frame) и
  `load_tagger_low_ram` (staged_cpu).

## Проверенные свойства

### 1. Frame vs staged_cpu на холодных раздельных хранилищах

`test_frame_vs_staged_cold_separate_stores_scores_tags_geometry_owners_masks`
запускает один inference-профиль с `schedule="frame"` в
`ArtifactStore(frame-store)` и с `schedule="staged_cpu"` в
`ArtifactStore(staged-store)`; оба хранилища созданы с нуля, общие
артефакты между ними не переиспользуются. Сравнивались:

- сырые WD-оценки полного кадра и всех регионов — максимальная
  абсолютная разница **0,0** на **106** числовых листьях (тест допускает
  `≤ 1e-5`; запас design-допуска соблюдён);
- счётчики и группы: в обоих режимах одинаковые группы `yolo`, `sam`,
  `wd` (один SAM-воркер на общий model group), `wd_load=1`,
  `wd_inference=6`, `yolo_inference=2`, `sam_inference=4`;
- теги, caption/taglist, `decisions`, `raw_scores`, `provenance` и
  `merged_tags` после `apply_filters` — совпали с допуском `1e-5`;
- геометрия (bbox, `image_size`, регионы, `view`, fingerprint),
  `mask_sha256` и побайтово декодированные `mask_png` (SAM) — совпали;
  канонический кадр (`image_png`) и `source_settings` совпали;
- привязка владельцев: `bright` в итоге принадлежит `body:0`
  (`source full` отклонён с `owned_by_other_sources`, `source body`
  принят как `merged`), `remove_tags_from_full` для `dark` отклоняет
  полный кадр с `remove_from_full`, `body_mark=0.8` имеет
  `manual_rule/body:0`, `eye_mark=0.9` — `manual_rule/sam_eyes:0`;
- законная пустая детекция `empty` даёт `[]` и не является отказом.

### 2. Совпадение legacy frame и staged_cpu экспорта SAM

`test_frame_vs_staged_legacy_sam_export_parity` сравнивает
`BatchTagging(schedule="frame")` (legacy `run_sam_batch` с
`RegionRunExport`) и `BatchTagging(schedule="staged_cpu")` (холодное
`.wdv3`-хранилище, низкоуровневый `load_tagger_low_ram`; обычные
`load_tagger`/`load_network` принудительно запрещены в тесте). Для
обоих кадров совпали с допуском `1e-5`: `DetailedResult`, `MergedResult`,
`record.json` (`detailed` без `tagging_fingerprint`), `orientation`,
`canonical_sha256`, `merged`; побайтово совпали `canonical.png` и файлы
`mask-N.png`; `manifest.json` имеет `status=complete` и одинаковые
`sources`. Проверены `load_region_record`, `saved_region_input` с
`RegionViewConfig("mask")` и `retag_saved_region`: geometry сохраняется,
fingerprint новой view меняется, исходная маска не изменяется.
Владельцы и ручные метки в экспортированных регионах совпадают.

Известные и ранее задокументированные отличия метаданных (не
вычислительного результата): `tagging_fingerprint` в staged строится по
персистентной идентичности модели и поэтому численно отличается от
legacy-значения (оба — стабильные 64 hex); `record.json` в staged
содержит `sam_batch_metrics`, но не счётчики исходного SAM-воркера;
`manifest.settings.options`/`sam` отражают разные пути запуска.

### 3. YOLO успешно → SAM принудительно прерван → продолжение без YOLO

`test_yolo_succeeds_sam_failure_diagnostic_and_resume_without_yolo_repeat`
использует настоящий `ProcessGroupRunner` с монитором и отдельным
процессом-воркером (тестовый модуль `audit.test_low_ram_parity` как
`worker_module`, хуки WD/YOLO, настоящий JSONL SAM-путь).

Первый запуск:

- план групп: `yolo`, `sam`, `wd`; YOLO-группа завершилась успешно,
  опубликованы 2 `yolo_geometry` артефакта, hook вызван 2 раза;
- SAM-группа завершилась `status=failed`, `complete=false`,
  `ok=false`, `failure=worker_failed`, `returncode=2`; оба действия
  имеют `status=failed`, `reason=SamWorkerError`, в первом
  `detail` содержит `SAM worker ran out of memory ... memory allocation`;
  второй использует уже закрытую сессию и сообщает `SAM worker is
  unavailable`. В `issues` есть запись группы с `reason=worker_failed`,
  `diagnosis`, `failure`, `status` и списком failed-действий с тем же
  диагностическим текстом;
- отказ **не стал пустой детекцией**: ни один SAM-ключ не имеет
  `status=reused`, артефакт с `regions=[]` не создан, evidence не
  опубликован; WD-группа не запускалась;
- **наблюдение:** верхнеуровневое поле `diagnosis` группы равно общему
  `worker_failed`; конкретная причина OOM доступна в
  `report.actions[].reason/detail` и `issues[].actions[].detail`.
  Функционально диагностика сохранена, но отдельного
  `diagnosis`-текста OOM на уровне группы нет.

Продолжение с тем же store и исправным fake-SAM (флаг отказа снят):

- в новом плане только группы `sam`, `wd`; YOLO-действия `reused`, их
  `artifact_id` не изменились;
- журнал продолжения не содержит вызовов YOLO; `yolo_inference=0`;
- `complete=true`, `sam_inference=2`, `wd_inference=6`; у обоих кадров
  появились `ornament`-регионы с mask_blob (по одному, не пусто) и
  полные evidence-ссылки.

### 4. Выборочный пересчёт новой вырезки

`test_new_crop_is_recomputed_selectively_without_repeating_full_or_geometry`
на холодном store с хуками WD/YOLO сначала считает базовый вариант
(2 кадра: 2 `wd_full` + 2 вырезки; hook даёт 4 вызова WD/4 входа и 2
вызова YOLO). Затем тот же store получает вариант с
`wd_view: redistribute, padding=2px`:

- план содержит только группу `wd` с **двумя новыми** `wd_crop`-ключами
  (по одному на кадр); старые crop-ключи не пересчитываются;
- `yolo_geometry` и `wd_full` имеют статус `reused`, их `artifact_id`
  не изменились; в продолжении 0 вызовов YOLO и 2 вызова WD (2 входа),
  `wd_load`/старые артефакты не пересчитаны;
- новые view имеют `edge_policy=redistribute`, `padding_value=2`,
  другие `crop_bbox` и fingerprint; старые артефакты сохранены;
- повтор нового варианта на полном кэше даёт `groups=[]` и 0 вызовов.

## Регрессии и strict

Запущено последовательно:

```powershell
.venv/Scripts/python.exe -B -m unittest `
  audit.test_low_ram_parity audit.test_low_ram_integration `
  audit.test_low_ram_acceptance audit.test_low_ram_schedule `
  audit.test_low_ram_loaders audit.test_low_ram_monitor `
  audit.test_low_ram_process audit.test_tagger_resources `
  audit.test_optimizer_queue audit.test_optimizer_executor `
  audit.test_workflow_api audit.test_inference_plan `
  audit.test_comfy_config audit.test_sam_pipeline -v
```

Результат: **106 тестов, OK** (179,771 с); отдельно
`audit.test_low_ram_parity` — 4 теста, OK (51,572 с).
`openspec validate add-low-ram-stage-scheduling --strict` — valid.

## Ограничения и отклонения

- Реальные веса Huge/SAM 3.1, реальный YOLO, реальный датасет и
  память/время №3177 не проверялись; это зона 4.1 и отдельных замеров
  2.3–2.4. Совпадение тегов/масок на случайной крошечной модели
  доказывает эквивалентность механики, но не качество и не пики памяти.
- Найденные отличия/наблюдения: staged `tagging_fingerprint` и
  `diagnostics` по составу полей отличаются от legacy (см. выше);
  верхнеуровневый `diagnosis` ProcessGroupRunner при ошибке действия
  равен `worker_failed`, а детальный OOM-текст лежит в действиях/issue.
  Других расхождений на завершённых ветках лёгкой фикстуры не
  обнаружено; отказ SAM не маскируется под пустую детекцию.
- 4.1 остаётся отдельной задачей; при сверке с её реальными
  результатами эти лёгкие выводы не заменяют реальный прогон.
