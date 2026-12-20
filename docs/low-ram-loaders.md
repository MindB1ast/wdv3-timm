# Низкопамятные загрузчики весов (`Scripts/low_ram_loaders.py`, `Scripts/tagger_resources.py`)

Задачи `add-low-ram-stage-scheduling` 2.3 и 2.4. Модули не меняют точность
вычислений: WD Huge остаётся FP32, SAM 3.1 загружается в FP32 из исходного
BF16-checkpoint (исходные файлы весов не изменяются).

## Загрузчик WD: обычный путь и явный Low RAM путь

`Scripts.tagger_resources.load_network(target)` сохранён для обычных профилей
в прежнем виде: строит timm-сеть на CPU, читает state и делает обычный
`load_state_dict` с приведением к dtype модели. Смешанные типы в checkpoint и
целочисленные буферы (`int64` и т. п.) продолжают поддерживаться; никаких
требований F32/meta к старым профилям нет.

Явный низкопамятный путь — отдельная функция
`Scripts.tagger_resources.load_network_low_ram(target, *, backend=None)`:

1. Требует `model.safetensors` и **до чтения весов** проверяет, что
   установленный `safetensors.torch.load_file` имеет явный параметр
   `backend` (`require_safetensors_backend(backend)`). При старой версии API
   или неверном backend — `RuntimeError`/`ValueError` без fallback на
   `load_bytes`/`read_bytes` и без молчаливого mmap; сеть на meta ещё не
   строится.
2. Строит сеть timm на `torch.device("meta")` — без случайной CPU-инициализации
   второй копии параметров.
3. Проверяет заголовок safetensors **до чтения данных**:
   `Scripts.low_ram_loaders.validate_assign_safetensors(checkpoint,
   expected=network.state_dict(), parameters=...)` — ключи, формы и dtype
   должны точно совпадать с моделью; все параметры — F32, ожидаемые
   не-параметрические буферы (например, `I64`) допускаются при точном
   совпадении dtype. Несовместимость даёт `ValueError` с диагнозом до
   тяжёлого выделения; fallback на копирующую загрузку отсутствует.
4. Читает state через `load_weight_state(path, backend=effective)` с явным
   backend (`pread` по умолчанию на Windows, `mmap` на остальных платформах;
   либо переданный `pread`/`mmap` для изолированного сравнения) и делает
   `load_state_dict(state, strict=True, assign=True)`, после чего проверяет:
   нет `meta`-параметров/буферов, все параметры CPU FP32. Тензоры передаются
   модели по ссылке, без клонирования (`data_ptr` сохраняется).

`load_weight_state(path, *, backend=None)`:

- без `backend` — прежнее поведение (Windows: `pread` при наличии параметра,
  иначе байтовое чтение для старых API; вне Windows — обычный
  `safetensors.torch.load_file(path)`);
- с явным `backend="pread"` или `"mmap"` — только соответствующий backend;
  при отсутствии параметра `backend` в API — отказ до чтения, без
  `read_bytes` и без подмены на другой backend.

Лёгкий `Scripts/low_ram_loaders.py` не импортирует torch/timm при импорте:
`safetensors_header(path)` читает только JSON-заголовок (metadata, dtypes,
shapes, data_offsets, проверка усечения); `validate_fp32_safetensors`
(строгий all-F32) и `validate_assign_safetensors` (точные dtype модели,
F32-параметры, допустимые int-буферы) проверяют полноту до чтения данных.

## SAM 3.1: факты о dtype и загрузке

Установленный `models/sam3/model.safetensors`: 1 680 935 372 байт файла,
1 680 752 748 байт данных, **1468 тензоров BF16** — фактический dtype берётся
из заголовка safetensors отдельно от `config.json` (в этом checkpoint
`config.dtype=bfloat16`; tiny-фикстура с `config.json` float32 и файлом BF16
проверяет, что расхождение фиксируется отдельно). `TransformersSam3Backend`
передаёт `dtype=torch.float32`; целевой FP32-модели нужно
3 361 505 496 байт параметров (840 376 374 элемента) плюс буферы и runtime.

Установленный Transformers 5.22.1 поддерживает ленивую инициализацию:
`Sam3Model` создаётся на `meta`, ключи/формы 1468/1468 совпадают с
checkpoint; `from_pretrained` читает safetensors срезами (`pread` на
Windows), а `HF_DEACTIVATE_ASYNC_LOAD=1` отключает параллельную материализацию
срезов (последовательная загрузка). Доступны раздельные компоненты:
`get_vision_features`, `get_text_features`, `forward(vision_embeds=...,
text_embeds=...)`, субмодули `vision_encoder`, `text_encoder`,
`text_projection`, `geometry_encoder`, `detr_encoder`, `detr_decoder`,
`mask_decoder`, `dot_product_scoring`. На крошечной случайной SAM-фикстуре
(не реальные веса) проверены загрузка FP32 из BF16-файла и раздельные
компонентные вызовы; реальный полный прогон остановлен ограничителем до
загрузки (см. [отчёт замеров](verification/low-ram-loaders.md)). Точность FP32
не снижалась; BF16-инференс не предлагается и не измерялся.

## Аудит и воспроизведение

`audit/low_ram_weights.py` запускает каждый тяжёлый worker один раз под
`LowRamMonitor` с `reserve_mib=768`, `tree_limit_mib=4608`, `poll_seconds=0.1`,
офлайн-флагами, одним кадром `target.jpg` (SHA-256
`2c86257a…51c49c`), без автоматического повтора после остановки защитой.
Worker пишет метки фаз в файл, оркестратор переключает фазы
`monitor.set_phase(name)`; отчёты и `progress.json` сохраняются в рабочем
каталоге вне репозитория.

Команды (из корня, `.venv/Scripts/python.exe`):

```powershell
python -B -m audit.low_ram_weights fixture-mmap --work WORK --out REPORT.json
python -B -m audit.low_ram_weights fixture-huge --work WORK --out REPORT.json
python -B -m audit.low_ram_weights huge-pread  --work WORK --out REPORT.json
python -B -m audit.low_ram_weights huge-mmap   --work WORK --out REPORT.json
python -B -m audit.low_ram_weights sam-import  --work WORK --out REPORT.json
python -B -m audit.low_ram_weights sam-full    --work WORK --out REPORT.json
```

`huge-*` копирует в `WORK` один кадр и сохранённый `wd_full` artifact
(`697daa31…aec19`, stage `wd_full`, пилотная попытка
`ef775fc8…d858`) из временного пилота №3177; исходные данные не изменяются.
`fixture-huge` явно помечен как `controlled synthetic tiny FP32 fixture; NOT a
real Huge run`.

### Подключение к 2.2

Для изоляции тяжёлой стадии используйте существующий
`LowRamMonitor(LowRamLimits(reserve_mib=768, tree_limit_mib=4608))`:

- `handle = monitor.start(command, phase="import", cwd=..., env=offline_env,
  stdout=log, stderr=STDOUT)`;
- при метках прогресса дочернего worker вызывайте `monitor.set_phase("load")`,
  `monitor.set_phase("inference")` (постоянное переключение) или
  `with monitor.phase("load"):` на границе вызова;
- `code = handle.wait(timeout=..., cancel=event)`; таймаут/отмена/предел
  останавливают только своё дерево; `monitor.report()` даёт `status`,
  `stop_reason`, `diagnosis`, пики private/RSS, минимум доступной RAM и фазы;
- для Huge/тяжёлой стадии вызывайте явно
  `Scripts.tagger_resources.load_network_low_ram(target)`; обычные профили
  продолжают использовать `load_network(target)`; `backend` не передавайте в
  рабочем коде;
- `progress` worker-файла сохраняет завершённые фазы и данные проверки даже
  при остановке на следующей фазе; неполный результат модели не считается
  успешным.

## Тесты

```powershell
.venv/Scripts/python.exe -m unittest `
  audit.test_low_ram_loaders audit.test_low_ram_sam_fixture `
  audit.test_tagger_resources audit.test_low_ram_monitor -v
```

Покрыто: заголовок/усечение/несовпадение dtype и ключей, `assign=True` без
копии и отказ до чтения state, выбор backend и равенство pread/mmap на
фикстуре, отсутствие/несовпадение config и фактического BF16-dtype tiny SAM,
FP32-загрузка и раздельные компоненты tiny SAM, а также контракты
LowRamMonitor.
