# Контроль памяти Low RAM (`Scripts/low_ram_monitor.py`)

Задача `add-low-ram-stage-scheduling` 2.1. Модуль — лёгкая обёртка над одним
дочерним деревом процессов: проверяет резерв физической RAM до старта и во
время работы, останавливает только собственное дерево при нарушении, считает
время и пики по фазам и возвращает отчёт. Он не загружает модели, не пишет в
БД/кэш/графы и не трогает чужие процессы. Зависимости — стандартная библиотека
Python и `psutil` (импортируется лениво).

## Единицы и метрики

- Внутри и в отчёте память — **байты** (`*_bytes`).
- Настройки — в **МиБ**, где `1 МиБ = 1024 * 1024 = 1 048 576` байт. Это не
  десятичные мегабайты. Время — секунды (`time.perf_counter`).
- Windows: `tree_metric="private"` по умолчанию. `private` — private commit
  bytes (`psutil.Process.memory_info().private`), `rss` — working set
  (`memory_info().rss`). Они считаются и показываются раздельно; оба
  обязательны. Лимит по умолчанию применяется к `private`.
- Linux: `tree_metric="rss"` по умолчанию. `rss` — сумма RSS процессов
  дерева (`memory_info().rss`, обязательна). `private` — сумма USS (Unique
  Set Size) из `memory_full_info().uss`, если ядро/права позволяют его
  прочитать; иначе `private` в отчёте `null` и это не блокирует режим, пока
  лимит считается по RSS. Если выбран `tree_metric="private"` или платформа
  Windows, недоступность обязательной метрики — остановка.
- Доступная физическая память системы: `psutil.virtual_memory().available`
  (на Linux psutil отдаёт `MemAvailable`, когда он доступен). Это системная
  оценка, а не жёсткий контроль cgroup/контейнера.
- Дерево — корневой PID плюс все рекурсивные потомки, а также замеченные
  ранее потомки (на случай переподчинения). Сумма RSS может учитывать общие
  страницы несколько раз; USS исключает общие страницы. Пики — максимум
  суммы по дереву за сэмпл; минимум доступной памяти — минимум по сэмплам.

Начальные условия пилота, перенесённые в значения по умолчанию:
`reserve_mib=768`, `tree_limit_mib=4608` (private на Windows), опрос
`poll_seconds=0.25`. Исторический пилот №3177 использовал более грубый
порог 5 ГиБ private и счётчик 16 сэмплов по 0,5 с с порогом 96 МиБ; этот
модуль задаёт явные лимиты и отчёт по фазам и не меняет прошлые замеры.

## Публичный интерфейс

```python
from Scripts.low_ram_monitor import (
    LowRamLimits, LowRamMonitor, LowRamRefusal, TelemetryUnavailable,
)

limits = LowRamLimits(reserve_mib=768, tree_limit_mib=4608, poll_seconds=0.25)
monitor = LowRamMonitor(limits)  # platform/telemetry/clock — для фикстур и тестов
with monitor:
    handle = monitor.start([sys.executable, "-m", "my_worker", "job.json"], phase="load")
    monitor.record_load("huge")
    with monitor.phase("inference"):
        monitor.record_call("huge", count=3)
    code = handle.wait(timeout=240, cancel_event_or_callable)
report = monitor.report()
```

- `LowRamLimits(reserve_mib=768, tree_limit_mib=4608, poll_seconds=0.25,
  tree_metric=None)`: валидирует значения; `reserve_mib >= 0`,
  `tree_limit_mib > 0`, `poll_seconds > 0`; свойства `reserve_bytes`,
  `tree_limit_bytes`. `tree_metric` — `None` (по платформе), `"private"` или
  `"rss"`.
- `monitor.preflight()` — читает доступную RAM, проверяет резерв; при отказе
  бросает `LowRamRefusal(reason, diagnosis, report)` и ничего не запускает.
- `monitor.start(argv, *, phase="run", cwd=None, env=None,
  stdin=subprocess.DEVNULL, stdout=None, stderr=None)` — вызывает preflight,
  запускает один процесс и возвращает `ProcessHandle`. При отказе до старта
  процесс не создаётся; при ошибке `Popen` отчёт получает статус `failed`.
- `ProcessHandle`: `.pid`, `.returncode`, `.poll()`,
  `.stop(reason="cancelled", diagnosis="")`, `.wait(timeout=None, cancel=None)`.
  `cancel` — `threading.Event`, callable без аргументов или bool.
  Таймаут/отмена/`stop()` завершают только это дерево; первый записанный
  `stop_reason` сохраняется. `stop("disk_full", "...")` позволяет передать
  свой код причины (например, заполнение диска в 2.2).
- `monitor.phase(name)` — контекстный менеджер текущей фазы; вложенность
  возвращает предыдущую фазу. На границах фаз делается сэмпл, чтобы пик не
  терялся между опросами. Имя фазы свободное; для отчёта обычно `load`,
  `inference`, `prepare`. Требует активного запущенного процесса.
- `monitor.set_phase(name)` — постоянное переключение фазы без возврата,
  удобно для маркеров прогресса дочернего worker-процесса (например, через
  файл/лог); также делает сэмпл на границе.
- `monitor.record_load(model)`, `monitor.record_call(model, count=1)` —
  явные счётчики для отчёта; модуль не угадывает загрузки по памяти.
- `monitor.run(argv, *, phase="run", timeout=None, cancel=None, ...)` —
  удобный запуск + `wait` + `report()`.
- `monitor.close()` / контекстный менеджер — при выходе с ещё живым деревом
  останавливает его как `cancelled` и убирает потомков.
- `monitor.report()` — JSON-сериализуемый снимок; во время работы статус
  `running`, после `wait()`/`close()` — `completed`/`stopped`.

### Отчёт и статусы

Верхние поля: `schema_version`, `platform`, `units`, `limits`, `telemetry`,
`status`, `stop_reason`, `diagnosis`, `started`, `pid`, `returncode`,
`samples`, `preflight`, `overall`, `phases`, `models`, `containment`.

- `status`: `idle`, `running`, `completed` (процесс завершился сам, код может
  быть ненулевым), `stopped` (остановлен монитором/отменой/таймаутом),
  `refused` (отказ до старта), `failed` (не удалось запустить процесс).
- `stop_reason`: `None`, `reserve_below_minimum`, `private_limit_exceeded`,
  `rss_limit_exceeded`, `telemetry_unavailable`, `timeout`, `cancelled`,
  `launch_failed` или пользовательский код из `handle.stop`.
- `overall` и каждый элемент `phases[]`: `elapsed_seconds`, `samples`,
  `peak_private_bytes`, `peak_rss_bytes`, `min_available_bytes`.
- `models`: `{имя: {"loads": N, "calls": M}}` по явным вызовам
  `record_load`/`record_call`.
- `telemetry` фиксирует источник метрик и методику (`private_source`,
  `rss_source`, `available_source`, `tree_limit_metric`), чтобы отчёт нельзя
  было спутать между Windows и Linux.

### Коды остановки и быстрые отказы

- Отказ до старта: недостаточный резерв или недоступная обязательная
  телеметрия → `LowRamRefusal`, `started=false`, PID нет, маркер запуска не
  создаётся.
- Во время работы: `private_limit_exceeded` / `rss_limit_exceeded`,
  `reserve_below_minimum`, `telemetry_unavailable` → дерево немедленно
  завершается; частичный результат модели не считается успешным.
- Быстрый ненулевой выход процесса до первого/очередного сэмпла — это
  `completed` с `returncode != 0`, а не нарушение памяти; если процесс успел
  оставить потомков, обёртка всё равно убивает своё дерево перед отчётом.
- Если телеметрия пропала одновременно с выходом процесса, это не повод
  назначать `telemetry_unavailable`: проверка `poll()` различает гонку выхода.
- `wait(timeout=...)` при истечении срока ставит `timeout`; отмена —
  `cancelled`. После остановки процесс дожидается (`wait`) и дерево
  вычищается.

## Изоляция дерева процессов

- **Windows:** создаётся Job Object с `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`;
  после `CreateProcess` процесс назначается в job. Остановка/очистка —
  `TerminateJobObject`, закрытие handle также убивает остаток. Если job
  назначить не удалось, остаётся psutil-снимок дерева (в отчёте
  `containment="process_tree"` вместо `"windows_job"`).
- **Linux:** процесс запускается в новой сессии (`start_new_session=True`),
  дерево убивается через `os.killpg(SIGKILL)` по PGID, плюс psutil-снимок и
  завершение замеченных потомков. `containment="posix_process_group"`.
- **Оба:** при нормальном выходе корня остаток дерева (осиротевшие дочерние)
  также очищается перед финальным отчётом. Чужие процессы и процессы других
  запусков не затрагиваются.

## Ограничения

- Выборочный мониторинг с интервалом `poll_seconds` **не гарантирует жёсткий
  потолок при мгновенном пике** между сэмплами: превышение фиксируется на
  очередном сэмпле. Для жёсткого контроля нужны внешние механизмы ОС/Job
  memory limits, здесь их нет.
- Сумма RSS по дереву может завышать потребление из-за общих страниц;
  Windows private и Linux USS уменьшают это искажение, но USS на Linux может
  быть недоступен.
- Windows Job Object назначается сразу после `CreateProcess`; если
  посторонний бинарник успеет породить потомка и выйти в этой микросекунде до
  назначения, снимок может его не увидеть. Для штатных Python-воркеров
  назначение происходит до исполнения пользовательского кода.
- На Linux потомок, создавший новую сессию (`setsid`) и не попавший в сэмплы,
  может выйти из группы; замеченные сэмплом PID добиваются отдельно.
- Системная доступная RAM — оценка ОС; модуль не управляет VRAM/GPU, не
  выгружает чужие процессы и не проверяет cgroup-лимиты.
- `platform=...` и `telemetry=...` нужны для фикстур Windows/Linux и
  подмены телеметрии в тестах; в рабочем запуске их опускают.
- Отдельного дискового артефакта отчёт не создаёт; сохранение отчёта и
  проверенных результатов — ответственность вызывающей стадии (2.2/2.3/2.4).
- Поддерживаются только Windows и Linux. Модуль не меняет графы ComfyUI и
  не публикует workflow.

## Проверка

Тесты используют только фикстуры и лёгкие спящие процессы Python, без весов,
инференса и реальной нагрузки на память:

```powershell
.venv-manager/Scripts/python.exe -m unittest audit.test_low_ram_monitor -v
```

Покрыто: отказ до старта по резерву и телеметрии без запуска процесса
(Windows/Linux фикстуры), раздельные `private`/RSS и лимит по платформе,
необязательный USS на Linux, пропажа телеметрии в работе, отчёт по фазам и
счётчикам моделей, лимит с убийством дочернего и внучатого процессов,
таймаут/отмена/пользовательская причина, быстрый ненулевой выход с очисткой
осиротевшего потомка, реальный лёгкий процесс с настоящей телеметрией и
таймаутом.
