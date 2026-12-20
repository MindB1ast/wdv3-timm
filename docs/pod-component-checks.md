# `pod-compute-v1`: проверки границ без аренды

Задача 1.2 `add-pod-compute-pipeline`. Среда: Windows или Linux, Python 3.11+
с зависимостями Manager, сервера и тестов. Рабочий каталог — корень репозитория.
Для этих примеров не нужны ключи провайдера, внешняя машина или GPU.
Штатная проверка `LowRamMonitor.preflight` использует резерв **768 МиБ**.

## Автономные проверки и замеры

В первых трёх строках команда одновременно запускает один тест и измеряет
время сценария с подготовкой и очисткой фикстуры (`Ran 1 test in …s`).
Учитывать только `OK` без пропусков. В последних двух строках тест указан
отдельно, а `bench` печатает JSON с суммарным `seconds` за `iterations`
повторов. Для среднего времени одного вызова разделить первое на второе.

| Граница | Автономная проверка и ожидаемый результат | Команда замера |
|---|---|---|
| Размещение — `manager/tag_jobs.py` | `TagJobsTest.test_placements_history_and_no_edits`: через тестовый API Manager передать локальный CPU, удалённую CUDA, локальную CUDA. Подставной движок получает выбранные параметры; после повторного открытия видна история, TXT и версия кадра прежние. | `python -m unittest -v audit.test_manager_tag_jobs.TagJobsTest.test_placements_history_and_no_edits` |
| Транспорт — `manager/pod_loopback.py` | `Loopback.test_streams_upload_and_archive`: локальный HTTP-сервер получает PUT с хешем плана и телом `CHUNK + 4` байта; клиент читает архив с хвостом и отклоняет неограниченное чтение. | `python -m unittest -v audit.test_pod_loopback.Loopback.test_streams_upload_and_archive` |
| Необязательная аренда — `audit/pod_session.py` | `SessionTest.test_one_guard_three_portions_and_status_recovery`: имитатор фиксирует один `create` и один `stop` на три порции, однократные доставку и прогрев, восстановление статуса, проверку биллинга и завершение lease. | `python -m unittest -v audit.test_pod_session.SessionTest.test_one_guard_three_portions_and_status_recovery` |
| Исполнитель — `wdv3_server/inference.py` | `wdv3_server.test_inference.InferenceTest.test_search_reuses_stages`: два профиля на двух входах, прогресс `[1, 2]`, четыре вызова подставного YOLO и шесть WD. Замер ниже уровня очереди: только `simulation.execute` на 16 синтетических входах. | `python -m wdv3_server.bench executor` |
| Приёмка — `wdv3_server/contract.py` | `wdv3_server.test_server.ContractTest.test_executor_and_acceptance`: принят связанный результат, отклонены чужой job, другой хеш плана, неверный счётчик и лишнее поле. Замер `accept_result` с `simulation.accept` на заранее подготовленном ответе. | `python -m wdv3_server.bench acceptance` |

### Результаты ведущего агента на Windows

Ведущий агент выполнил все семь команд: пять автономных тестов прошли
успешно (`OK`, без пропусков), оба синтетических замера `bench` завершились.

Внешний монитор Windows `wdv3_52_lowmem.py` опрашивал доступную память
системы каждые 25 мс: `psutil.virtual_memory().available // 2**20`.
В таблице приведён минимум по выборкам с момента допуска каждого теста
до его завершения. При значении ниже **850 МиБ** монитор аварийно прерывал
бы тест.

| Автономный тест | Время, с | Минимум доступной RAM по выборкам, МиБ |
|---|---:|---:|
| Размещение | 1.454 | 974 |
| Транспорт | 0.043 | 994 |
| Аренда | 1.065 | 940 |
| Исполнитель | 1.765 | 1001 |
| Приёмка | 0.001 | 1040 |

Ни одна выборка не опустилась ниже порога внешнего монитора. Эти замеры
не проверяют срабатывание `LowRamMonitor.preflight` на границе 768 МиБ.
Проверка этой границы и совместного учёта памяти Manager и дерева сервера
до запуска и между стадиями относится к задаче 1.6.

Синтетические замеры `bench`: суммарное время за 1000 итераций каждого режима.

| Режим | Время, с |
|---|---:|
| `executor` | 0.0016024000942707062 |
| `acceptance` | 0.02176459995098412 |

Для отдельного запуска тестов исполнителя и приёмки:

```shell
python -m unittest -v wdv3_server.test_inference.InferenceTest.test_search_reuses_stages
python -m unittest -v wdv3_server.test_server.ContractTest.test_executor_and_acceptance
```

## Где сходятся оба размещения для `tag`

1. `manager/tag_jobs.py:TagJobs` вызывает `manager/tag_execution.py:execute`.
   В `_settings` запись `tag-execution.json` содержит один `profile`, общий
   словарь `vocabulary` и параметры `local`/`remote`. Профиль проверяет
   `manager.optimizer_contract.validate_profile`. `_spec` закрепляет
   `digest((profile,))` в локальном плане; `_remote` берёт утверждённый план.
   В обоих случаях `wdv3_server.inference.Inference` сверяет `profiles_sha256`
   с хешем переданного кортежа. Пример настройки: [Full ViT CPU](pod-local-profile.md).
2. `_execute` выбирает `_local` (`LocalServer`, `LoopbackTransport`) или
   `_remote` (`configured_client`, `SSHTransport`, одноразовый claim).
   Оба транспорта реализуют `HTTPProtocol` из `manager/pod_transport.py`.
   После выбора работают общий `PodClient`, `_stage_input` и `_run`.
   Аренду организует отдельно `audit/pod_session.py:run_series`; удалённый
   путь тегирования принимает уже подготовленную сессию с активным lease.
3. `wdv3_server/standalone.py` и `wdv3_server/cuda_service.py` для `tag`
   вызывают `inference.create_tag_app` → `_app` → `app.create_app`.
   FastAPI передаёт `POST /v1/jobs` в `queue.submit`; статус, отмена и результат
   адресуются по `/v1/jobs/{job}` с соответствующими суффиксами. Очередь
   `journal.Journal` хранит задания в SQLite. Порядок восстановления проверяет
   `wdv3_server.test_server.JournalTest.test_resume_queued_in_fifo_order`.
4. `Journal` вызывает `executor`, сверяет полноту прогресса, затем вызывает
   `acceptance` и кодирует ответ. Для инференса пару предоставляет
   `inference_adapter`; вычисление идёт через `_series` →
   `inference_core.admission` и `calculators`. Отдельного локального расчёта
   тегов в этой цепочке нет. На стороне Manager `_execute` вызывает
   `manager.pod_archive.import_archive` перед `_captions`. Для проверки самого
   архива см. `audit.test_pod_archive_integrity.Integrity.test_clean_archive_is_admitted_v1_v2_and_replay`.

### Проверки серверных фабрик и профиля

- [test_real_plan_live_admission_and_exclusive_directory](../wdv3_server/test_standalone.py#L382)
  проверяет сборку плана, доступную память и исключительное использование
  каталога. Фабрика `create_tag_app` подменена.
- [test_real_factories_lifespan_health_and_wrong_journal](../wdv3_server/test_cuda_service.py#L724)
  проверяет настоящие фабрики `tag` и `search`, жизненный цикл приложения,
  health и отказ при неверном журнале. Без FastAPI тест пропускается.
- [test_dictionary_version_and_profile_pins](../wdv3_server/test_inference.py#L310)
  проверяет отказ при изменении профиля, хеша версий или словаря до вызова WD и YOLO.

## Пробелы проверки

- `audit.test_tag_execution.TagExecution.test_local_v2` и
  `test_remote_same_chain_one_shot` проверяют путь Manager с подставным каналом.
  Они не сравнивают результаты двух живых серверов на одинаковых весах и входах.
  `_remote` требует CUDA. Общий путь `tag` не доказывает доступность всех
  четырёх ролей в каждом размещении.
- Время теста транспорта включает локальный HTTP-сервер и его остановку.
  Задержку SSH и пропускную способность канала нужно измерять отдельно.
  [Сценарий 4.0](pod-e2e.md) проверяет SSH на loopback с имитацией исполнителя.
- Имитатор аренды проверяет порядок событий, а не длительность запуска VM
  или реальную стоимость. Для собственных узлов нужна отдельная проверка
  отсутствия обращений к провайдеру на всём пути запуска и завершения (3.1.1).
- `bench` не измеряет модели, очередь, импорт архива или публикацию результата.
  По этим цифрам нельзя судить о скорости обработки кадра либо о паритете профилей.
