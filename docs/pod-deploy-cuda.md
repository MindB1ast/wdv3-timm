# LinuxCuda: контракт guard и host relay (3.1)

**Платный маршрут закрыт.** После проверки конфигурации `check_launch`
вызывает `_require_relay`, который выбрасывает `Blocked` до резервирования
трафика и `cuda-pending`. Транспорт `exchange` реализован и повторно
проверяет тот же запрет перед созданием subprocess. Нет флага включения,
параметра команды, attach или fallback на prepare. Для допуска нужны
отдельная проверка реального relay и ревью изменения `_require_relay()`.
Тестовый обмен в памяти не подтверждает размещение.

## Что передать guard

`audit.pod_deploy_cuda.LinuxCuda(*, identity, control_key, environment,
approved, limits, slots, manifest)` — один экземпляр на одну конечную
серию `tag` либо `search`. Передать его как `ManagerOperator.deployment`.

* `identity` — абсолютный `Path` приватного control-ключа SSH, отличного
  по содержимому от data-ключа. `control_key` — отдельные 32 байта HMAC.
  `environment` — проверенный `wdv3_server.receipts.Environment`, порт 8189.
* `approved` — полный объект `validate_approved` из
  [профиля хоста](pod-deploy-cuda-host.md): `profile="linux-cuda-v1"`,
  `role, image, memory, gpu_uuid, models`. `limits.host_sha256=D(approved)`.
  `D` — `wdv3_server.contract.digest`. `slots` и `limits` — точные массив
  и объект из [контракта процесса](pod-lifecycle-cuda.md), включая секреты
  слотов. Не передавать их через argv, логи или квитанции.
* `manifest` — отдельно утверждённый **объект** `A`, не его хеш.
  Оператор пересчитывает `S=D([slot_id(p.plan, p.session.journal_id)
  for p in series.portions])`, `R=resources_pin(role, slots, limits)`,
  `A=launch_manifest(role, limits, R, S, sha256(control_key).hexdigest())`
  функциями `wdv3_server.lifecycle_cuda`. Байты исходников для R должны
  совпасть с образом. Нужно `R=series.resources_sha256`,
  `L=D(A)=series.launch_sha256`. `image`, `ram`, `disk` совпадают с
  `series.image_sha256`, `ram_bytes`, `disk_bytes`; `untils` — неубывающие
  `session.deadline` по порядку. Последний строго раньше конца аренды.
* `setup_s >= 15`. Для N слотов **каждое** из `install_bytes` и
  `setup_download` не меньше `WIRE*(N+3)`, `WIRE=65536+2*8192=81920`.
  Для двух слотов это 409600 байт в каждую сторону. Учесть отдельно
  остальную доставку, данные заданий, экспорт, idle и резерв Stop.

`check_launch(series)` синхронный. После будущего допуска guard вызывает
асинхронно, последовательно, передавая абсолютный Unix `deadline` шага:

1. `launch(series, binding, endpoint, deadline)` → подписанные факты
   `deliver` плюс `launched=True, image_sha256`. `binding` — точный
   `Rental.destination`, `endpoint` — закреплённый `SSHTransport`.
   Guard сверяет поколение, сессию, instance и время с арендой. До отправки
   адаптер проверяет реальный binding и слоты конструктором `CudaInference`.
2. `warm(runtime, deadline)` → тот же `runtime` при `cuda-runtime-ready`.
   Это готовность runtime, веса могут ещё не загружаться.
3. `activate(runtime, portion, deadline)` → тот же `runtime`, только
   очередная порция. `ManagerOperator` добавляет клиента. Проверки полного
   search-набора, grant/run, lease, оплаченных вычислений и импорта остаются
   у Manager/guard. До следующей активации сохранить квитанцию импорта.
4. `close(runtime, deadline)` → тот же `runtime` только после проверки
   `mode="closed", until=0` в подписанном ACK. В норме — внутри последнего
   окна экспорта. Допустимо терминальное прерывание после подтверждённого
   deliver. ACK не подтверждает импорт, Stop контейнера или Stop аренды.

`expires` ограничен 55 секундами, дедлайном шага и текущего/нового слота
(до первой активации — первого слота); на deliver нужно более 10 секунд.
Проверяются настенные и монотонные часы. До первого await обмена выставлены
`failed` и `uncertain`. Только полностью проверенный ответ снимает их
и добавляет `receipts` с `action, host, process`. При отмене, тайм-ауте,
потере ACK или несовпадении доказательств не повторять ни шаг, ни close,
ни запуск новым экземпляром. Сохранить `cuda-pending` и неизвестный этап,
провести независимый Stop и сверку. Только успешный close позволяет guard
записать `cuda-close-<approval>` и снять маркер.

## Обязательный обмен relay

Единственная forced command — `wdv3-cuda-v1` без аргументов. На хосте
отдельный control-ключ ограничен запуском `audit/pod_deploy_cuda_relay.py`.
Клиент использует `asyncio.create_subprocess_exec` и те же host, user,
порт SSH и known_hosts, что `SSHTransport` канала данных. Перед запуском
он повторно проверяет node и отпечаток файла control identity. Как у
`LinuxPrepare`, отключены конфиги SSH (`-F none`), агент, forwarding,
PTY, обновление ключей и глобальный known_hosts; обязательны BatchMode,
IdentitiesOnly и StrictHostKeyChecking. Только publickey, одна попытка
соединения, ConnectTimeout 5 с. В argv передаётся путь к ключу; токены,
HMAC-ключ и содержимое запроса там отсутствуют.

`exchange(line)` принимает только строку, которую текущий переход сам
сформировал и подписал. Разрешение на эту отправку расходуется до первого
ожидания. Прямой вызов, подмена строки и повтор во время обмена запрещены.
Результат — `(host_line, process_line)` как `bytes`.
Одна строка stdin, ровно две строки stdout, EOF и exit 0. Каждая строка
до 8192 байт **с LF**. Не принимать дополнительные данные или ошибки процесса.
Общий тайм-аут перехода включает создание SSH, отправку, чтение и выход.
За каждый локальный SSH от создания до выхода отвечает `_SSHChild`:
один отдельный daemon-поток с собственным event loop. В нём вызывается
`asyncio.create_subprocess_exec`, там же выполняются ввод-вывод и очистка.
Владелец не использует default executor guard. Через границу потоков
передаются результат обмена и подтверждение завершения.

Допуск единственного `write` и регистрация отмены используют одну короткую
блокировку. Ввод-вывод, остановка процесса и ожидания идут вне неё.
Важен порядок регистрации, а не момент вызова `task.cancel()`:

* Если guard первым зарегистрировал запрет, записи в stdin не будет.
  Это относится и к процессу, появившемуся после отмены во время spawn.
* Если владелец первым получил допуск, он может записать строку один раз,
  даже если отмена пришла между допуском и `write`. Отозвать такую отправку
  нельзя. `deployment.last_write_admitted` после обмена показывает допуск,
  а не факт доставки команды или получения ACK.

При отмене guard прерывает только ввод-вывод. Повторная отмена не прерывает
очистку владельцем и не сбрасывает лимит времени.

Guard ждёт очистку максимум секунду **в пределах оставшегося времени
шага**. При исчерпании окна он сразу может перейти к Stop. Закрытие
`asyncio.run(window.execute(...))` не отменяет создание SSH или его
очистку и не ждёт выхода потока. На завершение каналов и `wait()` при
очистке владельцу отведена одна общая секунда. Это действует в пределах жизни
процесса оператора: завершение самого интерпретатора не ждёт daemon-поток.
Даже при известном `returncode` владелец закрывает stdin, дожидается
`wait_closed()` у асинхронного writer, EOF stdout и проверяет результат
`wait()`. Остаток stdout после отказа отбрасывается без разбора. Успех
передаётся guard только после подтверждения этих проверок и закрытия loop.
Ошибка `kill`, каналов, `wait` или `loop.close` исключает успешную квитанцию.
Первичная ошибка сохраняется. Если к возврату завершение не подтверждено,
`deployment.cleanup_incomplete=True` остаётся диагностикой этого факта
даже после позднего выхода. `failed/uncertain` по-прежнему запрещают
повтор. Ни завершение локального SSH, ни поздняя очистка не подтверждают
остановку удалённой работы.

* Stdin — `lifecycle.signed(K, request)` из контракта процесса:
  `deliver` seq 0 с `launch=L, rental=binding`, затем `warm` seq 1,
  `activate` seq 2+i и `close` на очередном seq. Каждый запрос имеет новый
  nonce. Проверить HMAC, срок, привязки и одноразовость **до** запуска;
  использовать только заранее проверенные root-конфигурацию, образ, UUID,
  mounts и фиксированный argv. Не запускать повторно при потере ответа.
* Первая строка — JSON `evidence(container, peer, approved)` плюс булево
  `launched` (true только на deliver). Точные поля: `image_sha256, memory,
  container, pid, started, gpu_uuid, deployment_role, volume, launched`.
  **Здесь именно `deployment_role`, не `role`** — уточнение старого описания
  внешней строки в `pod-lifecycle-cuda.md`. Relay проверяет inspect,
  peer и владение loopback listener до и после обмена через
  `/control/resident.sock`. Идентичность контейнера и процесса неизменна.
* Вторая строка — неизменённый `signed(K, facts)` от `Resident.exchange`.
  Здесь именно `role`. Проверяются HMAC, `request=D(request)`, runtime,
  mode, deadline, until и точный состав фактов. Кроме close обязательны
  `resources_sha256, node, environment, memory, free_ram, free_vram,
  free_disk` и достаточная память для workspace с резервом 768 МиБ.

Перед снятием блокировки подтвердить реальный forced-command обмен и
привязку listener/peer/inspect, отказ второго запуска, смены PID и чужой
GPU, обрыва/лишних строк и просрочки, включая потерю close ACK. В
`audit.test_pod_deploy_cuda` подменяется `asyncio.create_subprocess_exec`;
потоки двойника связаны с настоящим серверным HMAC-протоколом и
синтетическим inspect. Регрессия с настоящим `asyncio.run` разрешает
фиктивному spawn вернуть процесс только после закрытия loop guard и
проверяет отсутствие отправки, kill и reap. Детерминированные барьеры
проверяют отмену с обеих сторон допуска `write` и задержку успеха до
закрытия loop. В `audit.test_pod_cuda_wire_chain`
используется та же граница подмены. Реальные SSH, ключи и сеть не используются.
