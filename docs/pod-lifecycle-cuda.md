# linux-cuda-v1: приватная серия tag или search (3.1)

Серверная сторона — `wdv3_server.lifecycle` + `lifecycle_cuda.CudaInference`.
Один процесс, один владелец `ResidentModels`, одна роль, один guard, конечный
список слотов. Профиль `linux-rootful-v1` / `prepare` и публичный
`pod-compute-v1` не меняются. Запускать через отдельный согласованный
CUDA-адаптер оператора: `LinuxPrepare` и его host relay для этого непригодны.
В этой части 3.1 не реализованы запуск хоста, выдача разрешений и Stop аренды.

## До запуска

* Linux, проверенный локальный CUDA-образ из [рецепта](pod-cuda-image.md).
  Включить в его allowlist **`wdv3_server/lifecycle_cuda.py`** наряду с
  `lifecycle.py`, `cuda_service.py` (версия с `build_app(..., resident=...)`),
  `resident_models.py` и полным стеком inference V2. CPU-образ не требует
  этих CUDA-модулей. Пересчитать пины после изменения исходников.
* PID 1: `python -m wdv3_server.lifecycle` (переопределить entrypoint образа),
  UID/GID 10001, один процесс, cgroup v2 private с конечным `memory.max`,
  фиксированное CUDA-устройство, loopback `127.0.0.1:8189`, read-only root,
  без Docker socket, загрузок и CPU fallback. Узел проверяет фактические
  image ID, PID/время старта, устройство, память, listener и mounts до и после
  каждого обмена. При смене процесса продолжать нельзя.
* Раздельные для ролей состояние `/state` (приватный том с `.wdv3-volume`),
  `/control` (RW), `/run/secrets` (RO), `/models` (RO, проверенное дерево
  без ссылок за пределы mount). Код и веса предоставить один раз. Входы,
  Manager DB, grant/run и ключи preparation не включать в образ.
  Непосредственно перед чтением внешних файлов (`build_app` при
  активации) дерево `/models` проверяется физически: каждый путь из
  settings обязан resolve'иться внутрь разрешённого корня mount, а
  любой symlink — компонент пути, файл модели, метаданных или revision,
  на любой вложенности — отклоняется до чтения; проверка только
  stat/list по RO-mount, записей не делает. Та же общая проверка стоит
  в `cuda_service.validate_config` до чтений профилей/весов и на
  `init`, и на `serve` для профиля размещения `/models`; корень —
  кодовая константа, из JSON его передать нельзя (точные наборы ключей
  отклоняют `models_root` и любые лишние ключи), а temp-каталоги вне
  профиля `/models` идут прежним путём проверок.
* Каждый слот заранее инициализировать через `cuda_service.init_journal`
  в той же среде с его собственным init-конфигом. Пусть `P = plan.sha256`.
  Журнал `/state/P/jobs.sqlite`, его `.bindings` и `.cuda-environment`,
  staging `/state/P/P.inputs`, `directory=/state/P/export` (включая scratch)
  принадлежат только этому плану. Подставить фактический `journal_id` и
  отдельный token в serve-конфиг. Не создавать пустой журнал при восстановлении.

## Приватный `/run/secrets/series.json`

Файл читается процессом только через один проверенный дескриптор:
`O_NOFOLLOW`-открытие, `fstat` на нём же — обычный файл с точными
`uid/gid 10001` и режимом `0400` (контракт обоих релеев-поставщиков:
prepare в `audit.pod_deploy_host`, CUDA в `audit.pod_deploy_cuda_relay`;
процесс и так требует euid/egid 10001) — и только после этого JSON
парсится из того же fd. Непроверенный JSON основанием ослабить проверку
не становится: любой отказ (symlink, неверный владелец/группа/режим,
не обычный файл, дубли ключей JSON) останавливает старт.

Строго объект с полями:

* `profile="linux-cuda-v1"`, `role="tag"|"search"`, `control_key` — отдельные
  32 случайных байта в lowercase hex, не token слота;
* `binding` — точный результат `Rental.destination`: `instance_id`, `session`
  (hex32), `generation` (положительный int), `deadline` (Unix seconds).
  Доверенный host добавляет его из подписанного `deliver` только после
  проверки одноразового launch. `deadline` самой серии — целый Unix timestamp
  строго раньше конца аренды, с резервом на Stop;
* `slots` — непустой упорядоченный массив **обычных serve-конфигов**
  `cuda_service`: `role, plan, entries, profiles, grants, directory, workspace,
  settings, cdn_pins, ssh_user, host_pin, volume, token, journal_id`.
  `volume="/state"`, `cdn_pins={}`, только upload (`cdn_md5` нет или null).
  Общие `ssh_user, host_pin, workspace, settings`, `device="cuda"`, пути
  моделей под `/models`. Разные session_id, journal_id и token. Каждый
  `grants` разрешает ровно свой `plan`; не группировать планы в один grant;
* `limits` — ровно `image, node, environment, host_sha256` (hex64: image ID без префикса,
  SSH node, commitment среды и хеш профиля хоста), `memory` (точный cgroup limit), `ram, vram,
  disk` (минимумы свободных байтов), `max_entries, max_bytes` (положительные
  пределы владельца), `untils` (по одному неубывающему целому deadline на
  слот, последний равен deadline серии), `search_inputs_sha256` (см. ниже).
  `max_bytes + 768 МиБ <= memory`. Отдельно проверяется живой workspace.

Для всех слотов до команд проверяются `authorize((plan,), grants)` и
`Inference` с `check_manifest` (commitments, диапазоны, лимиты и хеш профилей).
Общие `versions_sha256`, `vocabulary_sha256` и `split_sha256`. При активации
`cuda_service.build_app` заново проверяет полный конфиг, V2, веса, среду и
привязку журнала. Управляющая команда не передаёт пути, hooks или планы.

* **Tag:** `partition=ordinary`, split и `search_inputs_sha256` равны null.
  Один и тот же профиль. Для двух и более порций разные ref и image SHA-256,
  в том числе при переименовании файла.
* **Search:** один sealed split, `search_inputs_sha256 = digest(plan.inputs)`
  из **независимо утверждённого полного** порядка Manager. Каждый слот
  содержит тот же набор в том же порядке (не менее 100), без повторения
  сырых профилей. Это проверка совпадения, а не доказательство полноты
  каталога. Только Manager проверяет `pod_only`, владельца, grant/run,
  seal, отсутствие reveal, `authorize_search`, живой `/v1/environment`
  и точное соответствие всем eligible entries. Не менять ref, не отрезать
  подмножества, не удалять CDN-привязки. Оператор до запуска исключает
  пересечение `paid_inputs` по вычислениям, включая эквивалентные профили.

## Точный private wire

`D = wdv3_server.contract.digest` (SHA-256 от отсортированного компактного
JSON, `allow_nan=False`), `K = bytes.fromhex(control_key)`. Оператор
рассчитывает пины **до запуска** по проверенным байтам исходников и шаблону:

```python
from hashlib import sha256
from wdv3_server.contract import digest as D
from wdv3_server.lifecycle import slot_id, signed, verified
from wdv3_server.lifecycle_cuda import resources_pin, launch_manifest

S = D([slot_id(p.plan, p.session.journal_id) for p in series.portions])
R = resources_pin(role, slots, limits)
A = launch_manifest(role, limits, R, S, sha256(K).hexdigest())
L = D(A)
```

`slot_id = D([P, journal_id])`. `R` включает профиль, роль, все сырые слоты,
лимиты и SHA-256 файлов `lifecycle.py`, `lifecycle_cuda.py`, `cuda_service.py`.
`A` содержит `profile, role, image, memory, host=limits.host_sha256, node, environment, resources=R,
key=sha256(K).hexdigest(), slots=S, deadline`. Сверять `R` и `L` с заранее
утверждёнными `series.resources_sha256` и `series.launch_sha256`. Подписанный
запрос `deliver` не даёт хосту права запускать произвольный образ.

`limits.host_sha256 = D(approved)` для отдельного объекта `approved` из
`audit.pod_deploy_cuda_host.validate_approved`: ровно `profile, role, image,
memory, gpu_uuid, models`. Первые четыре поля совпадают с `A`; последние
два (полный UUID одной GPU, абсолютный путь весов на хосте) берутся только
из root-конфигурации. Хост обязан сверить `D(approved) == A.host` и проверить
`evidence` по этому же объекту; контейнер не имеет доступа к Docker inspect.

Один запрос и один ответ на соединение Unix `/control/resident.sock`,
только root peer (`SO_PEERCRED`). Использовать `signed(K, payload)` и
`verified(K, line)` в обе стороны: компактный JSON `[payload, mac]` + LF,
до 8192 байт вместе с LF, `mac = HMAC-SHA256(K, D(payload).encode()).hex()`.
Внешняя проверка контейнера host relay отдельна от этого ответа.
Для адаптера оператора: forced command `wdv3-cuda-v1`, stdin — одна
подписанная строка; stdout — две строки (каждая до 8192 байт с LF), затем
EOF и exit 0. Первая — JSON `evidence` (`image_sha256, memory, container,
pid, started, gpu_uuid, deployment_role, volume`) плюс `launched` (true только для
deliver); вторая — неизменённый подписанный ответ процесса (внутренний
подписанный payload по-прежнему несёт `role`). Host relay
должен сверить peer, loopback listener и идентичность evidence до/после.
Этот внешний обмен — контракт для реализации оператором, а не HTTP route.

Все запросы содержат ровно следующие поля (добавки только для deliver):

```text
profile="linux-cuda-v1", role, action, sequence, nonce, binding=D(binding),
slots=S, runtime, expires, until, deadline, image, memory, resources=R,
environment, ram, vram, disk, node, slot
```

`image, memory, environment, ram, vram, disk, node` берутся из `limits`.
`nonce` — новый hex32, `deadline` — конец серии, `expires` — Unix seconds
в будущем максимум на 60 с, не позже deadline и срока активного/нового слота.
Оставить запас на SSH и ответ. `runtime` — null только у deliver, далее
hex32 из первого ответа. Один запрос в полёте, во время перехода HTTP закрыт:
lock перехода удерживается **до завершения `writer.drain()` ответа**, поэтому
HTTP и следующая команда не стартуют до отправки ACK; вторая команда ждёт
lock последовательно, а не гоняется с первой.

| sequence | action | slot | until | дополнительные поля | mode ответа |
|---|---|---|---|---|---|
| 0 | deliver | null | 0 | `launch=L, rental=binding` | null |
| 1 | warm | null | 0 | — | `cuda-runtime-ready` |
| 2+i | activate | `slot_id` слота i с нуля | `limits.untils[i]` | — | null |
| N+2 | close | null | 0 | — | `closed` |

После успешного deliver допустим досрочный терминальный `close` на очередном
sequence. Для N слотов резервировать N+3 обмена в обе стороны. Каждый ответ:
`request=D(запрос), runtime, mode, role, deadline, until`. Кроме close
добавляются `resources_sha256=R, node, environment, memory, free_ram,
free_vram, free_disk`. Проверить все привязки и пороги; close не требует
свободной VRAM для освобождения ресурсов.

## Границы переходов

`warm` один раз создаёт владельца после проверки ресурсов. Это готовность
CUDA runtime, **не загрузка и не фактический прогрев моделей**. Первые
загрузки оплачиваются в рабочей порции. `activate` открывает lifespan
одного приложения с `fresh_only=True`; не вызывает submit и не загружает
входы. Только Manager под guard/lease через штатный MeteredSSH разрешает
передачу, ставит задание, получает и проверяет архив V2. Оператор сохраняет
квитанцию вне пода до следующего activate. Сервер требует ровно одну запись
`completed` перед переключением, но не видит локального импорта.

`close_slot` снимает HTTP-приложение, выходит из lifespan (`Journal.serve`:
`stop.set`, `wake.set`, **`worker.join()`**), проверяет возврат, stop и отсутствие
активной порции. Только затем возможны следующий слот или `close_series` с
одним `owner.close()`. Проверяется `snapshot()["closed"]`. При ошибке выхода,
активной порции, отказе владельца либо просроченном переходе нет успешного
ACK; `failed/uncertain` запрещают продолжение и повтор выгрузки. При зависании
синхронного join отдельный watchdog завершает процесс (`124`); Python-cleanup
тогда не гарантирован. Состояние в памяти не заменяет внешний журнал.

Нет валидного ответа, потерян ACK, изменился runtime или истёк timeout —
оператор фиксирует **неизвестный исход**, не повторяет команду и не запускает
следующую порцию, сверяет журнал и инициирует независимый Stop с проверкой
биллинга. Успешный close терминален для серии: listener больше не обслуживает
работу, но это не квитанция импорта, не остановка контейнера и не Stop аренды.

Локально наблюдаемая ошибка/таймаут отправки самого ACK (`write`/`drain`
не завершаются на стороне сервера) обрабатывается иначе, чем потерянный
ответ: переход уже применён, поэтому эффект **не повторяется**, а CUDA-сессия
закрывается для дальнейших запросов как `uncertain` (`failed` блокирует
HTTP и команды) после попытки штатного закрытия серии. Drain ограничен
**исходным** дедлайном перехода (монотонный и wall-clock `expires`/слот
удерживаются до подтверждения отправки, а не сбрасываются при переходе и
не заменяются внешним 60-секундным таймаутом соединения); drain, завершившийся
только после дедлайна, считается локально просроченным ACK и идёт этим же
uncertain-путём. Обе границы (монотонная и wall-clock) перепроверяются
сразу после формирования подписанного ответа и **до** синхронного `write` —
уже просроченный ACK на провод не попадает вовсе. Конечный дедлайн команды
удерживается до окончания drain и для `prepare` (различие только в
семантике отказа: prepare блокируется через `failed`, CUDA — через
`failed+uncertain`); форма wire и HMAC при этом прежние. Ошибка формирования подписанного ответа после принятого
эффекта защищена так же (uncertain без записи и без повтора). Напротив, если
`drain` успешен локально, сервер считает ACK отправленным (это и есть точка
коммита); недоказуемость получения на удалённом конце после успешного drain
сервер различить не может — она блокирует оператора (неизвестный исход
выше: без повторной команды, сверка журнала и независимый Stop).
