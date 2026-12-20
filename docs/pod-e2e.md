# Сквозной сценарий 4.0: агент → Manager → SSH direct-tcpip → WDV3 Server

Задача 4.0 `add-pod-compute-pipeline` (изолированный воспроизводимый
сценарий, только синтетические данные): `audit/test_pod_e2e.py`.
Существующие `audit/test_pod_client_pipeline.py` (симуляторный транспорт и
патчи approval в части тестов), `audit/pod_session*` (операторские серии
поверх провайдера) и MCP-тесты изучены; этот сценарий их не подменяет и не
переиспользует их подстановки там, где задача требует настоящих проверок.

## Что настоящее, что помечено как фикстура/имитация

| Слой | Настоящее (production) | Фикстура / имитация (явно помечена в тесте) |
|---|---|---|
| Агент | настоящий Dot-адаптер `dot_bridge.pod.pod_request` (функция, к которой делегирует MCP-инструмент `pod_job`) поверх настоящего loopback HTTP Manager (`manager.api.create_app` под uvicorn, lifespan off); bearer-гранты alice/bob из настоящего `optimizer-access.json`, у каждого свой действующий run | MCP-обёртка `pod_job` (OAuth subject/scope в `dot_bridge.http_server`) — отдельная фикстура (store/verifier/JWKS), в сквозной путь не включена и покрыта `test_pod_client_agents`; альтернативный адаптер `wdv3_optimizer_mcp.optimizer_pod` ходит в тот же роут Manager и требует пакет `mcp` |
| Manager dispatch | `pod_routes` → `dispatch` → `configured_client` (новый клиент на каждый HTTP-запрос), настоящий `load_approval` (approval-файл вне каталога данных), `Approval.check`, `search_access` с `BEGIN IMMEDIATE`, `GuardLease.active` (с preflight резерва), `check_owner` по ledger | — |
| Авторизация поиска | настоящий `authorize_search`: seal, mac-квитанции, eligible frames, живой `LiveSearchEnvironment.observe` по SSH, `check_manifest` | Подготовка плана (операторский шаг до dispatch): selected entries выводятся из sealed split тем же путём, что в `search_entries`; dispatch всё перепроверяет по-настоящему, расхождение вскрылось бы там |
| Транспорт | production `SSHTransport`: настоящий бинарник `ssh` с `-W 127.0.0.1:<api_port>` (direct-tcpip), строгий host-pin, per-exchange процесс | Серверный SSH-эндпоинт — тестовая библиотека AsyncSSH на loopback (настоящий SSH-протокол, эфемерный порт, сгенерированные ключи), **не OpenSSH sshd**; наружу/внешние адреса не ходит никто |
| HTTP поверх канала | настоящий HTTP-клиент транспорта и настоящий ASGI WDV3 Server за loopback wire | Wire-фикстура на loopback: пробрасывает framing в ASGI и **роняет первый успешный ответ `POST /v1/jobs` после коммита сервера** — имитация потери ACK в точке назначения |
| Сервер | `wdv3_server.app.create_app`: journal (SQLite + bindings witness), `/v1/environment`, `/v1/inputs/health`, jobs/cancel/result, идемпотентность по ключу | Исполнитель — `wdv3_server.simulation` (синтетика без моделей) с тестовым гейтом прогресса; acceptance — `simulation.accept` |
| Данные | настоящие контракты `Campaign`/`Isolation`/`seal_split`, профиль и run через `OptimizerAccess` | 125 синтетических Original (только метаданные/hashes, CDN-commitments; байты изображений не передаются и не декодируются) |
| Stop | настоящий путь чтения после остановки в Manager (`configured_client` без ssh/token → `transport is None`, результат из ledger) | **Имитация Stop провайдера**: локальное закрытие ASGI-сервера + удаление lease/token + settings без ssh-секции. Провайдер/VM/биллинг не затрагиваются |

Подмен `load_approval` / `authorize_search` / клиента / SSH-транспорта в
тесте нет (в отличие от симуляторных мест в `test_pod_client_pipeline.py`,
где approval/authorize_search патчатся, а SSH подменяется прямой трубой).
Адаптер только вызывает настоящий роут Manager; авторизацию он не подменяет
и не знает (токен гранта — из env процесса теста, как у штатного Dot).
Обёртки `configured_client` и `dispatch` вызывают оригинал один раз и
пробрасывают исключение без изменений. Для 403 до первого соединения
сохраняются только место отказа (модуль, функция, строка) и класс ошибки.

**Один план на сессию.** `contract.authorize` запрещает два плана с
пересекающимися inputs в одной сессии (`seen.isdisjoint(plan.inputs)`), а
`authorize_search`/`check_manifest` требуют полного состава eligible
search. Поэтому фикстура строит ровно один полный план; отмена — отдельный
тест со своей свежей сессией/ledger/journal (новый temp-root на тест), без
второго плана-«близнеца» и без каких-либо обходов. Отдельная маленькая
проверка `PlanContractTests` фиксирует оба факта (один план authorize'ится
и инициализирует journal; второй план с теми же inputs отклоняется;
неполный состав отклоняется `check_manifest`) вообще без AsyncSSH/SSH и
без резерва — она проходит и там, где сквозной тест пропускается.

**Тайминг lease/executor.** Production-лимиты не повышаются: окно lease
(проверка `until ∈ (now, now+60]`, deadline сессии, preflight резерва на
каждом обмене) и бюджеты обменов остаются как есть. Фикстура перед каждой
агентской фазой атомарно переподтверждает свой lease-файл
(`until = now+55`) и ставит исполнительному гейту тот же общий deadline
(+50 с монотонных часов); гейт ждёт отпускания короткими ожиданиями
по 0,25 с против этого deadline, а не одним фиксированным тайм-аутом.
Проверка чужих прав у Bob при этом настоящая: у Bob свой действующий run,
поэтому отказ идёт на owner-верификации ledger, а не на отсутствии run.

**Границы `environment_probe`.** Проба — серверный callable, который
`create_app` зовёт только на `POST /v1/environment` и только при точном
совпадении identity `{session_id, generation, journal_id, nonce}` (плюс
общая bearer-аутентификация приложения), внутри транзакции очереди. Проба
никого не авторизует и не принимает окружение от вызывающего: она лишь
отдаёт операторской стороне известные ей факты (здесь — fixture-окружение:
pin-строка, api-порт, синтетические boot/volume id). Доверие строится на
другой стороне: `LiveSearchEnvironment.observe` сверяет канонический
identity-echo и равенство node (сессия == транспорт == наблюдённое), а
`authorize_search` сравнивает наблюдённое с запинненным в seal
окружением. Смена journal/identity (потеря журнала), узла или volume
ломается именно на этой проверке.

## Диагностика одного запроса Dot

`Job unavailable` в `dot_bridge/pod.py:24` не различает HTTP-отказ,
ошибку соединения и ошибку чтения ответа. При `ValueError` фикстура
добавляет к исключению наблюдения только за текущим вызовом `fx.call`:

* `Manager (HTTP, routed)` — статус из ASGI `http.response.start` и наличие
  выбранного endpoint. `[]` означает, что начала ответа не наблюдалось;
  это не доказательство отказа 403 или отсутствия коммита.
* `SSH` — события временного AsyncSSH: соединение, `('key-check', user_ok,
  key_ok)`, успешная аутентификация, разрешённый запрос перенаправления.
  Оба признака обязательны. Сервер может проверить публичный ключ до
  получения подписи; даже два `True` в одном событии ещё не доказывают
  аутентификацию. Её подтверждает `authenticated`.
* `pod HTTP` — тип этапа и код ответа приложения за туннелем. Запись
  `('jobs', 200)` фиксируется **до** возможной имитации потери ACK.

Наблюдатели не сохраняют URL с ref, ключи, заголовки или тела запросов и
ответов. Диагностического повтора `submit` нет. Повторы в сценариях ниже —
отдельные проверяемые действия только после подтверждения первого запуска.

### Временный ключ OpenSSH

На Windows `chmod(0600)` не отключает наследование ACL. До записи ключа
фикстура проверяет **пустой** `pod-key` с прежним `chmod` через локальный
`ssh-keygen -y`. `empty-before=permissions-rejected` означает отказ OpenSSH
из-за прав; `format-rejected` ожидаем для пустого файла и не свидетельствует
о дефекте сгенерированного ключа. `read-failed` не устанавливает причину.
Фикстура через Windows API задаёт защищённый DACL без наследования
с единственным разрешением для текущего пользователя и перечитывает его
вместе с владельцем. При несовпадении тест останавливается до записи.

Затем на обеих платформах записывается бинарно временный Ed25519 в формате
OpenSSH с LF. `ssh-keygen` из каталога клиента `ssh` должен прочитать этот
файл и вывести соответствующую публичную часть. Сравнение идёт в памяти;
ключи и stderr не печатаются. Проверки файла не открывают соединений.

**Причина исходного 403 на Windows:** OpenSSH отклонял унаследованные
права `pod-key` при загрузке закрытой части для подписи. Во всех трёх
временных каталогах проверка прежних прав дала `permissions-rejected`.
После установки DACL исходный формат ключа прошёл `ssh-keygen -y`, а
все три сценария прошли через настоящий SSH-клиент. Изменять проверку
пользователя, публичного ключа или подписи не потребовалось.

## Сценарии

1. `test_ack_loss_recovery_and_stop_cached_result`
   - submit alice через Dot-адаптер → `offline` (ACK потерян после коммита; executor стартовал один раз);
   - повторный submit — уже другой HTTP-запрос и другой `configured_client`/`PodClient` из тех же durable-файлов: тот же idempotency-ключ, тот же job_id, **один запуск**, прогресс виден (`running`, completed≥1);
   - права: bob (свой действующий run, чужой ref) получает точный HTTP 403 на owner-верификации, аноним без bearer при корректном `Origin` — точный HTTP 403 от protect-middleware; оба кода наблюдаются прямым loopback HTTP к тому же временному Manager (`direct_call` в тесте), без повторной постановки (posts/starts неизменны). `ValueError` адаптера при этом — только форма адаптера (без настроенного grant-токена он отказывает локально, вообще без HTTP) и доказательством кода HTTP не считается;
   - job доводится до `completed`, результат агенту — только `{"processed": N}`;
   - имитация Stop → `configured_client(...).transport is None`, результат — `link=cached` из ledger.
2. `test_cancel_running_job` (отдельная сессия/ledger/journal, один полный план)
   - submit → executor стартовал → `cancel` → `cancel_requested` → после отпуска гейта `cancelled`, результата нет.
3. `test_journal_loss_blocks_replay`
   - submit с потерей ACK, executor стартовал;
   - сервер остановлен, journal + bindings-файл удалены, поднят новый journal с другой идентичностью;
   - повторный submit: настоящий `authorize_search` падает на живом environment-observe (identity нового журнала ≠ сессии) → точный HTTP 403 по прямому запросу **до** нового POST: posts=1, starts=1; статус — `unknown`/`unconfirmed`, не успех и не второй запуск;
   - удаление Manager-ledger: прямой submit → точный HTTP 403, ledger сам не пересоздаётся, исполнений по-прежнему одно.

## Зависимости и запуск: офлайн-путь предпочтителен

Новые пакеты не устанавливаются. На этой машине уже найдены совместимые
установленные `--target`-каталоги (проверено наличием, версии из dist-info):
`Temp\opencode\wdv3-ssh-fixture-31` (asyncssh 2.24.2),
`Temp\opencode\wdv3-52-deps` (cryptography 51.0.1 ≥ требуемых 48.0.1, cffi,
pycparser, cp312-win_amd64) и `Temp\opencode\wdv3-ssh-bcrypt-512`
(bcrypt 5.0.0, для незашифрованных фикстурных ключей не обязателен).
wheel-файлов в pip-cache нет. Путь — только через `PYTHONPATH` процесса
теста, без изменений установленных сред и репозитория:

```powershell
$base = "$env:LOCALAPPDATA\Temp\opencode"
$env:PYTHONPATH = "$base\wdv3-ssh-fixture-31;$base\wdv3-52-deps;$base\wdv3-ssh-bcrypt-512"
$env:WDV3_START_MIB = '1100'
$env:WDV3_ADMISSION_SECONDS = '0'
& '.venv-manager\Scripts\python.exe' -B "$base\wdv3_52_lowmem.py" -m unittest audit.test_pod_e2e -v
```

Монитор запускает тесты при доступных ≥1100 МиБ, без ожидания и повтора
при нехватке. Во время прогона он останавливает процесс при падении ниже
850 МиБ. Сохраняется и штатная проверка резерва 768 МиБ в `GuardLease.active`.
Отказ монитора до запуска не считается результатом тестов. Подключаться к настоящему
хосту/sshd запрещено; стенд — только loopback AsyncSSH из теста.
Если прежних target-каталогов на другой машине нет, допустим прежний
изолированный путь: новый уникальный каталог под
`%LOCALAPPDATA%\Temp\opencode`, `pip install --only-binary=:all:
--target <каталог> "asyncssh==2.24.2" "cryptography>=48.0.1"` только с
официального PyPI, без сторонних индексов и без установки в venv.

## Точные команды Linux

На Linux-хосте без пода/провайдера (требуется установленный OpenSSH
клиент; версии — из `docs/remote-ssh.md` и `wdv3_server/requirements-linux.txt`;
если прежних target-каталогов нет — установка только в изолированный
новый каталог вне проекта):

```bash
command -v ssh && ssh -V
python3 -m venv .venv-manager
.venv-manager/bin/python -m pip install -r manager/requirements.txt \
  psutil==7.2.2 "asyncssh[bcrypt]==2.24.2" "bcrypt==5.0.0"
.venv-manager/bin/python -c "import asyncssh; print(asyncssh.__version__)"
.venv-manager/bin/python -c "from Scripts.low_ram_monitor import LowRamMonitor; print(LowRamMonitor().preflight())"
.venv-manager/bin/python -B -m unittest audit.test_pod_e2e -v
```

Ожидается `OK` (не `skipped`): loopback-only адреса, эфемерные порты,
временные каталоги; тяжёлых моделей/изображений нет (метаданные 125
входов, симуляторный исполнитель на ~100 шагов).

## Ограничения и найденные блокеры контракта

- SSH-эндпоинт — AsyncSSH, не OpenSSH sshd: сценарий доказывает
  production-транспорт (клиент OpenSSH + direct-tcpip) и все Manager/серверные
  контракты, но не интероперабельность с sshd-бинарником. Для sshd-варианта
  потребовалась бы отдельная серверная фикстура; здесь это запрещено.
- Потеря журнала при настоящем `authorize_search` проявляется раньше, чем
  в симуляторном тесте (`test_pod_client_pipeline.Pipeline.test_journal_loss`
  с патченой авторизацией): отказ на environment-observe (HTTP 403,
  агентский адаптер сворачивает его в `ValueError`), а не
  `blocked` на health. Тест фиксирует настоящее поведение, проверку не обходит.
- Негативные проверки не выдаются за коды HTTP через адаптер: Dot-адаптер
  сворачивает любой отказ в `ValueError`, а без настроенного
  grant-токена отказывает локально до HTTP. Поэтому точные коды
  (403 protect-middleware без bearer при корректном Origin; 403 dispatch
  у Bob на чужом ref; 403 при потере журнала/ledger) наблюдаются прямым
  loopback HTTP к тому же временному Manager без изменения ответа и без
  повторной постановки (posts/starts проверяются неизменными).
- CDN-путь: входы с `cdn_md5` не требуют PUT и `/v1/inputs/health` со
  staging (production-поведение `PodClient`/`Journal`); загрузка байтов
  этим тестом не покрывается (покрыта `test_operator_put`/
  `OriginalPipeline` в pipeline-тестах).
- Per-plan auth в approval обязан называть ровно один план
  (`contract.authorize`); серверный grants в journal называет планы
  журнала (здесь один). Два плана с одинаковыми inputs в одной сессии
  запрещены контрактом — поэтому отмена вынесена в отдельный тест со
  своей сессией/ledger/journal, а не в второй план той же сессии.
- Stop здесь — имитация (локальное закрытие сервера и отзыв lease/token/
  ssh-материала в Manager). Настоящий Stop провайдера, биллинг и
  `pod_session*`-серии — вне этого сценария (задачи 4.2/сессионный контур).
