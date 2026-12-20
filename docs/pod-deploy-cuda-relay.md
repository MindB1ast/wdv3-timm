# Операторский host relay для linux-cuda-v1 (audit/pod_deploy_cuda_relay.py)

Строго операторская сторона между `audit.pod_deploy_cuda.LinuxCuda`
и resident-процессом внутри контейнера (`wdv3_server.lifecycle` +
`lifecycle_cuda`), по приватному контракту
[linux-cuda-v1](pod-lifecycle-cuda.md) и хост-профилю
[pod-deploy-cuda-host](pod-deploy-cuda-host.md). Зеркалит форму
prepare-relay (`audit/pod_deploy_host.py`, не изменён): root-owned
forced command без аргументов, доверенный root-конфиг отдельно от
недоверенного подписанного ввода, один запуск ровно по одному
действительному подписанному `deliver`.

```text
forced command: wdv3-cuda-v1
  -> python3 -IB /etc/wdv3/pod_deploy_cuda_relay.py   (без argv, euid 0 обязателен;
     -I изолирует окружение от PYTHON* переменных, bootstrap сам
     кладёт каталог скрипта в sys.path для соседних модулей)
stdin:  одна подписанная строка (<= 8192 байт c LF), как в lifecycle
stdout: строка JSON evidence + launched, затем неизменённый подписанный
        ответ процесса, затем EOF, exit 0; любая ошибка — exit 1 без вывода
```

## Доверенные файлы хоста (root-only, отдельно от ввода)

В `/etc/wdv3/` (root, 0700) устанавливаются три файла модуля —
`pod_deploy_cuda_relay.py`, `pod_deploy_cuda_host.py`,
`pod_deploy_host.py` (последние два дают проверенные
`build_argv`/`evidence`/`verify_volume` и `listener`/`digest`/`check`;
relay запускается скриптом напрямую — при пустом `__package__` он сам
кладёт свой каталог в `sys.path` и импортирует соседей топ-левел
именами, в репозитории теми же именами из пакета) — и четыре
конфига, которые агент/операторский адаптер не пишет:

- `cuda-approved.json` — объект хоста из
  `pod_deploy_cuda_host.validate_approved` ровно
  `{profile, role, image, memory, gpu_uuid, models}`;
- `cuda-series-template.json` — шаблон `series.json` **без**
  `binding`: `{profile, role, slots, limits, control_key, deadline}`,
  где `limits.host_sha256 == digest(approved)`, а image/memory
  совпадают с approved;
- `cuda-launch.json` — утверждённый launch-манифест
  (`launch_manifest` из lifecycle_cuda): relay сверяет его с
  пересчитанным из шаблона+approved; `key` пересчитывается из ключа
  шаблона, `resources` — по формуле `lifecycle_cuda.resources_pin`
  (профиль/роль/сырые слоты/лимиты + коды, см. следующую запись),
  а не копируется из stored, поэтому подмена слотов, settings или
  лимитов при неизменном манифесте отклоняется до Docker;
- `cuda-image.json` — отдельная строго сверяемая root-запись
  утверждённого образа для пересчёта resources:
  `{image: <тот же 64-hex ID, что в approved>, code: {lifecycle,
  lifecycle_cuda, cuda_service}}` с точным набором ключей и
  hex64-дайджестами файлов образа (из манифеста сборки
  `audit.pod_cuda_image`: записи `wdv3_server/{lifecycle,
  lifecycle_cuda,cuda_service}.py`). Имя файла и поля — контракт
  автору образа/оператору provisioning; relay требует именно их.

Ключ управления живёт только в шаблоне и в подписанных запросах
оператора; relay его не печатает и в ответы не включает.

## Одноразовый launch (только deliver)

`launch(request, mac)` до любого Docker-вызова проверяет: HMAC
подписи ровно по ключу шаблона; строгую схему deliver с точными
типами по `lifecycle_cuda.check_request` (набор ключей точь-в-точь;
`image/memory/environment/node/ram/vram/disk` — совпадение типа и
значения с limits, `memory` обязан быть `int`, не `2147483648.0`;
`rental.instance_id` — ровно `[a-zA-Z0-9_-]{1,64}`, session hex32,
generation настоящий int, дедлайны конечны); `action=deliver`,
`sequence=0`, `runtime is None`, профиль/роль совпадают с approved
и шаблоном;
`launch == digest(stored manifest)`, а stored-манифест равен
пересчитанному (включая `host == digest(approved)`); rental ровно
`{instance_id, session, generation, deadline}` и
`digest(rental) == request.binding`; все поля запроса совпадают со
stored (image/memory/node/environment/resources/slots/deadline);
сроки (`deadline` серии строго раньше аренды; окно `expires` как у
prepare). Затем по порядку prepare: inspect тома роли
(`verify_volume`), пустые control/secrets каталоги, эксклюзивный
маркер `started-<launch>` (повтор того же launch отклоняется до
`docker run`), установка `series.json` (0400, UID 10001, шаблон +
binding из подписанного rental), проверка окна ещё раз, вызов
ровно `pod_deploy_cuda_host.build_argv(approved)` (один одобренный
GPU UUID через DeviceRequests, read-only модели, раздельный том
роли, loopback-only приложение) и ожидание сокета с проверкой
container ID и loopback listener (`listener(pid)` из prepare).

## Relay-обмен

`relay(line)`: роль запроса обязана совпасть с approved до любого
сокета (это deployment-роль хост-профиля; фактическую роль runtime
подтверждает HMAC-контракт lifecycle внутри контейнера — relay её
не выдаёт и не подменяет). Строка обязана быть байт-в-байт
результатом `lifecycle.signed` (компактные разделители; дубли
ключей JSON отклоняются парсером) — перепробеленный ввод не
принимается. Каталоги control/secrets — только
10001:10001 0700; в secrets ровно `series.json` — обычный файл,
открытый no-follow и проверенный по фактическому дескриптору
(fstat: regular, owner 10001:10001, ровно 0400) как после установки
при launch (до `docker run`), так и при каждой повторной сверке
в relay. Соединение — Unix `/control/resident.sock`
с timeout 45 с; направление `SO_PEERCRED` такое: relay (хост,
root) видит peer-uid 10001 (процесс контейнера), а сервер в
контейнере видит relay как uid 0 и именно это проверяет в своём
`command`. Loopback listener по **фактическому peer PID**
проверяется до отправки и после ответа — включая после ответа на
`close` (процесс ещё жив и listener принадлежит ему же, хотя HTTP
уже отдаёт 503); evidence сверяется до отправки и после ответа
(идентичность неизменна), при launch сверяется container ID.
Исходная строка уходит процессу без изменений; ответ проходит без
изменений. Таймауты строгие:
docker-вызовы 8 с, сокет 45 с, опрос готовности 10 с в окне
`expires`, общий alarm 55 с — как у prepare. Никаких команд от
агента: ни argv, ни путей, ни ключей из ввода не берётся.

## Зависимости подготовки хоста (до запуска)

1. Доверенный Linux-хост с rootful Docker, runc, NVIDIA toolkit,
   приватными cgroup v2 и локальным образом по digest из approved
   (`--pull=never`); без host Docker профиль неприменим (см.
   pod-deploy-cuda-host).
2. Три файла модуля в root-only каталоге и forced command
   `wdv3-cuda-v1` в `authorized_keys` оператора — без аргументов
   и без pattern-добавок.
3. Каталоги `/run/wdv3-control` и `/run/wdv3-secrets`
   (10001:10001, 0700), тома `wdv3-state-tag`/`wdv3-state-search`
   (local, без options), read-only каталог моделей под
   `/srv/wdv3-models` (без ссылок за пределы mount, как требует
   lifecycle_cuda перед activation).
4. Каждый слот заранее инициализирован `cuda_service.init_journal`
   в том же окружении (журнал, bindings и environment-привязка на
   томе роли); пустой журнал при восстановлении не создаётся.
5. Оператор до аренды сверяет `resources_sha256` и
   `launch_sha256` по проверенным байтам исходников (как в
   pod-lifecycle-cuda) и кладёт stored-манифест в root-конфиг.

## Границы и отсутствие реального прогона

- **Реального GPU-прогона не было.** Тесты — только заглушки:
  `_run`/`_inspect`/`listener`/`install_config` и сокет подменены
  (фиктивный сокет с peer 42/10001 и listener-вызовами до/после
  обмена, включая close), root-конфиги — временные JSON,
  Docker/SSH/сеть/аренда не затрагивались, секреты не читались;
  на живом Unix-сокете relay не гонялся.
- Relay не является доказательством размещения: он лишь
  запускает контейнер один раз по подписанному запросу и дважды
  сверяет inspect/peer/listener; дальше действует контракт
  lifecycle (runtime, HMAC, uncertain-исходы без повтора).
- Потеря ACK/`deliver` после маркера одноразова: тот же launch
  второй раз не стартует никогда — нужен новый манифест
  (как у prepare). `close` процесса — не Stop аренды и не
  квитанция импорта.

## Проверка

```sh
python -B -m unittest audit.test_pod_deploy_cuda_relay
```

Покрыто заглушками: счастливый launch (точный argv хост-профиля,
установка конфига с binding, одноразовый маркер и отказ повтора),
отказы до Docker (плохой MAC, неверный launch pin, подменённый
approved/host, строгая схема deliver и лимиты при неизменном
манифесте), tamper-пересчёт `resources` (подмена limits/slots или
кодов записи образа отклоняется до Docker), полноценная фикстура
настоящего `CudaInference` + положительный relay через фиктивный
сокет (listener по peer PID до и после обмена, включая close),
отказы relay по чужой deployment-роли и дублям ключей до сокета,
script-mode импорт трёх модулей из одного каталога.
9 тестов, без Docker/GPU/сети и без чтения реальных секретов.
