# 3.1: один процесс prepare на подготовленном Linux-хосте

`audit.pod_deploy.LinuxPrepare` различает диагностический `deliver` (только
attach) и `launch` — однократную установку привязки и запуск под guard.
Для оплачиваемой серии attach не допускается. Запускает серию только оператор через `run_series` и
`ManagerOperator` из [описания сессии](pod-session.md).

## До расходов и под guard

Требуется независимо проверенная **уже существующая** инфраструктура:
локальный образ, установленный helper, ключи, проверенный boot ID, том
`wdv3-state` (local без options), заранее инициализированные журналы.
Если для их получения сначала надо открыть платную сессию, этот маршрут
не подходит: остановиться до аренды. API gpu.nz и [tenant-проба](pod-tenant-probe.md)
не доказывают эти условия. Для обычного tenant запуск закрыт.

До расходов администратор выделяет отдельный UID 10001, пустые каталоги
`/run/wdv3-control` и `/run/wdv3-secrets` (10001:10001, 0700), приватный
`/etc/wdv3` (root, 0700). В последнем: `series-template.json` — конфиг
из п. 4 **без** `binding`; `launch.json` — независимо утверждённые поля:

```python
manifest = dict(profile="linux-rootful-v1", image=series.image_sha256,
                memory=memory_bytes, node=env.node, environment=env.commitment,
                resources=series.resources_sha256, key=hashlib.sha256(control_key).hexdigest(),
                slots=digest([slot_id(p.plan, p.session.journal_id) for p in series.portions]),
                deadline=max(p.session.deadline for p in series.portions))
```

`slot_id` из `wdv3_server.lifecycle`, `digest` из `wdv3_server.contract`.
Оператор сверяет локальную копию manifest, задаёт `Series.launch_sha256=digest(manifest)`
перед утверждением. До аренды обязательны `series.validate(quote, end)` и
`audit.pod_session_limits.preflight(series, operator, quote, completed)`;
`setup_s` не менее 15 с, с запасом на запуск, проверку и warm. Это локальные
проверки согласованности, а не удалённая проверка прав. `run_series` принимает
уже существующую генерацию и не может отменить расходы до входа в guard.

После резервирования передаётся один подписанный запрос `deliver` с полями
`launch` и `rental` в том же лимите `WIRE`. Helper сверяет HMAC, срок,
манифест и том, эксклюзивно создаёт `started-<pin>`, устанавливает `series.json`
с привязкой этой генерации и выполняет фиксированный `docker run --pull=never`.
Проверяет ID созданного контейнера перед передачей запроса процессу.
Без подтверждения запуска и attach серия не продолжается. Тайм-аут, авария
до attach или потеря ACK приводят к выходу через тот же `Rental.guard`, без
повтора команды. Stop и биллинг проверяются отдельно. Маркер, возможный
оставшийся контейнер, конфиг и том сверяет администратор; отключение SSH
не гарантирует остановки Docker. Для новой попытки нужен новый manifest.

## Условия на стороне оператора

1. Выделенный доверенный Linux-хост, обычный rootful Docker Engine, runc,
   приватные PID и cgroup v2, `0::/`, конечный `memory.max`, синхронные часы.
   Оператор отдельно проверяет происхождение образа и фиксирует соответствие
   digest утверждённого артефакта его локальному Docker image ID.
   `Series.image_sha256` — именно 64 hex локального image ID **без** `sha256:`,
   не тег и не digest манифеста реестра. Один тег ничего не подтверждает.
2. По [процедуре prepare](pod-prepare.md) выполнить `probe` в том же образе
   на том же томе. Из независимо сверенных наблюдений вычислить
   `wdv3_server.lifecycle.resources_pin(env.commitment, code_sha256,
   versions_sha256, memory_bytes)` на идентичной ревизии `lifecycle.py`.
   Это `Series.resources_sha256`. `env` включает SSH-пин, boot ID и метку тома.
   `memory_bytes` — точный лимит, а `Series.ram_bytes` и `disk_bytes` —
   минимально необходимая **свободная** память и место. Нет заявления о
   аппаратной аттестации хоста или о дисковой квоте Docker volume.
3. До запуска процесса на каждую порцию один раз выполнить обычный
   `init-prepare` на `/state/<plan.sha256>/jobs.sqlite`. Приватные каталоги
   0700 принадлежат 10001:10001, родитель — отдельный том с `.wdv3-volume`.
   Узел не получает локальный каталог Manager. Каждый элемент `slots` — полный
   конфиг штатной команды `prepare`, включая один `plans`, `grants`, `entries`,
   `challenge`, `ssh_user`, `host_pin`, `isolated`, `isolation_sha256`,
   `cdn_pins={}`, `journal_id`, `token`, `mac_key`. Только PUT. Разные
   session_id, journal_id, Bearer и MAC-ключи. Использованный журнал не
   активируется даже при перезапуске процесса.
4. В `/run/secrets/series.json` отдельно от рабочих данных:

   ```python
   config = dict(role="prepare", slots=slots, control_key=control_key.hex(),
                 binding=dict(instance_id=initial["id"], generation=initial["generation"],
                              session=initial["session"], deadline=initial["deadline"]),
                 deadline=max(p.session.deadline for p in series.portions))
   ```

   `control_key` — отдельные 32 случайных байта на запуск. Срок всего процесса
   строго раньше арендного дедлайна; `run_series` вычитает резерв Stop. Не
   округлять `binding.deadline` относительно исходного состояния. Использовать
   приватный каталог с доступом на чтение только UID контейнера и оператору.
5. Имя контейнера `wdv3-prepare`, `--entrypoint python`, аргументы **после**
   закреплённого образа: `-m wdv3_server.lifecycle`. Требуются `--network=host`,
   `--read-only --cap-drop=ALL --security-opt=no-new-privileges --runtime=runc
   --cgroupns=private --memory=<лимит> --restart=no`, UID/GID 10001.
   Без init-wrapper, GPU, публикации портов, Docker socket или дополнительных
   устройств. Только три монтирования: Docker volume в `/state`, приватный
   bind `/run/wdv3-secrets:/run/secrets:ro` и bind `/run/wdv3-control:/control`.
   Последний — отдельный пустой каталог 0700 для UID 10001 на хосте. Перед
   новым размещением подтвердить завершение предыдущего процесса и проверить
   оставшийся сокет; автоматического удаления чужого сокета при старте нет.

## Управление и проверка

`audit/pod_deploy_host.py` устанавливает администратор как отдельный
root-owned файл вне дерева проекта, без права записи SSH-пользователем.
Только он на хосте вызывает фиксированные `volume inspect`, `run` и
`container inspect`. У оператора два **разных** SSH-ключа на одном
проверенном пользователе/хосте:

* ключ данных разрешает только `direct-tcpip` к `127.0.0.1:8189`, без shell,
  PTY, agent forwarding, streamlocal и обратных пробросов;
* отдельный ключ управления с `restrict,command="..."` запускает только
  фиксированный helper, например через `sudo -n /usr/bin/python3 -I
  /opt/wdv3/pod_deploy_host.py` с точным правилом sudoers без произвольных
  аргументов. Не передавать `SSH_ORIGINAL_COMMAND` интерпретатору. У
  пользователя нет доступа к группе Docker. Не выдавать ключи и секреты
  управления Manager HTTP, MCP или Dot.

Перед передачей запроса и после ответа helper проверяет Docker `.Image`,
параметры контейнера, реальный PID и UID/GID через SO_PEERCRED и принадлежность
единственного loopback-слушателя 8189 тому же PID через `/proc`. Изменение
ID контейнера, времени запуска или PID между шагами блокирует серию. Эти
факты доверяются по SSH, отдельно от HMAC-ответа процесса через Unix socket.
Нет HTTP-маршрута lifecycle. HMAC связывает ответ с nonce, фазой, поколением,
порядком планов и журналов, сроком и идентификатором процесса. Процесс
перечитывает факты среды, лимита и свободных ресурсов; подмена одного
подготовленного JSON не считается проверкой размещения.

```python
deployment = LinuxPrepare(identity=control_identity, control_key=control_key,
                          memory=memory_bytes, environment=env, manifest=manifest)
operator = ManagerOperator(deployment, materials, catalog=catalog)
```

Для `N` порций в смете каждого направления выделить не менее
`(N + 2) * audit.pod_deploy.WIRE` байт в `install_bytes` и `setup_download`.
Это резерв протокола с запасом на SSH, не счётчик IP-пакетов. Одна команда
на фазу, максимум 55 с и не позднее остатка фазы. Потеря ответа не вызывает
повтор или выбор другого процесса. `deployment.receipts` содержит результаты
проверок в памяти оператора; это не квитанции импорта или подтверждение Stop.

`warm` один раз кодирует и декодирует 1×1 PNG и сверяет ожидаемую RGBA-identity
через настоящий `prepare.identity`. Это проверка кодеков, **не прогрев GPU**.
`activate` открывает lifespan одной очереди и её staging. Переключение
возможно только после `completed` предыдущей порции и при отсутствии HTTP
запросов. Таймер самого процесса ограничивает время жизни даже при зависании
исполнителя. Он не заменяет независимый Rental.watch и проверку биллинга.

## Ограничения

* Для gpu.nz подтверждённый оператором SSH к шаблону PyTorch сам по себе
  не доказывает наличие управляемого Docker-хоста, доступа к `/proc`,
  ограниченных SSH-ключей, cgroup и общего loopback. Способность конкретной
  площадки запустить эту схему не проверена. Вложенный Docker, привилегированный
  pod, публичный порт и проброс socket не являются запасными режимами.
* Tag/search, CUDA, evaluate и CDN в этом адаптере закрыты. Для будущего
  inference-маршрута `Materials` требует явные `schema=V2` и
  `versions_sha256`, полученный при утверждении `version_pin(..., schema=V2)`.
  Manager сверяет пин с планом и требует v2 при импорте и в ссылке квитанции.
  Переход на v1 отсутствует. Это не включает CUDA-размещение.
* `python -B -m unittest -v audit.test_pod_deploy` — только синтетика:
  доставку SSH и Linux-факты заменяют локальные фикстуры. Проверка 297
  изображений использует ASGI без сети, временные SQLite, реальные PUT,
  декодирование и HMAC. Для фактической приёмки нужны независимые проверки
  образа, Docker inspect, SSH-ограничений, сокета, cgroup и дедлайна на Linux.
