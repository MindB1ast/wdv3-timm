# Подпись и Full/Person/Face на поде (2.4)

## Разрешение передачи

Актуальные аргументы клиента для `prepare/search` (вместо передачи `campaign`
и `keys` в `upload`): после [provision](pod-prepare.md) и резервирования
`ref` через `manager.pod_client.provision` оператор указывает в `pod-v1.json`
поле `approval` — абсолютный путь к приватному JSON **вне каталога Manager**.
Формат для сериализации оператором:

```python
dict(campaign=asdict(campaign), keys=[k.hex() for k in keys],
     plans={ref: [asdict(plan), server_grant]})
```

Это ключи проверки квитанций в порядке `campaign.requests`. Ключ оператора,
подписавшего акт, остаётся в отдельном хранилище. Конфигурацию, исходный
inventory, ключи и данные закрытой части не передавать на под или агенту.
Защитить конфигурацию и журнал от изменений агентом.

* `configured_client(directory, catalog=catalog)` для prepare,
  `configured_client(directory, access=optimizer_access)` для search.
  `upload(client, ref, plan, entry, source_path, grant=name)` и
  `client.call(ref, "submit", grant=name)`; `name=""` вне search.
  Агент передаёт только действие и локальный `ref`, его имя определяет Manager.
* До каждого PUT и submit, включая CDN и повтор при потере ACK, клиент держит
  транзакцию записи каталога. `authorize_prepare` сверяет provision и узел.
  `authorize_search` получает `LiveSearchEnvironment(session, transport)`;
  после локальных проверок он отправляет nonce, session_id, generation и
  journal_id на `/v1/environment` через тот же защищённый транспорт. Ответ
  должен совпасть с запросом и закреплёнными SSH, boot ID и томом. При отказе
  нет PUT или POST `/v1/jobs`. Эта проверка не заменяет аттестацию площадки.
  Смена SSH-пина также проверяется непосредственно перед отправкой.
* На сервере поиска передать `environment_probe=lambda:
  observe_environment(ssh_user, host_pin, volume)` из `wdv3_server.runtime`.
  Вызывать заново на каждый запрос; `volume` — проверенная точка монтирования
  с операторской меткой. Статический объект из seal не является наблюдением.

## Один план на журнал

`wdv3_server.inference.Inference(plan, entries, profiles)` принимает кортежи
`Original` и полных профилей Python. Для tag ровно один профиль; для search
один или несколько, с общей WD и словарём, активными YOLO `person`/`face`
или без них. Входы — ровно разрешённый манифест в порядке `schedule`.
`profiles_sha256 = wdv3_server.contract.digest(profiles)`, `limits_sha256 =
manifest.LIMITS`, `vocabulary_sha256` — SHA-256 байтов `selected_tags.csv`.
`versions_sha256 = inference.version_pin(settings, workspace)` заранее
утверждает код, версии, модели и бюджет модели. `settings` содержит только
`wd_models`, `yolo_models` (локальные привязки штатного `CandidateExecutor`)
и `device="cuda"`. Смонтировать проверенные веса и код только для чтения.

`create_tag_app` и `create_search_app` получают именованные `spec`, `path`,
`token`, `journal_id`, `grants`, `available`, `directory` (приватный каталог
архива), `settings`, `workspace`, `cdn_pins`. Для поиска обязателен указанный
выше `environment_probe`. Для tag HTTP-фабрика сохраняет первое событие,
дополнительный локальный `event(dict)` необязателен. Событие
`{"event":"caption","ref":...,"caption":...}` приходит после фильтрации кадра
до сообщения прогресса и следующего входа, без прогонов A–F. Для встраивания
без HTTP `inference_adapter` принимает `upload(ref)`, для tag требует
`event(dict)` и возвращает пару
`Executor, Acceptance`. HTTP использует `Uploads.install`, `staging=store`
и штатные freeze/recover/cleanup журнала.

После получения `job_id` оператор Manager вызывает
`manager.pod_archive_wire.first_caption(client, ref)` с **локальным** `ref`.
`None` означает, что запись пока недоступна. Закрытый GET
`/v1/jobs/{job}/first-caption` доступен только на сервере tag, для running
или completed. Manager сверяет идентификаторы журнала, плана и задания,
при наличии `tag_spec` также первый вход, и сохраняет ответ в `first_captions`
до возврата. Повторное чтение сохранённой записи работает без пода.
Получить её нужно до остановки процесса: раннее событие на поде в памяти.
Подпись отдельного кадра не подтверждает завершение серии. Маршрута
в MCP, Dot и агентском API Manager нет.

`version_pin` дополняет прежний `observed_versions` отдельными хешами
пода, в том числе `Scripts/region_tagging.py`, `model.py`, `wdv3_timm.py`,
`optimizer_parity.py` и модуля экспорта. Пересчитать до утверждения
нового плана; исторические ключи `observed_versions` не изменены.

`available()` должен заново измерять свободные RAM с учётом cgroup и VRAM
и возвращать `manifest.Memory` в байтах. `runtime.available()` для prepare
возвращает нулевую VRAM и самостоятельно не подходит. `workspace` — отдельно
проверенная верхняя оценка RAM/VRAM моделей и рабочих буферов. Оценка адаптера
добавляет декодирование, квадрат WD, копии evidence, все оценки и сумму
площадей окон с padding, включая перекрытия. Свыше 80 Мп окон на кадр и профиль
либо при недостатке памяти с резервом 768 МиБ — отказ до первой вырезки.
Повторная проверка перед каждым окном, обработка по одному. Оценка не является
измерением пика на целевой GPU.

## Результат и проверка

Версию **до утверждения** согласовать по [процедуре v2](pod-archive.md):
`schema=V2` одновременно в `version_pin`, фабрике и импорте. Без параметра
остаётся v1. В v2 физические строки — блоки, а не целые кадры.
Логическое содержимое `<plan.sha256>.jsonl` в `directory`: заголовок с планом, входами и профилями;
затем по одной записи на каждую пару `(index, profile)` в порядке входов и
профилей; завершение `end` с SHA-256 плана и счётчиками. Запись содержит
`identity` по канону prepare, `raw` с полным набором оценок и детекциями,
`result` с геометрией, тегами, решениями и происхождением, `caption`, `parity`
и `stages`. Растры остаются во временном хранилище кадра. Идентификаторы
стадий служат для сверки, не являются адресами живого кэша. Варианты правил
внутри серии используют те же стадии. На томе нужны место под временный
ArtifactStore, архив и поддержка hard link для публикации без перезаписи.

HTTP возвращает только `{schema, archive, sha256, size}` внутри конверта
журнала. `archive` — SHA-256 плана, `sha256` — хеш байтов файла. Приёмка на
поде повторно читает файл потоково. До удаления тома выполнить
[импорт оператором и сверку квитанций](pod-archive.md).
Отдельно нужны независимая проверка, воспроизведение на
другом поде, измеренный профиль ресурсов и подключение фабрик в образ/CLI.
Штатному пути нужны `Scripts`, корневые `comfy_*`, модули контракта и
планировщика `manager` и файлы из `Scripts.optimizer_versions`, без БД Manager.

Лёгкие проверки последовательно из корня: `.venv\Scripts\python.exe -B -m
wdv3_server.test_inference -vf` и `.venv-manager\Scripts\python.exe -B -m
audit.test_pod_client_pipeline -vf OriginalPipeline`. В первом тесте заменены
метаданные и вызовы моделей, во втором используются временные каталоги,
локальный HTTP и синтетические данные. Перед запуском проверяется резерв RAM.
