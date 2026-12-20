# Операторский адаптер истории: score → disclosure journal (3.4)

`manager/pod_scoring_history.py` — единый операторский путь от
компактного потока до записи в настоящей истории публикаций:
`PodDisclosureJournal` (дисковый журнал под операторским корнем),
заякоренный в `PodDisclosureRegistry` поверх Manager `Catalog`.
Публичный вход ровно один — `score_and_disclose`; раздельного
`disclose(result)` для произвольно собранных caller-словарей нет.

## Интерфейс

```python
from manager.pod_scoring_history import score_and_disclose

summary = score_and_disclose(
    compact_rows, projection,
    catalog=catalog, grant_name=grant_name,   # свежий OptimizerAccess при финале
    journal_root=operator_journal_root,
    registry=PodDisclosureRegistry(catalog),
    expected_head_sha256=tracked_journal_head,       # внешние, обязательные
    expected_registry_head=tracked_registry_receipt,  # оператор ведёт сам
    campaign=campaign, keys=operator_keys,
    references=search_labels,
    general_vocabulary=vocab_csv_bytes,
    terminal=primary_tail,
    reuse_receipt=ReuseReceipt(True, "reuse_only", {...нули...}),
    # replay_terminal/targets не принимаются: поток — строгий
    # ProjectedStream с фактами из проекции, receipt проверяется внутри
    profile_headers={...}, spool_dir=operator_private_dir,
)
```

Внутри: `score_with_reverification` (поток без открытой транзакции
каталога) → независимая квитанция расчёта → `journal.disclose` с
authorize-callback внутри reserve (см. ниже). Возврат —
операторская сводка: `calculation_receipt` (+ его digest), decision
флаги/головы и **обязательный** `registry_receipt` из решения
журнала в точной форме `{seq, head_sha256}` — адаптер
`registry.head()` после disclose ради приписывания **не** вызывает.
В возврате нет selected, рейтингов/метрик и закрытых данных.
Агентского представления адаптер не строит. Временные spool'ы после
публикации удаляются во всех исходах (успех, отказ, неопределённость);
неудачное удаление на успехе — `spool_cleanup_failed: true` в сводке,
на отказе — атрибут исключения, исходный отказ не скрывается.

## Строгий replay-путь (обязателен)

Публикация возможна только по строгому пути: проекция обязана нести
утверждённые цели и `expected_replay_facts` (зафиксированы каталогом
до чтения строк: цели после `validate_profile`, совместимость по
всем закреплённым source-профилям под digest'ом плана — целая
теггер-сигнатура, labels строго равен словарю манифеста, только
включённые YOLO Person/Face с совпадающими параметрами и
однозначными весами, версия фильтра от оператора);
`score_and_disclose` отказывает без фактов и при расхождении
`projection_digest` **до** чтения первой строки (digest повторно
сверяется в квитанции расчёта после скоринга). Набор фактов никогда
не берётся из самих replay-строк. Скоринг идёт через
`score_replay_stream(..., expected_replay_facts=...)`, и выданный результат обязан нести
`replay_receipt` под `scoring_sha256`: точная wire-форма проектора
(`plan/sequence/rows/filter_version/targets/by_target/model_calls=0/
refs_sha256` + `receipt_sha256` по остальным полям), сверяемая с
фактами проекции, `TargetBinding`-привязками и снимком. Legacy/no-
receipt результаты при публикации отклоняются; low-level legacy
остаётся только для автономных расчётов в самом `pod_scoring`.
Digest receipt включается в квитанцию расчёта ниже.

## Квитанция расчёта и отказ от самосогласованных словарей

Результат, публикуемый адаптером, рождается внутри того же вызова
(`score_with_reverification`), а не принимается снаружи. Адаптер
дополнительно фиксирует квитанцию из реальных полей:
канонический `projection_sha256` проекции (пересчитан из всех полей,
включая исходный `source_plan` как данные, записи и вложенные
профили), `scoring_sha256`, digest source-плана, пересчитанные
digest'ы source-профилей, коды/имена/pin'ы целей, digest
`report.profiles`, replay-sequence и `values_sha256` по кодам —
каждый пересчитан из verified-строк spool'а, а не взят из словаря
результата на веру. Поддельный, но самосогласованный словарь
(пересчитанные digest'ы при подменённых значениях) этими сверками
отсекается до журнала; spool-подмена ловится самим spool'ом.

## Авторизация внутри reserve (`authorize_db`)

Адаптер передаёт в `disclose` authorize-callback по реальной
сигнатуре журнала: `authorize_db(db) -> True` реестр вызывает внутри
своей Catalog-транзакции reserve/commit/no-op-head после integrity
проверок, допуская только точный `True`. Callback: свежая slim-
конфигурация из хранилища (`pod_api.access_from_storage` — чтение
конфига без DB-записей и второго открытия), тот же принятый `db`,
`pod_api.run_access_in_transaction` (общий хелпер из `search_access`
для уже открытой транзакции: требует `db.in_transaction` и привязку
соединения к файлу Catalog гранта по `PRAGMA database_list`, затем
policy-run, queue-scope, split/reveals), сверка grant/run/split с
проекцией, `_bound_run` и `assert_search_open`. Реестр обязан быть
привязан к тому же Catalog, что и грант-проверки: адаптер до любого
обращения сверяет файл реестра с файлом catalog (смешение config
Catalog A с БД реестра B отклоняется). Это единственный путь:
адаптер всегда передаёт только `authorize_db=...` без introspection
и без fallback'ов.
Если журнал не принимает `authorize_db` (старый API), вызов
отклоняется на границе до любой записи, и адаптер отказывает без
выдачи. Отказ callback'а внутри reserve — доказанный отказ журнала,
не публикация. Никакого второго открытия Catalog на этом пути нет.

## Внешние головы и неопределённый исход

Обе expected-головы обязательны и внешние: оператор ведёт журнал-
голову и registry-receipt вне адаптера. Адаптер их не подставляет
текущими значениями из хранилищ — `head_state()` читается только
для сверки когорты; устаревшая внешняя registry-receipt при
актуальной локальной голове (включая no-op путь) отклоняется
журналом, а адаптер свежую не подставляет.

Классификация исходов — только по явным исключениям автора журнала,
не по изменению головы (чужой конкурентный commit тоже двигает
голову) и не по тексту ошибок: `DisclosureUncertain` —
неопределённый исход с подтверждённым append'ом (`applied=True`,
`registry_receipt=None`, `reservation_id`/`local_head_after` от
автора); `DisclosureError` — доказанный отказ без публикаций; любое
иное исключение после входа в disclose (включая сбой сборки сводки
после commit) — неопределённое с `applied=None` (недоказуемо).
Отсутствующий или битый `registry_receipt` в решении по allowed-
батчу — неопределённый исход с `applied=True` без выдачи. Сбой
чтения головы после возможной записи не считается доказанным
отказом. Адаптер ничего не возвращает и **не заявляет rollback**.
Восстановление — операторский шаг через `registry.reconcile` автора
журнала по head_state и bound receipt; повторный вызов после
reconcile идёт уже с актуальными головами. Временные spool'ы после
попытки публикации удаляются при любом исходе; неудачная очистка на
отказе не скрывает исход (флаг на исключении), на успехе — флаг
`spool_cleanup_failed` в сводке.

## Граница доверия к первичному потоку

Первичные `rows`, `replay_terminal` и `terminal` (source-счётчики)
адаптер получает от вызывающего кода как уже проверенные артефакты
под-проекции/replay на поде: он сверяет их seq-цепочку, привязки к
плану/проекции и счётчики, но происхождение потока (реальный архив,
его проверка 3.2 и верификация replay) — отдельная граница и
ответственность подключающего автора; адаптер её не удостоверяет
и не подменяет. Секреты и эталоны в поток не входят по построению
проекции (только general + метаданные + commitments).

## Узкий стык с чужим журналом (явно)

Единственная приватная точка — read-only импорт
`pod_disclosures._cohort_lines` для канонического хеша когорты.
Записи через неё не делаются: публикация — только публичные
`open/head_state/disclose`, реестр — `identity_for`. Отсутствующий
журнал не создаётся (genesis — отдельный операторский шаг до
адаптера); при отказе до записи журнал и реестр не трогаются.

## Проверка

`.venv-manager\Scripts\python.exe -B -m unittest audit.test_pod_scoring_history`
— интеграция на настоящем seal (синтетическая временная Manager-БД из
фикстуры каталога) → `score_with_reverification` →
`score_and_disclose`: публикация и повтор, подделки результата/
spool'а с пересчитанными digest'ами, отзыв гранта и подмена run
посреди потока через свежий конфиг, authorize-callback'и обеих форм
и строгая форма registry_receipt, чужие/устаревшие внешние головы
(включая stale registry receipt на no-op), rollback хранилищ с
уцелевшим пином, закрытие через `optimizer_evaluation_finals`,
сбой registry-commit между локальным и реестровым коммитом
(неопределённый исход без rollback-заявления), очистка spool'ов во
всех исходах. Сети, рабочих данных и моделей нет; резерв
768 МиБ не затрагивается (пик с PIL-фикстурой ~25 МиБ).
