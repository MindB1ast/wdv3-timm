# Стыковочный стенд replay-цепочки (3.3/3.4)

Синтетический интеграционный стенд поверх реальных функций, в отдельных
процессах по фазам (общие данные — только файлы во временной директории):

```
producer: inference_adapter (один E) ──Writer V2──> archive.v2 + receipt
manager:  pod_archive_check.validate + PodRecords ──> ranges/rows receipt
replay:   replay() ──> ProjectedStream ──> score_replay_stream
```

`audit/test_pod_replay_projection_chain.py`, запуск:
`python -B -m unittest -v audit.test_pod_replay_projection_chain`
(гейт по резерву 768 МиБ; при недостатке тест не запускается).
Это стенд проверки стыков, не публичный доверенный API: продюсер пишет
синтетику через подменённый шов `_series` адаптера (как существующие
тесты), модели/GPU/сеть/приватные данные не задействованы ни в одной
фазе; manager- и replay-фазы дополнительно утверждают, что torch в
процессе не загружался (в replay torch и тяжёлые backend-модули
подменены заглушками, как в `wdv3_server.test_replay`).

## Несовместимости стыков (точные сигнатуры, без обходов)

1. **Приватные конфиги когорты отсутствуют.** Реальные шесть целей даёт
   `audit.cohort_search_replay.profiles(base, configs)`: читает
   `configs/candidates.json` и `configs/H-local.json`, требует
   `sha256(canonical(changes)) == DEFINITIONS`
   (`8ba1e696…a56a9c9ac4`) и строит варианты из `base["baseline_profile"]`.
   Таких файлов в репозитории нет (частные операторские данные), вызвать
   его без них нельзя. Поэтому стенд использует **явно синтетический
   набор отдельно**: определения `wdv3_server.test_replay._profile` для
   A/C/E/G-fast/G/H (person/face, пороги), и digest'ы целей в стенде —
   от этих синтетических профилей, не от когортных. Тест отдельно
   утверждает отсутствие конфигов и отказ `profiles()`.
2. **Строгий production-путь `ProjectedStream` для строк `replay()`.**
   `wdv3_server.replay.replay(source, plan, entries, profiles, labels,
   targets=None, *, prepared=None, memory=None, receipt)` отдаёт строки
   с 11 ключами (`index, ref, target, profile, profile_digest, caption,
   parity, result, weights_sha256, filter_version, model_calls`), а
   legacy-feed проектора требует ровно 8 (`_ROW_KEYS`) — прямой feed без
   фактов отклоняется, terminal не появляется (стенд утверждает и это).
   Production-режим включается явными аргументами
   `ProjectedStream(rows, *, plan_sha256, expected_replay_facts=…,
   expected_refs=tuple(entry.ref for entry in approved_entries))`, где
   факты и порядок кадров поставляются **извне потока**: точная
   `filter_version`, а по каждой цели — pin валидированного профиля, его
   имя и пины весов WD/детекторов. В этом режиме каждая строка сверяется
   целиком: точный набор ключей, полный порядок frame-major
   `index/ref/target` по счётчику позиции, `model_calls` ровно `int 0`
   (не `bool`, не `0.0`), фильтр, профиль после validate, заявленные
   веса против ожидаемых **и** против фактических `model.identity` /
   `geometry.yolo` в самом result; три receipt-поля не отбрасываются без
   проверки, fallback на 8 ключей внутри strict нет. Полнота обязательна:
   EOF раньше полного набора (например, один кадр из трёх), повтор пары
   или лишняя строка отклоняются, ошибка необратима (fail-latch без
   повторного опроса источника), и **ни terminal, ни `replay_receipt` при
   этом не выдаются**. Wire квитанции согласован: прежние поля плюс
   `by_target` (точно как terminal), `model_calls` (точный `int 0`),
   `refs_sha256 = digest(list(expected_refs))` и
   `receipt_sha256 = digest(всех остальных полей квитанции)`; структура
   `expected_replay_facts` не менялась. Shim из стенда удалён: факты
   пишет продюсер (`expected-facts.json`), replay-фаза их только
   потребляет. Старый 8-польный контракт изолированных тестов проектора
   не изменён и production-строкам не подставляется.
3. **Digest цели считается от валидированного профиля.**
   `replay` нормализует цель (`_Resolution.target = validate_profile(t)`)
   и пишет `profile_digest` по ней; `TargetBinding(code,
   profile_sha256, profile_name)` в scoring обязан нести digest именно
   валидированного словаря, а не сырого входного.
4. **`score_replay_stream` требует согласованный источник.** Её
   `_source_digests` требует `plan.role == plan.partition == "search"`,
   `plan.split_sha256 == manifest_sha256` и
   `plan.vocabulary_sha256 == vocabulary_sha256`, а `terminal` —
   `{end, counters}` ровно по числу исходных профилей с ключами
   `CALLS`. Деferred `replay_terminal` (ProjectedStream) читается один
   раз после исчерпания строк и сверяется с пересчитанной цепочкой до
   выдачи результата — раннего результата нет (проверено на подмене).
5. **Словари фикстур не совпадают между собой.** Словарь
   `test_replay` (bow/low/ribbon/hero/safe) непригоден для scoring:
   scorer сверяет `label_sha256` с отсортированными тегами references.
   Производитель стенда потому использует словарь scoring-фикстуры
   (x/y/z/secret_character/safe_rating) и per-frame label-пины под него.

**Что ещё нужно Manager для проверки квитанции.** Саму квитанцию
(`replay_receipt` после EOF; wire: `by_target` как terminal,
`model_calls` точный `int 0`, `refs_sha256`, `receipt_sha256` поверх
остальных полей) Manager должен сверить со своими независимыми
ожиданиями, а не с потоком: пины весов WD/детекторов из проверенной
доставки/реестра, digest'ы валидированных профилей целей,
filter_version из version pin кода и полный список refs утверждённых
входов. Совпадение требуется по плану, последовательности, фильтру,
весам каждой цели и refs; без внешних пинов или при расхождении
admission не выдаётся, а неполный поток квитанции не имеет вовсе.
Иными словами, квитанция связывает проверенные факты с идентичностью
источника только вместе с этой внешней сверкой. В цепочке стенда те же
факты передаются в `score_replay_stream(..., expected_replay_facts=…)`
явно и безусловно (introspection/fallback удалены; поле
`score_replay_facts="passed"` в отчёте фазы), а строгая квитанция
дополнительно сверяется в результате; первичные счётчики терминала
архива и reuse-обнуление при этом не смешиваются. Пока Manager-параметр
не приземлился в дереве, полная цепочка честно падает на этом вызове
(`TypeError` в replay-фазе) — fallback'а нет, и это ожидаемая точка
стыковки с автором Manager.

## Что проверяется

- Действительные строки: producer → Manager `validate` (диапазоны,
  `rows_verified`) → `PodRecords` по внешней квитанции адаптера
  (`{schema: V2, archive: plan_sha, sha256, size}`) → `replay` по всем
  шести целям (18 строк из 3 входов), terminal архива сохранён.
- Ноль новых модельных вызовов: `model_calls == 0` на каждой строке
  replay и в reuse-квитанции scoring; torch не загружается ни в одной
  фазе. Строгая квитанция проектора присутствует после EOF и покрывает
  все шесть целей.
- Раннего результата до проверки источника нет: битое тело архива →
  replay-фаза завершается отказом с `rows_emitted == 0` и без файла
  результата. Отдельная регрессия: при двух refs и всех целях первого
  кадра EOF без второго кадра — отказ без terminal и без квитанции;
  дубли refs в конструкторе и перестановка кадров отклоняются; негативы
  отдельных полей проверяются на первом `next()` (или полной матрицей),
  чтобы отказ по EOF не маскировал ошибку поля.
- Отказ при подмене: расхождение хеша/квитанции, чужие ключи строки.

## Границы

Стенд не доказывает GPU-исполнение адаптера (реальный `_series` с
моделями здесь подменён синтетическим писателем строк через настоящий
`Writer` V2), не запускает реальный `cohort_search_replay` и не является
поводом для допуска кампании: это проверка стыков сигнатур и фаз.
