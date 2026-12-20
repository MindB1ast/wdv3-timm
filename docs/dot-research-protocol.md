# Dot research protocol (add-dot-optimizer-research-loop, tasks 2.3–2.4)

Строгий версионированный формат ответа Dot на один ход исследования и
адаптер координатора к отдельному stdio-отправителю моста. Реализация:
`manager/dot_research_protocol.py` (валидатор) и
`manager/dot_research_sender.py` (клиент отправителя). Тесты:
`audit/test_dot_research_protocol.py` (ядро, без MCP),
`audit/test_dot_research_sender.py` (venv с `mcp==1.30.0`, изолированная БД).

## Конверт ответа (schema_version 1)

Один JSON-объект, ровно эти поля плюс единственная полезная нагрузка,
имя которой совпадает с `action`:

```json
{
  "schema_version": 1,
  "cycle_ref": "cycle-fixture-1",
  "turn": 2,
  "snapshot_digest": "<64 hex>",
  "action": "propose",
  "reason": "short justification",
  "propose": { "...": "..." }
}
```

Жёсткие правила (любое нарушение отклоняет **весь** ответ, без частичного
принятия):

- дублирующиеся ключи JSON запрещены (парсер с `object_pairs_hook`);
- нечисловые значения запрещены: литералы `NaN`/`Infinity` и числа,
  переполняющиеся в бесконечность (`1e999`), отклоняются;
- `cycle_ref` должен совпасть с активным циклом; `turn` — с ожидаемым
  номером хода (целое, не bool); `snapshot_digest` — с дайджестом
  отправленного снимка (64 hex, строчные);
- неизвестные поля на любом уровне запрещены; ровно одна полезная
  нагрузка из `inspect`/`propose`/`finish`, совпадающая с `action`;
- размер ответа ограничен политикой (`max_response_bytes`, по
  умолчанию 64 КиБ); свободный текст никогда не интерпретируется как
  операция.

## Полезные нагрузки

### inspect — запрос уточнения

```json
"inspect": {"ref": "ref-frame-1", "kind": "frame", "page": 1, "limit": 10}
```

`ref` — непрозрачная ссылка из выданных циклу (2.1), `kind` обязан
совпасть с её типом (`frame|source|tag|result|coverage`), `page>=1`,
`1<=limit<=policy.max_inspect_limit`.

### propose — гипотеза с кандидатами

```json
"propose": {
  "hypothesis": "lower region threshold improves recall",
  "control_ref": "ctrl-baseline",
  "expected_effect": "recall up",
  "candidates": [
    {"name": "cand-a", "changes": [
      {"op": "set_region_threshold", "detector": "bow_yolo",
       "category": "general", "value": 0.3}
    ]}
  ]
}
```

Каждый кандидат проверяется штатным `optimizer_contract`
(`validate_candidate` по границам политики и baseline-профилю +
`apply_changes`); дайджесты итоговых профилей возвращаются координатору
в `ValidatedResponse.candidate_digests` (порядок = порядок кандидатов,
дубликаты внутри ответа запрещены). Операция вне разрешённых политикой
границ, строка вместо числа, bool вместо числа, пустой список
изменений или один плохой кандидат среди хороших — отклоняют весь
ответ. Исполнение валидатор не разрешает: дальше `plan(check_cache=true)`
и повторная проверка разрешения перед `enqueue` — дело координатора (3.1).

### finish — завершение с обоснованием

```json
"finish": {
  "conclusion": "no further allowed experiments",
  "grounds": [{"ref": "result-1", "note": "covered"}],
  "unknowns": ["face-only subset"]
}
```

`grounds` — непустой список ссылок, каждая обязана существовать в
известных ссылках цикла; `unknowns` — список строк (может быть пуст).

## Политика (`DecisionPolicy`, передаётся локально координатором)

```python
DecisionPolicy.from_mapping({
    "cycle_ref": "...",
    "bounds": {...},              # optimizer_contract.validate_bounds
    "baseline_profile": {...},    # optimizer_contract.validate_profile
    "inspect_refs": {"<ref>": "frame", ...},
    "control_refs": {"<ref>", ...},
    "known_refs": {"<ref>", ...},        # опционально; иначе объединение выше
    "max_response_bytes": 65536,         # опционально
    "max_candidates": 6,                 # опционально
    "max_inspect_limit": 50,             # опционально
})
```

Интерфейсы для соседних задач: 2.1 поставляет `inspect_refs`/`known_refs`
и снимок (её `snapshot_digest` передаётся ожидаемым аргументом);
3.1 вызывает `parse_response(raw, policy=..., expected_turn=...,
expected_snapshot_digest=...)` после `result` по `task_id` и работает с
`ValidatedResponse` (для propose — `candidate_digests` для дедупликации).

## Отправитель (2.4): отдельный процесс, env и запуск

`DotResearchSender` ходит в настоящий `python -m dot_bridge.sender`
(stdio MCP, инструменты `submit/status/result/cancel`). Зависимость
`mcp` ленивая: импорт адаптера работает без неё.

```python
sender = DotResearchSender(
    db_path=Path(".../bridge.sqlite3"),     # файл обязан существовать
    target_subject="auth0|...",             # адресат из разрешения
    sender_python=Path(".../venv-http/Scripts/python.exe"),
    repo_root=Path("C:/.../wdv3-timm"),
    allow_project_materials=False,          # явный opt-in для kind=research
)
await sender.submit(text, idempotency_key="...", kind="synthetic")
await sender.status(task_id)
await sender.result(task_id)
await sender.cancel(task_id)
```

Дочерний env собирается минимально и изолированно: только базовые
ос-переменные плюс `DOT_BRIDGE_DB_PATH`, `DOT_BRIDGE_TARGET_SUBJECT`,
`DOT_BRIDGE_ALLOWED_SUBJECTS=<target>` (без него мост не создаст outbox
событий для адресата), `PYTHONPATH=<repo>` и — только при opt-in —
`DOT_BRIDGE_ALLOW_PROJECT_MATERIALS=1`. Чужие `DOT_BRIDGE_*` и ключи
control-plane в процесс отправителя не наследуются. Проверки до
спавна: файл БД существует, интерпретатор и точка входа есть, адресат
каждого вызова равен настроенному, текст ≤ `max_text_bytes`, вид —
`synthetic|research` (research — только с явным bool-opt-in). Ошибки инструментов
поднимаются как `SenderToolError` с одним лишь кодом причины
(например `synthetic_template_required`); недоступность процесса —
`SenderUnavailable`. Отдельный запуск отправителя вручную не нужен:
адаптер поднимает его на каждый вызов; для ручной проверки достаточно
того же окружения и команды `python -m dot_bridge.sender` из корня repo.

## Снимок для Dot (2.1, `manager/dot_research_snapshots.py`)

`build_dot_snapshot(api, grant_name, run_id, cycle_ref)` строит
обезличенный снимок одного разрешённого запуска только через штатные
сервисы: `run_access(..., search=True)` на каждый грант/поверхность,
`optimizer_data.search_snapshot`, память — проекция
`search_trials`/`project_memory` с whitelist-полями. Координатор не
получает путей, внутренних ссылок, имён детекторов или артефактов:
наружу — непрозрачные cycle-ссылки (`frame_*`, `result_*`, `trial_*`,
`source_*`, `tag_*`), дайджесты снимка/baseline/методики и счётчики
попыток. Ссылки не переносятся между циклами (дайджест включает
`cycle_ref`); два запуска одного цикла собираются
`build_cycle_snapshot(api, [(grant, run), ...], cycle_ref)` — result-
ссылки уникальны по `(run, position, attempt)`, кадры дедуплицируются
по пиксельной идентичности.

Покрытие и план — **разные проекции, не смешиваются**:

- `positions[]` — факт по квитанциям: `receipt` =
  `complete|partial|unavailable`, `receipt_verified`, `ready` (готов
  только при complete-квитанции завершённой попытки; failed/stopped
  никогда не ready), `complete/missing` — только при проверенной
  квитанции. Чтение — исключительно `optimizer_memory._worker_result`.
- `planned[]` — до запуска: `plan_cache_projection(...)` /
  `plan_profiles=` в билдере вызывает настоящий Manager worker
  (`api._plan_in_worker`, `check_cache`) и отдаёт `ready`,
  `estimated_calls`, `deferred_regions`, `invalid_inputs`,
  `missing_resources` по профилям. Наличие сырых оценок само по себе
  покрытие не засчитывает.

`DotSnapshot.to_dict()` — публичная форма; `inspect(ref, page, limit)`
отдаёт ограниченные страницы: кадр (пустая страница, если дельт нет —
не ошибка), источник, тег, trial, покрытие, результат позиции,
плановую запись. `protocol_refs()` даёт `DecisionPolicy` готовые
`inspect_refs`/`control_refs`/`known_refs`.

## Исторические подсказки (2.2, `manager/dot_research_history.py`)

`classify_historical(data, *, expected_frames=None,
expected_vocabulary_sha256=None, expected_profile=None, variant=None)`
/ `load_historical_file(...)` различают
`complete|partial|absent|incomparable|corrupt`. Сравнение идёт по
идентичностям, а не по числу тегов: лишние кадры исключаются
(`extra_frames`), дубли не засчитываются дважды, подменённые
(`image_sha256` ≠ ожидаемому) исключаются; отсутствующий ожидаемый
словарь или профиль — `incomparable`, а не сопоставимость. В
`blind4` результаты вариантов лежат раздельно в `variants[<name>]`
(`accepted_general/character` + provenance на кадр), а
`evaluator_provenance.frames` — только счётчики оценщика по всем
вариантам и результатом варианта не являются; классификация
варианта требует явного `variant=` (A и B не смешиваются).
`HistoricalHint` — всегда `is_receipt=False`: отсутствие
`raw_scores` и частичность явны, повышение подсказки до квитанции
запрещено. Пробелы provenance считаются и кодируются как
`provenance_incomplete`.

## Дельты и пилот (3.5 / 4.1)

`manager/dot_research_deltas.py`: `build_deltas(baseline, profiles, *,
provenance_by_profile=None, evidence_by_profile=None,
human_decisions=None)` — gained/lost по кадрам/категориям/тегам,
источники и победитель по профилям. Пересечения берутся из
проверенной реконструкции (`comfy_evidence.apply_filters` →
`decisions` со `status='accepted'`, причины `merged`/`lower_score`):
записываются **все** принятые источники, победитель не считается
единственным автоматически; без evidence — не более одного источника
из provenance, без provenance — явный `unknown`. Эффект
better/worse/unknown — по решениям пользователя (последнее решает);
нерешённые и безысточниковые дельты — ограниченная слепая очередь
`blind_queue()` без имён профилей, с дедупликацией по
`(frame, category, tag)`; знаменатели — в `denominators`.

`manager/dot_research_pilot.py`: `build_pilot_profiles(baseline,
bounds)` строит A–F штатными операциями контракта (D: face отдельно
от person — план это гарантирует), `evaluate_pilot(results,
expected_frames, ...)` офлайн проверяет 24 ячейки и пары
B−A/C−B/D−A/E−C/F−C/F−E, блокируясь при пропущенных ячейках или
ненулевых вызовах моделей. Строгие предусловия: ровно 4 уникальных
кадра, `complete=True` в каждой доверенной ячейке, явный int-0
инференса, обязательный план; независимость face доказывается
структурным executor-proof, привязанным к дайджесту плана D
(одинаковые с A теги допустимы и не блокируют).

**Контроль cancel (координатору, задача 3.x):** адаптер перед
`cancel` сам сверяет `task_id`+`target_principal` через `status`, но
принадлежность именно этому циклу проверяет координатор по своему
журналу: отменять можно только ID, записанный как отправленный этим
циклом/ходом; чужое задание того же адресата не отменяется никогда.

## Дельты: строгая семантика (3.5)

- Сравниваются только кадры, присутствующие с обеих сторон пары;
  отсутствующий кадр — `incomplete_frames`, а не пустой набор (ложные
  потери не фабрикуются).
- Неизменный тег со сменой источника/победителя — отдельная
  `changed_source`-дельта (в gained/lost не входит).
- `blind_queue(limit)`: `limit=0` → пусто; без аргумента —
  `dispute_limit` сборки (по умолчанию 20 за весь вызов).
- Связка с evidence проверена на настоящих `decisions` из
  `comfy_evidence.apply_filters` (тест под `.venv` с torch):
  источники — только accepted-решения, победитель — `merged`.

## Операторская очередь (граница интерфейса 3.5)

Существующая очередь Manager (`optimizer_review`) показывает вопросы
только из записанных memory-trials с реальными привязками
`(image, version, region, owner, tag)`; `blind_queue()` отдаёт лишь
payload без профилей/привязок. Поставить вопросы в очередь может
только координатор через штатный `record_trial` с настоящими
привязками из Manager-сервисов; фабриковать привязки из офлайн-
наборов тегов нельзя — это блокер прямого enqueue из дельт.
Актуальные решения читаются координатором через review-доступ
(`feedback_history`/`_human_head` по identity) и передаются в
`build_deltas(human_decisions=...)` (последнее решение побеждает).

## Пилот A–F: строгие предусловия (4.1)

`build_pilot_profiles`: у всех букв `full=0.15` (character порог =
baseline), person/face включены явно по таблице, E снимает исходный
`allowed_tags` у face (`[]`), D/F ставят список, все прочие
детекторы baseline отключены; итоговые значения проверяются в
построенном профиле, несовместимый baseline/bounds отклоняется.
`evaluate_pilot` требует: ровно 4 уникальных ожидаемых кадра; все
24 ячейки присутствуют и не `complete=False`; план передан и D
соответствует ему; нулевой инференс подтверждён явно
(`model_inference_calls` — int 0, отсутствующий/строковый =
`inference_unverified`); независимость face доказывается планом +
полными D-ячейками + флагом executor-доказательства
`face_reuse_only_ready` + фактическим отличием D от A. Доказательство
выполнено настоящим `CandidateExecutor.plan(mode="reuse_only")` на
фикстуре: D ready, estimated_calls=0, хуки не вызывались (тест под
`.venv`; под `.venv-manager`/venv-http тесты корректно пропускаются
при отсутствии numpy/torch).
