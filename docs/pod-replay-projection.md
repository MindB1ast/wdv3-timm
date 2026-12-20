# Компактная проекция replay на поде (`wdv3_server/replay_projection`)

`wdv3_server/replay_projection.py` выполняется там, где уже есть полные
результаты replay (под / верифицированный replay-проход), и превращает
их в компактный поток для ноутбука. Полный `result` (decisions,
детекции, геометрия, settings, raw-оценки) на клиент не уходит:
ноутбук получает только `general`, метаданные строки, commitment
parity и позицию в последовательности. Модуль не импортирует
потребителя replay и не меняет его; вызывающий код сам подаёт строки
`replay(...)` в проектор. Приёмка архива оператором (задача 3.2,
`pod_archive_check`) и полная верификация replay остаются отдельными
допусками выше по цепочке — проекция их не заменяет и не повторяет:
она предполагает, что входные строки уже получены из верифицированного
прохода, и только связывает их канонически.

## Интерфейс

```python
from wdv3_server.replay_projection import ReplayProjector, project_stream

projector = ReplayProjector(plan_sha256=source_plan.sha256)
for row in replay(...):                    # готовые верифицированные строки
    compact = projector.feed(row)          # -> компактная строка на ноутбук
    send_to_laptop(compact)
terminal = projector.finish()              # {"end", "sequence_sha256", "rows", "by_target"}
send_to_laptop_terminal(terminal)

# Типизированный одноразовый поток с финалом: терминал существует
# только после исчерпания входа и читается адаптером ровно один раз
# в этот момент (без list и без повторного запуска):
stream = ProjectedStream(replay(...), plan_sha256=source_plan.sha256)
result = score_replay_stream(stream, ..., replay_terminal=stream)

# или sink-вариант project_stream; терминал появится в sink только
# после исчерпания входа, адаптер читает его там же один раз:
sink = []
rows = project_stream(replay(...), plan_sha256=pin, terminal_sink=sink)
result = score_replay_stream(rows, ..., replay_terminal=sink)
```

Входная строка — ровно форма replay:
`{index, ref, target, profile, profile_digest, caption, parity, result}`.
`parity` обязана быть словарём штатного `frame_signature(result)` с
ключами `{pixels, model, tags, regions, rules}` (pin-64): проектор
пересчитывает подпись из полного `result` чистой хэш-функцией (моделей,
фильтров и декодирования нет) и отказывает при расхождении. Именно
здесь, на поде, полный результат доступен; на ноутбуке пересчёта нет.

## Компактная строка и последовательность

Проектор отдаёт ровно:

```text
{index, ref, target, profile, profile_digest,
 general, parity_commitment, seq}
```

- `general` — валидированная копия `result.merged_tags.general`
  (dict тег→оценка; ключи — валидные теги, значения — конечные
  `int`/`float` в `[0,1]`; копия отделена от исходного результата).
- `parity_commitment = digest(["pod-parity-v1", index, ref, parity])`.
- `seq` связывает фактическую последовательность:
  `seq0 = digest(["pod-replay-projection-v1", plan_sha256])`, дальше
  `seq = digest([prev_seq, [index, ref, target, profile,
  profile_digest, [[tag, score]...sorted], parity_commitment]])`.
  Порядок подачи — часть доказательства: перестановка, вставка,
  пропуск или правка любого поля разрывает цепь на ноутбуке.

Терминал проекции: `{end: plan_sha256, sequence_sha256: последний seq,
rows, by_target}` (счётчики по target-индексам строками). Он не равен
терминальному хвосту первичного архива (счётчики моделей source):
это две разные квитанции разных проходов, адаптер держит их раздельно.

## Границы доверия

- Проектор не верифицирует стадии, окна, профили и воспроизведение
  результата из архива — это зона `pod_archive_check` (3.2) и
  потребителя replay (3.3). Поддельная строка, честно пропущенная
  через проектор, получит честную цепочку; защита от неё — upstream.
- Паритет пересчитывается из переданного `result`; если вызывающий код
  подал неверифицированную строку, проектор лишь свяжет её поля.
- Ошибки — один общий `ReplayProjectionError` без содержимого строк;
  после `finish()` подача и повторный `finish()` запрещены. Любая
  ошибка upstream/feed/finish необратимо защёлкивает `ProjectedStream`:
  повторные `next()` сразу бросают `ReplayProjectionError`, не опрашивая
  upstream снова, и терминал не появляется никогда.

## Проверка

Покрыта синтетическими тестами в
`audit.test_pod_scoring` (`test_projection_pod_side_parity_and_terminal`
и интеграционный сценарий 1→6 через проектор в адаптер): компактность
строк, отсутствие decisions/result, копия general, терминал только
после исчерпания, отказы на битой/чужой parity и изменённом result.
Тяжёлых операций, сети и моделей нет.
