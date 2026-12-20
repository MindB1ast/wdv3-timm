# Archive → history: стыковочный стенд (3.2–3.4)

Синтетическая интеграция поверх реальных функций, фазы producer/replay
отделены от Manager процессами и файлами во временной директории:

```
producer (процесс):  inference_adapter(E) ──Writer V2──> archive.v2 + receipt
manager  (процесс):  validate + PodRecords ──> terminal/ranges квитанция
replay   (процесс):  replay() ──строгий ProjectedStream──> compact.jsonl
                     + replay_receipt.json
manager-score (здесь): score_and_disclose(compact + квитанции,
                     sealed projection) ──> Catalog + journal + registry
```

`audit/test_pod_archive_to_history.py`, запуск:
`python -B -m unittest -v audit.test_pod_archive_to_history`
(гейт по резерву 768 МиБ; при недостатке тест не запускается).
Это стенд проверки стыков, не публичный доверенный API.

## Что реально связано

- **Seal и пины — из изолированной фикстуры каталога.** Тест поднимает
  настоящий sealed campaign (`test_pod_scoring_catalog`, уменьшенный
  `count=150`), строит проекцию `build_projection` с утверждёнными
  шестью целями и передаёт её в `score_and_disclose`. Единые пины:
  словарь каталога (`VOCAB_PIN`), manifest/split пины проекции,
  `expected_filter_version` — фактический digest файла фильтра
  (`file_digest(comfy_evidence.py)`), а не тестовая константа, веса
  WD/детекторов — из профилей целей (детекторы только фактические
  Full/Person/Face из синтетического определения; `bow_yolo`/
  `ribbon_sam` из `test_optimizer_store` не используются: каталог их
  больше не принимает, а `make_world` из scoring-history сознательно не
  переиспользуется).
- **Producer** пишет строки через настоящий `Writer` V2 адаптера
  (шов `_series` подменён синтетическим писателем, как в существующих
  тестах; расчёт моделей не выполняется и не доказывается).
- **Manager-validate** гоняет настоящие `validate` (Manager) +
  `PodRecords` по квитанции адаптера и фиксирует terminal счётчики
  архива (первичные, producer-declared).
- **Replay** гоняет настоящий `replay()` по квитанции и строгий
  `ProjectedStream` с `expected_refs` по утверждённым entries;
  на выходе — только compact-строки и `replay_receipt`.
- **Manager-score** (в родительском процессе, без replay/моделей)
  получает лишь compact + квитанции + доверенные ожидания проекции,
  вызывает `score_and_disclose` → настоящий временный `Catalog`,
  `PodDisclosureJournal` и `PodDisclosureRegistry` (reserve/commit с
  `authorize_db` проекции — тот самый путь из задачи 3.4).

## Негативы и повтор

- Повреждённый архив → отказ Manager-фазы, голова реестра и журнала
  не двигаются, `manager.json` не появляется.
- Обрезанный compact-поток на Manager-score → отказ scoring/disclose,
  голова реестра и журнала не двигаются, публикаций нет.
- Повтор принятого расчёта (`score_and_disclose` второй раз с теми же
  compact+квитанциями и обновлёнными головами) → `suppressed`,
  `previously_released` равен фактически опубликованным целям, головы
  и число файлов профилей журнала не меняются: второй публикации нет.

## Границы доверия

- Доверие producer'у ограничено его квитанцией и проверками Manager:
  `validate`+`PodRecords` пересчитывают строки и terminal; replay
  принимает только совпадение квитанции с планом. Самосверка одного
  узла не выдаётся за защиту от злонамеренного исполнителя.
- Manager не импортирует модели и оригиналы: на входе только compact,
  квитанции (archive/replay/terminal) и ожидания проекции; digest'ы
  весов/фильтра/профилей сверяются с проекцией, а не с потоком.
- **Первичные и повторные счётчики не смешиваются:** `terminal`
  архива — первичные producer-счётчики (wd/yolo вызовы исходного
  прогона); reuse-обнуление (`model_calls` все нули) — отдельная
  декларация replay-пути, которую Manager проверяет независимо.
- **Допуск к публикации определяет журнал, а не scoring:** все шесть
  целей считаются (квитанция расчёта содержит шесть), но публикуются
  лишь поддержанные support-политикой журнала (в фикстуре — A/C);
  остальные остаются только в расчётной квитанции.
- GPU не задействован; синтетический `_series` не доказывает
  исполнение адаптера на реальном вычислителе. Каталогная фикстура —
  уменьшенный sealed campaign (count=150), не боевая кампания.
- Manager-фаза использует актуальный делегат `_shared_caption`
  (`manager/pod_archive_check.py:76-77`); шимов в стенде нет.
