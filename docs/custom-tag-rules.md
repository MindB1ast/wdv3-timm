# Правила тегов

## Быстрый старт

Откройте **Workflows → WDV3 Tests → 06 Custom Tag Rules** и нажмите «Запустить».
`Tag Rule Example` отдаёт фиксированные оценки для двух людей. Картинка и
модели не нужны. В первом Inspect переключитесь с Merged tags на `body #1`:
свои теги — `hat`, агрегат — `hat, red_eyes`. У `body #0` останутся синие глаза.
В «Правила кадра» видны источник, получатель, этап, снимок и оценки до и после.
Вклад `pigeon-toed` снят с лица только для caption. На локальной стадии
Inspect перечисляет ожидающие правила. В JSON ищите `own_snapshot`,
`aggregate`, `merged_tags`, `rule_history` и `pending_rules`. Для компактного
экспорта включите `include_aggregate`, `include_caption` и `include_history`.

**Для своих изображений:**

1. Добавьте Custom Tag Rule → `custom_rules` на Region Tag Rules → YOLO Detector
   или SAM Text / Region Settings → Tag Image / Regions или Tag Folder.
   Подключайте правило лица к правилам **дочернего** детектора лица.
   Для передачи цвета глаз: aggregate, self, own, parent, general, selected,
   `tag_regex = .*_eyes`, copy. При подключении к источнику anchors привязан к нему.
2. Для повторной обработки: Collect Evidence → Filter Tag Sets → Apply Tag Rules
   → Merge Tag Sets → Inspect. Здесь задайте `anchor_sources` явно, например
   `person/face`. Для замены настроек через Filter Tag Sets или Apply Filters
   передавайте **все** исходные YOLO и SAM с теми же именами, деревом, геометрией
   и параметрами подготовки WD. Изменение вырезки требует новых оценок.
3. Дайте каждому шагу свой `rule_id`. Подайте цепочку в `previous_rules` следующей
   ноды либо соедините две цепочки через Combine Tag Rules (first → second).
   Apply Tag Rules заменяет отдельный план; собирайте его перед Apply. Для условий
   используйте Tag Rule Condition, для all/any подключите left и right, для not — left.

**07 Basic Rule Copies** сравнивает базовую ветку и 15 пар с одинаковыми оценками.
В Copy Basic Rule исходное поле на выходе `rules` нейтрализовано, копия изначально
выключена. Включите `enabled` для замены. В демонстрации она уже включена.
Адаптер `recipe.field/value` применяется в исходной точке фильтрации, до
самостоятельного Apply: так сохраняются глобальные ограничения и порядок конфликтов.
Подключайте отдельную копию только к Region Tag Rules.

| Поле (также regex, где есть) | Откуда → куда | Условие и действие |
|---|---|---|
| general_threshold, character_threshold | self → local | оставить оценки строго выше порога, нейтральное поле 0 |
| remove_from_regions | self → local | убрать совпадения, включая ручные |
| allowed_tags | self → local | пересечь с непустым белым списком |
| add_to_regions | self → local | добавить ручные оценки при наличии региона |
| remove_from_full | full → contribution | при детекциях убрать совпадения из вклада кадра |
| require_full_confirmation | self → contribution | убрать вклад без подтверждения full, сохранить тег региона |
| only_from_source | все → contribution | пропускать совпадения только от объявленных владельцев |
| full_image_only_tags | все → local и caption | исключить из регионов; null — штатные defaults, [] — без списка |

**08 Tag Rule Preset** сохраняет `face_copy_demo` через выход `postprocessing`.
Вторая ветвь читает поставляемый `Example: custom_rule_demo`. Для проверки своей
копии обновите список пресетов, выберите `Saved: face_copy_demo` и отключите
Save или задайте новое имя перед повторным запуском. Можно также сохранить
подключённые детекторы с вложенными правилами через Save Pipeline Config.

Все демонстрации с проверками (из корня проекта, `$c` — путь к ComfyUI):

```powershell
& "$c\.venv\Scripts\python.exe" -B -m audit.verify_change --worker test_custom_rules_ui temp/rules-ui.json $c
```

Фиксированные ожидания: `audit/fixtures/tag_rules.json`. Команда работает во
временной папке, печатает PASS по случаям и возвращает ненулевой код при ошибке.

## Формат

Цепочка — массив операций в порядке исполнения. Пример JSON:

```json
{"operation":"custom_rule","schema_version":1,"id":"eyes","enabled":true,
 "phase":"aggregate","anchors":{"relation":"regions","sources":["person/face"]},
 "source":{"relation":"self","reading_set":"aggregate"},"target":{"relation":"parent"},
 "tags":{"category":"general","mode":"selected","literal":["smile"],"regex":[".*_eyes"]},
 "condition":{"test":"regions_exist","area":{"relation":"parent"},"quantifier":"any"},
 "action":"copy","score_policy":"max"}
```

| Этап | Чтение | Цель |
|---|---|---|
| local | текущий own | self, parent, children, descendants, full |
| aggregate | own после local либо текущий aggregate | те же связи, пишем в aggregate |
| caption | own или aggregate | contribution (вклад anchor), caption (результат); move запрещён |

`anchors` выбирает `regions` или `full`. Внутри одного `image_id`:
`body:a ← face:x ← eyes:i`, `body:b ← face:y`. Для x self=x, parent=a,
children и descendants содержат i. Для a descendants содержит x и i.
Переходы только по `parent_region_uid` → `region_uid`. Нет родителя — пропуск,
нет детей — пустое множество. `sources` (точные имена) и `depth` ограничивают выбор.

Категория general, character или both. В selected литералы (`blue eyes` → `blue_eyes`)
и полные совпадения regex объединяются по ИЛИ. Пустой selected не выбирает ничего.
`mode: all` выбирает всю категорию. Для subtract и intersect можно указать источник
literal (список и regex вместо области). Для add_literal обязательны literal, одна
категория и score. У threshold тоже нужен score, в диапазоне 0…1.

Условие проверяется для каждого тега. Вместо regions_exist в примере:
`tag_present` ищет текущий тег, `tag_absent` требует его отсутствия,
`score_above` с `"score":0.5` требует оценку > 0,5. Поля tag и category
задают отдельный проверяемый тег. any — хотя бы одна область, all — все
при непустом выборе. Дерево условий: `{"all":[A,{"not":{"any":[B,C]}}]}`.

## Операции

У тела `shirt, blue_eyes`, у лица `red_eyes`. Выбраны `.*_eyes`.
Все действия сохраняют shirt. union и copy дают оба цвета, subtract сохраняет
blue_eyes, intersect убирает оба, replace_selected оставляет red_eyes.
Move даёт оба цвета и убирает red_eyes у лица только после принятия.
`add_literal` назначает, например, smile 0,8 (`assigned_score`, не оценка WD).
`threshold` 0,8 удалит smile с оценкой ровно 0,8. Без оценки сравнение недоступно.
Для совпадения выбирается максимум (max), прежняя оценка (keep_target)
или максимум источников (take_source). Сохраняются пути всех кандидатов.

На дереве body → face → eyes сначала меняются локальные теги, фиксируется own,
затем обрабатываются eyes, face, body. Каждый шаг читает один снимок уровня.
Удаление выигрывает внутри шага; следующее правило может вернуть тег. После
правил уровня работает обычная маршрутизация. Для явного copy выбирайте separate.
С merge_to_parent совпадающие пути не дублируются. Вычитание self → parent
учитывает отложенные вклады соседей через тот же механизм, что subtract_from_parent.
Сравнение с own тела не учитывает теги, пришедшие от лица.

В caption сначала меняются вклады (contribution), затем итог (caption).
Например, subtract из self при tag_absent в full для pigeon-toed сохраняет
этот тег в регионе, если цель contribution. Другой источник может дать его
в caption. Цель caption уберёт тег из общего результата независимо от ветви.
Для удаления из самого региона используйте local → self.
