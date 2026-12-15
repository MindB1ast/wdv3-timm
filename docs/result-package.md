# ResultPackage v1

`Scripts.result_package.ResultPackage` представляет пакеты результатов, не запускает
модели и не пишет файлы. Запись пакета в SQLite выполняется отдельно через
[ResultCatalog](#просмотр-каталога). В ComfyUI выход `result_package` доступен у
Tag Image / Regions и Tag Folder для [файлового экспорта](result-files.md).
Tag Folder не записывает снимки в SQLite автоматически.

- `from_results(value)` принимает `results` или `tag_sets` до сериализации ComfyUI,
  а также те же записи кадра как словари.
- `from_sam_regions(records)` принимает полноразмерные бинарные маски и геометрию
  из `segment_frames`, без выдуманных тегов.
- `from_results_json(value)` принимает неполный JSON кадра, список кадров или
  список строк ComfyUI. Нужен известный размер и идентификатор либо путь кадра.
  Ссылки `mask_asset` не читаются. Тег из списка сохраняется с оценкой `null`.
- `to_json()` / `from_json(value)` сериализуют и проверяют версию, ссылки и PNG.
  `mask_png(image_index, region_key)` возвращает байты PNG либо явную ошибку.

Верхний уровень содержит `schema_version` и `images`. Для каждого кадра отдельно
сохраняются `image_key`, `image_digest` (если доступен), поля источника, размер,
`snapshot_id`, `policy_digest`, настройки, теги полного кадра, необязательный
`merged`, происхождение и история. `dataset_relative_path`, если известен, задаётся
явно; он не угадывается из абсолютного пути. `export_label` не заменяет идентичность.
Ключ региона включает ключ изображения и версию снимка, источник, стадию и UID
(либо локальный ID для плоского региона). Родитель задаётся через `parent_key`.
Локальный набор и агрегат хранятся отдельно.

До объединения тегов пакет переносит `postprocessing` из `tag_sets` в
`settings.postprocessing` каждого кадра. Порядок операций и правила без
срабатываний участвуют в `policy_digest`. Разные цепочки в контейнере и
настройках одного кадра считаются ошибкой.

При загрузке `from_json` заново вычисляет ключ изображения, политики,
снимка и регионов с учётом связей родителей. Изменённые теги или настройки
под старым идентификатором отклоняются, в том числе для tags-only.
Для новой версии создайте пакет из новых результатов. Контрольные суммы
проверяют согласованность данных, а не авторство.

`bbox` задаётся как `[x1, y1, x2, y2]` в координатах исходного кадра. Маска либо
`null`, либо полноразмерный бинарный PNG (0/255) с размером, системой координат,
SHA-256 и base64-полем `png`. Внутреннюю обрезанную маску надо явно пометить
`mask_coordinates: "bbox"`: она размещается по проверенной рамке. Существующий
тег без маски не получает синтетическую маску из bbox. Пакет сохраняет доступные
raw-оценки, но не обещает повторную фильтрацию без отдельного полного evidence.

Проверка без моделей (из корня репозитория):
```powershell
.venv/Scripts/python.exe -B -m unittest audit.test_result_package audit.test_result_catalog
```

## Просмотр каталога

В PowerShell из корня проекта замените путь на папку датасета или на каталог хранилища с `index.sqlite3`:

```powershell
$dataset = 'C:\dataset'
.venv/Scripts/python.exe -B -m Scripts.result_catalog $dataset
.venv/Scripts/python.exe -B -m Scripts.result_catalog $dataset --image 'a/same.png' --latest
.venv/Scripts/python.exe -B -m Scripts.result_catalog $dataset --source face --tag hair
.venv/Scripts/python.exe -B -m Scripts.result_catalog $dataset --tag blue_hair --kind raw
.venv/Scripts/python.exe -B -m Scripts.result_catalog $dataset --snapshot 'полный snapshot_id из списка'
```

Чтение работает без моделей и не создаёт БД. Последняя команда показывает настройки,
теги полного кадра, `merged`, `regions[].local`, `aggregate`, `bbox`, `parent_key`
и данные масок без строк Base64. Это представление для чтения, не переносимый пакет.
Для просмотра отдельной маски возьмите её `sha256` и скопируйте
`.wdv3/objects/<sha256>/data` в отдельный файл с расширением `.png`.

Поиск идёт от новых версий к старым, по умолчанию `--limit 20 --offset 0`
(до 500 за раз). `--image` принимает точный `image_key` или показанный `image_path`.
`--latest` выбирает максимальный подтверждённый `seq` **для каждого image_key**
до фильтрации по тегам. Повторная запись старой версии не делает её последней.
Тег ищется в принятых наборах, включая агрегаты; `--kind raw` ищет в исходных
оценках независимо от порога. С `--source` тег и источник должны совпасть в одном
регионе. Результат `[]` означает отсутствие совпадений. Для выбранной страницы
проверяются связи и SHA-256 файлов; повреждение вызывает ошибку.

В DB Browser for SQLite откройте `.wdv3/index.sqlite3` только для чтения.
В **Browse Data** выберите `result_snapshots` для списка версий или `result_tags`
для оценок. В **Execute SQL** можно посмотреть принятые теги по регионам:

```sql
SELECT s.seq, s.image_path, r.source, r.bbox, t.scope, t.category, t.tag, t.score
FROM result_snapshots s JOIN result_tags t USING(snapshot_id)
LEFT JOIN result_regions r ON r.snapshot_id=t.snapshot_id AND r.region_key=t.region_key
WHERE t.kind='accepted'
ORDER BY s.seq DESC, r.source, t.tag;
```

## Сохранение из Python

```python
from Scripts.artifact_store import ArtifactStore
from Scripts.result_catalog import ResultCatalog, ResultReader
from Scripts.result_package import ResultPackage

store = ArtifactStore(r"C:\dataset")
catalog = ResultCatalog(store)
package = ResultPackage.from_results(results)  # results или tag_sets до сериализации
refs = catalog.save(package, operation_id="review-001")
reader = ResultReader(store.root)
first = reader.load(refs[0])  # ResultPackage с одним кадром и восстановленными PNG
```

Один вызов сохраняет все кадры атомарно, возвращая `snapshot_id` в порядке входа.
Для повторной попытки используйте тот же `operation_id`, для другого содержимого —
новый. При ошибке транзакции на диске могут остаться невостребованные файлы.
Старый кэш вычислений автоматически в результаты не преобразуется.

## Резервная копия

Остановите запись в хранилище и закройте программы, работающие с SQLite.
Скопируйте **всю `.wdv3`** (или весь пользовательский каталог хранилища), включая
`store.json`, `index.sqlite3`, сопутствующие файлы SQLite, `objects/` и `runs/`,
если он есть. Отдельно сохраните исходники датасета: у неполного импорта может
не быть пикселей. Восстановите папку целиком в пустое место и проверьте список
и загрузку нужной версии через `--snapshot`. Одна копия SQLite не содержит PNG.
