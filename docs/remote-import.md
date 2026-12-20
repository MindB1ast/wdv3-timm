# Поэтапный возврат CUDA

Локально сохранить согласованные `permit`, `confirm_sha256` и исходный каталог
пакета. После `consumed` опрашивать `ImportSession` с уже проверенной SSH-сессией:

```python
from audit.remote_import import ImportSession
from Scripts.artifact_store import ArtifactStore

store = ArtifactStore(dataset_root, store_path)
session = ImportSession(store, local_bundle, permit, confirm_sha256)
snapshot_id = await session.pull(sftp)
```

`pull` читает законченные строки `cuda.jsonl` и только новые `published` после
`reserved`, по SHA-256, без SQLite. Повторять по мере готовности до остановки.
`permit.environment.transformers` обязателен: точная строка версии на узле
либо `null` при отсутствии пакета. CLI и `ImportSession` используют это поле,
а не локальную установку. Без совпадения всех стартовых ключей импорт блокируется.
`session.ingest(directory)` читает локальную фикстуру с `cuda.jsonl` и
`results/objects/<sha256>/data`. Пределы: 2 МиБ на журнал, 4 МиБ на запись.
Карантин — `store_path/quarantine/<confirm_sha256>`. При отказе доступен
`session.snapshot()` для уже опубликованных стадий. При повторном импорте
отличие случайного publication_id допустимо, отличие содержимого — конфликт.

Формат пилота — прямоугольники YOLO без масок, включая пустой список, и три
полных словаря WD. Любые маски, вложенные ссылки и чужие зависимости запрещены.
JSON хранилища сортирует имена ключей; `raw_scores(payload, session.labels)`
восстанавливает вектор в исходном порядке `selected_tags.csv`. Для crop
проверяются пиксели локальной вырезки, в снимке сохраняется ключ геометрии.
Снимок — локальный blob с пинами внешних и локальных публикаций. Сохранять его
ID отдельно от данных узла; контрольные суммы не доказывают честность расчёта.

## Автономное чтение

```python
from Scripts.optimizer_executor import CandidateExecutor
from manager.optimizer_queue import LocalWorker

reader = CandidateExecutor(store, wd_models=wd_models, yolo_models=yolo_models,
                           remote_snapshot=snapshot_id)
report = reader.run_series(profiles, search_frames, mode="reuse_only")
worker = LocalWorker(python, dataset_root=dataset_root, store_path=store_path,
                     wd_models=wd_models, yolo_models=yolo_models, attempt_seconds=120,
                     mode="reuse_only", verify_versions=True, remote_snapshot=snapshot_id)
versions = worker.current_versions()
```

Для `profiles` использовать локальные A–F, для `search_frames` — проверенные
`id` и `image_sha256` поисковой выборки. Прямой вызов доверенный, без выдачи
прав Manager. Установки CPU и CUDA могут различаться, но веса, метаданные
препроцессинга, словарь и геометрия должны совпадать. Локальный фильтр работает
в `cpu/frame`; `reuse` и `refresh` запрещены. Стадии выбираются только по паре
ключ–ID из снимка, локально сохраняется производная evidence. При неполном
наборе проверить `complete`, `issues` и `results[letter].frames`: незатронутые
варианты могут быть готовы. Ключи CPU при этом не заполняются.

Для очереди создать **новый** запуск с `versions=worker.current_versions()` и
исходным `split_id`. В настройках оператора Manager указывать `remote_snapshot`
и `mode=reuse_only`; версии должны содержать исходные локальные компоненты,
ID снимка и хеши фильтра. При несовпадении при выдаче или завершении очередь
блокирует результат. Восстановить доступ/файлы или сформировать новую привязку;
не редактировать старую. Откат — убрать `remote_snapshot` у нового исполнителя,
использовать обычные версии и новый запуск. Импортированные записи остаются в
хранилище с исходной идентичностью CUDA.

Перед сохранением успешного результата и повтором Manager проверяет
`request_digest`, профиль, все четыре кадра, ссылки evidence и их зависимости,
нулевые счётчики вызовов. При повторе дополнительно сверяется хеш сохранённой
квитанции. `Scripts/tag_names.py` участвует и в версиях правил, и в пинах фильтра.
При откате без CPU-стадий ожидается `failed` с `incomplete_evidence`.
Смотреть состояние попытки: `complete` очереди означает конец обработки.

## Операторский возврат во время работы

Пока `remote_ssh` держит `Rental.guard`, в другом терминале запустить
из окружения проекта с AsyncSSH:

```powershell
python -m audit.remote_import_cli --directory BUNDLE --job JOB.json --key SSH_KEY --receipt-file receipt.json --approval TRANSFER_SHA256 --previous-journal previous.jsonl --previous-plan PREVIOUS_SHA256 --expires UNIX_SECONDS --store-path LOCAL_STORE
```

Это предварительный просмотр. После проверки разрешения повторить с теми же
аргументами и `--confirmation CONFIRM_SHA256` из просмотра. Контроллер
вызывает `ImportSession.pull` по мере публикаций и перед закрытием SSH.
Каждая строка `remote_snapshot` фиксирует доступный префикс. При обрыве
сохранить последний ID, сверить аренду, не повторять запуск. Если строки
нет, подтверждённого снимка нет. В терминале доставки завершить ожидание
для Stop. Сохранять локальный каталог `import-receipts` отдельно от
недоверенных объектов: без квитанции импорт не воспроизводится.

При потере связи, пока действует то же разрешение и та же контролируемая
аренда, добавить `--pull-only` к команде с `--confirmation`. Проверяется
локальная запись `cuda-claims` контроллера и отпечаток SSH. Выполняется
только чтение SFTP, без команды worker. Результат может быть частичным.

## Офлайн-проверка и откат

```powershell
.venv/Scripts/python.exe -B -m unittest audit.test_remote_end_to_end
.venv/Scripts/python.exe -B -m unittest audit.test_optimizer_queue audit.test_optimizer_executor audit.test_dot_research_warmup
```

Фикстура заменяет API провайдера, транспорт, оборудование и сети моделей.
Код производителя запускается из доставленного пакета в отдельном процессе.
Вторая детекция ждёт чтения первой публикации. После Stop удаляются
временный узел и пакет; шесть запусков Manager сравнивают по четыре
кадра с результатами производителя. Седьмой запуск проверяет откат:
без привязки снимка `reuse_only` не должен получить CPU-попадание.

