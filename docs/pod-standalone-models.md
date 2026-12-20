# Модели standalone Linux/CUDA

`audit/pod_standalone_models.py` — отдельная поставка данных для
[standalone](pod-standalone.md) и [SSH](pod-standalone-ssh.md), Python 3.11,
только стандартная библиотека. Код сервера и wheelhouse устанавливаются отдельно.
Скрипт не скачивает и не загружает модели в движок.

## У оператора

Источник `--source` — доверенный каталог `models` с `taggers/wd-vit-tagger-v3`,
`taggers/animetimm/caformer_b36.dbv4-full` и `yolo`. По умолчанию берутся обе
WD и оба детектора. Для одной WD добавьте `--model vit` или `--model caformer`;
для Full без детекторов — `--full-only`. Повторите выбор при сборке.

```powershell
python -IS audit/pod_standalone_models.py preview --source models
```

`--model caformer` выбирает WD, но оставляет включёнными Person и Face.
В рабочем `models/yolo` оба файла — HardLink. Проверка требует ровно одну
жёсткую ссылку на каждый файл и остановится на первом (`stage: person`,
`reason: hardlink`). Используйте подтверждённые независимые копии из пилота
с совпавшими SHA-256. `--yolo-source` задаёт каталог **самих `.pt`** вместо
`<source>/yolo`, без дополнительного уровня `yolo`. Это параметр `preview`
и `assemble`; он несовместим с `--full-only`. На узле структура и хеши от
места хранения не зависят. Пример с условным путём:

```powershell
$yolo = 'D:\pilot\detectors'
python -IS audit/pod_standalone_models.py preview --source models --model caformer --yolo-source $yolo
```

Сверьте `taggers` (`weights_sha256`, `labels_sha256`, `revision`), `detectors`
(`model_sha256`) и хеши `files` с одобренной поставкой и профилем. `preview`
читает файлы без записи. Сохраните **manifest_sha256** из проверенного отчёта
в независимой доверенной записи оператора. Само вычисление хеша не удостоверяет
происхождение весов.

```powershell
$pin = '<64 строчных hex-символа из записи оператора>'
python -IS audit/pod_standalone_models.py assemble --source models --model caformer --yolo-source $yolo --bundle D:\delivery\models --expected-manifest-sha256 $pin
```

Родитель должен существовать, быть приватным и находиться вне checkout и
обоих источников. На Windows используйте локальные пути без UNC, префиксов
устройств и reparse points. `assemble` требует внешний pin и сверяет его
с инвентаризацией источников **до создания каталога**. Затем копирует файлы,
сверяет с первым проходом, записывает `models.json` и повторно
проверяет комплект. Используйте только результат с кодом выхода 0 и `ok: true`.
При ошибке после начала записи может остаться неполный каталог; проверьте его вручную, для повтора
выберите новый. Переносите каталог целиком, включая скрытые подкаталоги.
При отказе проверки CLI выводит тип ошибки, этап `stage` и причину `reason`
без путей и содержимого файлов. Например, `preflight` / `sha256` означает,
что комплект не совпал с утверждённым до начала записи.

## На узле

Разместите комплект как `<root>/models`. Сам проверяющий скрипт доставьте
из доверенного источника **вне** комплекта. В `PIN` передайте сохранённый
оператором SHA-256 по независимому каналу. Из самого каталога его не получать.

```sh
python3.11 -IS /home/operator/check/pod_standalone_models.py verify \
  --bundle /home/operator/models --expected-manifest-sha256 "$PIN"
```

Проверять до запуска и передачи входов; при ненулевом коде остановить процедуру.
`verify` требует внешний pin, сверяет байты манифеста и заново строит его по
фиксированным именам на узле. Пути из JSON не используются. Лишние объекты,
включая пустые каталоги, ссылки, hard links на файлы, пропуски и подмены
отклоняются. Для проверки и последующего запуска обеспечьте неизменность дерева
и родителей (права ОС, на узле предпочтительно read-only). Проверка отдельным
процессом не блокирует запись после его выхода.

* `wd_models=<root>/models/wd`: `profile.tagger.model` ровно `vit` либо
  `animetimm/caformer_b36.dbv4-full`. В соответствующей подпапке — `config.json`,
  `selected_tags.csv` и только первые доступные веса: `model.safetensors`, иначе
  `pytorch_model.bin`. В профиле CAFormer **обязательны оба поля**
  `tagger.weights_sha256` (активные веса) и `tagger.labels_sha256`
  (`selected_tags.csv`); общий pin манифеста их не заменяет. Для CAFormer
  проверяются закреплённые SHA-256 config, `preprocess.json` и `tagger-source.json`.
  Для ViT присутствие двух последних файлов запрещено: их байты не утверждены.
  Повторяющиеся ключи JSON запрещены и во вложенных объектах.
  Из `.cache/huggingface/download/config.json.metadata` переносится
  только первая строка (40 hex и LF).
  Для CAFormer с записью кэша закрепите `tagger.preprocess.revision` в профиле.
  `labels_sha256` выбранной WD соответствует `vocabulary_sha256` её плана.
* `yolo_models=<root>/models/yolo`: `model_path` Person — `person_yolov8s-seg.pt`,
  Face — `face_yolov9c.pt`. При `--full-only` каталог пустой и остаётся обязательным.
* Посторонние файлы источника не копируются. Данные весов и словаря обрабатываются
  блоками до 1 МиБ, JSON и запись кэша ограничены 2 МиБ каждый, манифест — 64 КиБ.
  В отчёте только канонические имена. Содержимое исходных config и словаря
  переносится побайтно: используйте проверенные публичные данные.

Проверка поставки не заменяет проверку профиля сервером, health и пробный
CUDA-инференс. Синтетические тесты: `python -m unittest audit.test_pod_standalone_models`.
