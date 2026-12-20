# Локальный контракт ComfyUI → Manager v1

Оператор отдаёт весь каталог пары с `manifest.json` (UTF-8), PNG, `plan.json`,
`policy.json`, `environment.json`, `*.graph.json`, `*.history.json`, `traffic.json` и `stop.json`.
Хеши фиксируются из полученных байтов в отдельном `~/.wdv3/comfy-review/pending/`;
после Stop — в `receipts/<pair>.json` рядом с журналом аренды. Этот каталог должен быть
доступен только оператору и находиться вне экспорта. Переносимый `state.json` служит диагностике.
Изменение локальной квитанции пользователем с доступом к журналу вне модели защиты.
Манифест публикуется атомарно после подтверждённой остановки. Пример структуры
(строки `hash` заменяются на 64 строчные hex-цифры):

```json
{
  "schema": "wdv3.comfy-pair.v1",
  "provider": "comfyui",
  "pair": "0123456789abcdef0123456789abcdef",
  "jobs": [
    {
      "id": "0123456789abcdef0123456789abcdef-A",
      "prompt_id": "11111111-2222-3333-4444-555555555555",
      "direct": "direct-event-id",
      "image": 1,
      "version": 2,
      "prompt": "blue sky, cloud",
      "file": "A.png",
      "sha256": "hash",
      "settings": {
        "template": "image_anima_base_v1",
        "model": "Anima",
        "model_sha256": "hash",
        "graph_sha256": "hash",
        "environment_sha256": "hash",
        "seed": 34172, "width": 1024, "height": 1024,
        "steps": 30, "cfg": 4.0, "sampler": "euler",
        "scheduler": "normal", "negative_prompt": ""
      }
    }
  ]
}
```

`pair` — UUID hex. Полный `jobs` содержит A и B в этом порядке, разные
Direct (ID попыток), версии одного кадра, `prompt_id` и `id` (`pair` + `-A`/`-B`).
Одна запись означает неполную пару, только Generation. `settings` сравниваются
целиком, `graph_sha256` исключает только значение положительного текста.
При одной стороне обязательно поле `reason` с конкретной причиной отказа второй.
Manager проверяет историю и граф по квитанции до первого импорта и при чтении.
Manager сверяет Direct (`kind=direct`, `outcome=success`, `image`, `version`,
`prompt` равен `", ".join(reviewed_tags)`), фиксированные имена и хеши PNG.
Никакие поля Horde не используются. Цифры в примере иллюстративные.

## Подготовка оператора

Точка входа — `python -B -m audit.remote_comfy` из корня проекта.
Журнал `~/.wdv3/comfy-review/comfy.sqlite`, наблюдатель и блокировка исполнителя
отдельны от пилота. Для локального транспорта нужны Pillow и
`asyncssh[bcrypt]==2.24.2` (см. [SSH](remote-ssh.md)).
`--manager DATA` указывает каталог доверенного Manager. CLI открывает `catalog.sqlite3`
только для чтения, сверяет обе попытки с наблюдениями, версиями и кадром, фиксирует локальный
экспорт и хеши графов в согласии, повторяет проверку перед оплатой и POST.
Manager повторяет сверку при импорте. `size` — ширина и
высота после ориентации. Подтверждение `SFW …` означает ручную проверку
обоих текстов и разрешение их передачи. Фильтр явных маркеров и путей —
только дополнительная проверка.

Для нового выделенного пода нужен Linux x86-64 с glibc ≥2.28 и CPython **3.12** (`venv`,
`ensurepip`), `ip`, `unshare`, правом создать отдельный сетевой namespace
и поднять `lo`, `nvidia-smi` и одной NVIDIA GPU
(≥12 ГБ, свободно ≥10 GiB, compute capability ≥8.0, RAM ≥16 ГБ).
Для закреплённого CUDA 12.8 выбрана консервативная граница драйвера
[570.124.06](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)
для Linux. Например, RTX 3060 **12 GB** удовлетворяет архитектурному минимуму,
но это не гарантия достаточности памяти под нагрузкой. ComfyUI v0.49.0
предупреждает о возможной низкой скорости на CUDA <13. Образ должен поддерживать SSH без публичного
ComfyUI. Если провайдер не даёт этих прав, этот профиль не подходит.
Генератор запускается в закрытом namespace на `127.0.0.1:8188`; SSH-канал
передаёт только команды выделенной очереди через stdin/stdout.
Для bootstrap требуются root и общий том кэша с `/tmp`. До установки и запуска
сбрасываются группы и UID/GID до 65534, проверяются отсутствие эффективных,
разрешённых, наследуемых и ambient capabilities, `NoNewPrivs` и единственный `lo`.
Используйте только выделенную среду без других процессов этого UID.

**Блокер без `CAP_SYS_ADMIN`.** Сведения оферты не подтверждают наличие
прав и разрешение seccomp. Нужна проверка образа до оплаты. Исполнитель
проверяет создание netns и поднятие `lo` до скачивания файлов. При запрете
завершает работу с остановкой аренды; `--offline` и bind на loopback сами
по себе не блокируют исходящие соединения.

**Предложение для провайдера без `unshare` внутри пода (не реализовано).**
Провайдер заранее создаёт отдельную песочницу генератора без сетевого адаптера
с единственным `lo`. SSH-шлюз остаётся снаружи, передаёт только stdio через
унаследованные каналы, заранее проверенные ресурсы монтируются только для чтения.
Запуск разрешается только при проверяемой привязке песочницы к экземпляру:
отдельный netns относительно шлюза, только `lo` и локальные маршруты IPv4/IPv6,
нет внешних сокетов, сокетов управления контейнерами, прав `setns` и сетевого
администрирования. До передачи текстов проверить недоступность контрольных
внешних TCP/UDP/DNS и входящих подключений, доступность только внутреннего
loopback, отказ при добавлении интерфейса или маршрута. Если провайдер не
даёт проверить эту границу, выбрать другой образ.

### Проверяемые ресурсы

В `audit/comfy_pair.py` закреплены [исходный шаблон MIT](https://github.com/Comfy-Org/workflow_templates/blob/eabca39e45ea28b45ebba760e0d39aad3433acfb/templates/image_anima_base_v1.json),
[ComfyUI v0.49.0](https://github.com/Comfy-Org/ComfyUI/tree/81ede5430d11d1b4020e8bf0d84fbf990896696e)
и [Anima](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101).
Сверьте [условия CircleStone Labs Non-Commercial v1.2](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/LICENSE.md),
условия NVIDIA для производной модели и лицензии зависимостей до согласия.
Исполняется только фиксированная базовая ветка графа, без LoRA и API.

#### Проверка оригинала без запуска ComfyUI

Сохраните исходный JSON по ссылке выше **как исходные байты** вне репозитория.
Для воспроизведения проверки с локальным снимком `/object_info`:

```powershell
$env:ANIMA_UPSTREAM = "$env:LOCALAPPDATA\Temp\opencode\anima-upstream-eabca39e-1219.json"
$env:ANIMA_OBJECT_INFO = "$env:LOCALAPPDATA\Temp\opencode\anima-actual-object-info-1219.json"
.venv-manager/Scripts/python.exe -B -m audit.comfy_upstream $env:ANIMA_UPSTREAM --object-info $env:ANIMA_OBJECT_INFO
.venv-manager/Scripts/python.exe -B -m unittest audit.test_comfy_upstream -v
```

Для проверки только графа опустите `--object-info` и его аргумент. Проверяющий
читает оригинал (43 129 байт, SHA-256 `5b4202bac676961b07ab41397c97b0c15d2929e8b56ac3f4b2f2bd38ec1b4897`),
сверяет таблицы портов и рёбер, внешние входы, `proxyWidgets`, загрузчики
и три переключателя от `PrimitiveBoolean=false`. После раскрытия остаются
9 узлов и 8 классов. Проверяются граф исполнителя и опубликованный пример.
Разрешены только `77.text`, `76.seed`, `74.width` и `74.height` из плана.
`randomize` редактора не является входом API: передаётся конкретный seed.
Контрольный SHA-256 после нормализации этих четырёх слотов:
`b323114ccd5ae729401525b594f99dad9809542d1b8f18f8bfe9880707ae2344`.
Вторая проба использует 1248×832 и другой seed, чтобы различать ширину и высоту.

Снимок `/object_info` локальной CPU 0.47.4 (SHA-256
`5540ee90acde9316e82a6eda7e175e686eace7235719c2749d59821e451d318d`)
совместим по использованным портам и параметрам, включая выход `IMAGE` у
`SaveImage`. `missing_models` содержит все три файла: Anima, Qwen и VAE.
Диагностический отчёт разделяет схему и наличие файлов. Исполнитель блокирует
такой набор. Проверка не подтверждает установку, `/object_info` или CUDA
целевого пода 0.49.0.

Готовый [wheels.json](../audit/comfy_linux/wheels.json) выбирается значением
`"wheels":"linux-cp312-cu128"`. Это 105 колёс (5 068 505 631 байт),
torch 2.10.0, torchvision 0.25.0. С исходниками, графом, лицензией и весами:
10 710 730 659 байт холодной загрузки, минимум 29 916 247 552 байта
по формуле диска, плюс место под образ и запас. Закреплены URL, размер и
SHA-256 из PyPI. Проверка списков зависимостей использует `.metadata` именно
выбранных колёс, без загрузки бинарников. Лицензии двух пакетов без метки
сверены по [comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo/blob/v0.6.2/LICENSE)
и [frontend](https://github.com/Comfy-Org/ComfyUI_frontend/blob/v1.61.21/LICENSE).
У CUDA/cuDNN и ряда NVIDIA-пакетов проприетарные условия; оператор проверяет
применимость лицензий отдельно. Источник метки не заменяет проверку разрешений.
Целостность самих бинарников проверяется при подготовке на поде.

Повторная сверка существующего файла (Python с `packaging`, новый каталог кэша
для свежей сверки):

```powershell
python -B -m audit.comfy_linux_lock "$env:LOCALAPPDATA/Temp/opencode/wdv3-comfy-metadata" audit/comfy_linux/wheels.json
```

Для анализа будущего обновления lock (произвольный список в CLI запрещён):
На доверенной машине той же платформы из закреплённого исходника ComfyUI
составьте `python3.12 -m pip install --dry-run --ignore-installed --only-binary=:all: --report report.json -r requirements.txt`.
Зафиксируйте совместимый CUDA torch в этом расчёте. Из корня проекта:

```powershell
python -B -m audit.comfy_wheels report.json licenses.json > wheels.json
```

Это конвертер для PyPI: сверяет SHA-256 и источник с метаданными, без загрузки
весов. `licenses.json` — проверенные вручную лицензии по именам пакетов,
начните с `{}`; поле обязательно при отсутствии выражения SPDX у релиза.
Для `download.pytorch.org` внесите отдельно проверенные записи того же формата
(`name` файла `.whl`, `url`, `size` в байтах, `sha256`, `license`).
На поде установка только из сверенных файлов, с выключенной сетью.

### Входной JSON и смета

Схема `pair.json` ниже иллюстративная: замените значения своей парой
и заполните ставки и лимиты по выбранной оферте.
Допустим только `wheels="linux-cp312-cu128"`. `cached` содержит только SHA-256 ранее
проверенных файлов того же диска в `~/.wdv3-comfy-cache`; при отсутствии
заявленного файла новая загрузка вместо него запрещена.

```json
{
  "directs": [
    {"event":"direct-a","kind":"direct","outcome":"success","image":1,"version":2,"reviewed_tags":["sky"]},
    {"event":"direct-b","kind":"direct","outcome":"success","image":1,"version":3,"reviewed_tags":["sky","cloud"]}
  ],
  "size":[1600,1200],"seed":34172,"cached":[],"wheels":"linux-cp312-cu128",
  "rental":{
    "offer_id":"REPLACE","template":"REPLACE","ssh_key_id":"REPLACE",
    "disk_bytes":60000000000,"upload_bytes":18000000000,"download_bytes":64000000,
    "prepare_s":1800,"work_s":600,"export_s":180,"stop_s":180,"retain_s":3600,
    "budget_kop":5000,"max_running_kop_h":1500,"max_stopped_kop_h":600,
    "expected_traffic_kop_gb":50
  }
}
```

`python -B -m audit.remote_comfy quote pair.json offer.json` — локальный
просмотр по сохранённой оферте gpu.nz v1, без API. Денежные поля в копейках,
трафик в десятичных ГБ с округлением вверх по направлениям. Заложите
загрузку ресурсов на под, команды (4 MB), возврат (64 MB), сетевые накладные
расходы, распаковку, экспорт и остановку (минимум 120 с). `sent`, `received`
и `resource_bytes_observed` относятся к прикладным данным, а не трафику провайдера.
`sent` считает байты, отданные транспорту, без подтверждения доставки. При потере
связи `resource_measurement_complete=false`: последнее сообщение о прогрессе даёт
нижнюю границу, `resource_upper_bound` — резерв. `prepare_s` отсчитывается от
начала аренды, включая `unknown`/`creating`, ожидание оператора, разблокировку ключа и SSH.
До первого ответа о создании ещё нет данных о совместимости. В этом состоянии
исполнение запрещено, отмена и сроки действуют. Если срок подготовки истекает
во время восстановления связи со сторожем, причина Stop — `prepare_deadline`.
Пределы ставок — допуски, а не гарантии цены или автоматического отключения.
`stopped` подтверждает остановку независимо от расчётов. При непроверенной
накопленной стоимости в локальной квитанции и `stop.json` сохраняется
`billing_unverified=true`, в `stop.json` итог `cost_kop=null`.
`last_verified_cost_kop` — предыдущая известная сумма, не окончательный счёт.

### Сквозная проверка без аренды

В проверенном локальном окружении Windows:

```powershell
$env:PYTHONPATH = "$PWD;$env:LOCALAPPDATA\Temp\opencode\wdv3-ssh-fixture-31;$env:LOCALAPPDATA\Temp\opencode\wdv3-52-deps"
.venv-manager/Scripts/python.exe -B -c "import sys, pathlib, unittest; sys.path.append(str(pathlib.Path('.venv/Lib/site-packages').resolve())); unittest.main(module=None, argv=['test','audit.test_comfy_pair','audit.test_comfy_end_to_end','audit.test_horde','audit.test_remote_comfy_manager','-v'])"
```

Используются подмена модуля AsyncSSH и разблокировки ключа, временные
каталоги, TestClient в памяти, имитация gpu.nz и HTTP ComfyUI. Исполняются
реальный CLI, диспетчер очереди и импорт Manager. Проверка не аттестует
сетевые права, драйвер и фактическую установку на поде.

### Только при отдельном разрешении платного прогона

1. В отдельном терминале `python -B -m audit.remote_comfy watch`.
   Для внешних операций нужен `GPUNZ_API_KEY` в окружении контроллера.
2. `python -B -m audit.remote_comfy create pair.json --manager DATA` или для остановленного
   экземпляра своего журнала `python -B -m audit.remote_comfy start pair.json --manager DATA`.
   Проверьте стоимость в час, итог, лицензии и новые подтверждения. Никогда
   не повторяйте создание при неизвестном исходе. Дождитесь `running` через `status`.
3. Сверьте ключ по независимому доверенному каналу, подготовьте `target.json`:
   `{"host":"HOST","port":22,"user":"USER","fingerprint":"SHA256:...","encrypted_key":true}`.
   `python -B -m audit.remote_comfy run pair.json target.json KEY OUT --manager DATA`
   создаст `OUT/<pair>/`. Конфигурация должна совпадать с согласованной.
   Перед каждой отправкой сверяются PID и nonce сторожа, закреплённого за
   сессией. При временном сбое очередь ждёт подтверждения восстановления
   того же сторожа в пределах оставшегося времени. Замена сторожа после A
   блокирует POST для B, даже если сессия та же и новый сторож активен.
   При выходе инициируется Stop. Только после подтверждения `stopped`
   перенесите весь каталог пары в `comfyui/<pair>/` каталога данных
   Manager. `clean=false` означает, что удаление временных данных не подтверждено.
4. `python -B -m audit.remote_comfy cancel` запрашивает остановку. При сбое
   перезапустите `watch`, проверьте `python -B -m audit.remote_comfy status`,
   ID, имя, состояние, остаточную цену диска. При неопределённости срочно
   проверьте консоль gpu.nz и остановите только свой экземпляр. После
   подтверждения остановки `python -B -m audit.remote_comfy seal OUT/<pair>`
   завершает локальную публикацию без повторной отправки. Проверенный A
   доступен и при сбое B. `unknown` не означает, что задание не выполнялось.
5. Диск оплачивается до уничтожения. После проверки копии и **отдельного**
   согласия: `python -B -m audit.remote_comfy destroy copy-verified`.
   Проверьте `destroyed` перед закрытием наблюдателя.

### Лицензия исходного шаблона

MIT License — Copyright (c) 2023-present Comfy Org

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
