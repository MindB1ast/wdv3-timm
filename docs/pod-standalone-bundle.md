# Standalone Linux/CUDA — подготовка к 1.7

Цель: непривилегированный пользователь Linux x86_64 (свой узел или
tenant), glibc ≥ 2.28, CPython 3.11 с `venv` и `ensurepip`, доступный
NVIDIA GPU и драйвер, совместимый с CUDA 12.6. На площадке уже должны
быть libGL, GLVND, GLX, GLib и libgomp, приватный диск под комплект,
venv и рабочие каталоги. Проверить это до выбора площадки. Docker,
его сокет, установка системных пакетов и права root не требуются.

## Подготовка на доверенной машине

Использовать проверенный чистый checkout. Подойдёт имеющийся
[wheelhouse](pod-cuda-bundles.md) по `audit/pod_cuda_linux.lock`.
Для подготовки без Docker на Windows или Linux (Python 3.11, на Windows
вместо `python` можно `py -3.11`) из приватного каталога проекта:

```sh
python -B -m unittest audit.test_pod_standalone_wheels
python -B -m audit.pod_standalone_wheels --check-index
python -B -m audit.pod_standalone_wheels --download wheelhouse --cache wheel-cache --max-bytes 8589934592 --seconds 7200
```

Обе операции CLI обращаются к сети напрямую по HTTPS. `--check-index`
сверяет 72 имени и SHA-256 по PyPI JSON и индексу PyTorch cu126,
получает размеры (для PyTorch — HEAD) и выводит `total_bytes` без GET
колёс. `--download` повторяет сверку, ограничивает суммарный размер
комплекта, включая повторно использованные колёса. Для временного
обрыва (`SSLEOFError`, сброс соединения, таймаут, неполное чтение)
или временной ошибки DNS `EAI_AGAIN`
у каждого запроса индекса и HEAD есть два повтора через 1 и 2 с.
Другие ошибки DNS, ошибки проверки TLS, HTTP-статуса или хеша и GET
самих колёс не повторяются. `--seconds`
общий на запуск, включая паузы; проверяется между чтениями и перед
публикацией, без прерывания системных вызовов (таймаут сокета до 60 с).

`--cache DIR` создаёт или продолжает отдельный кэш. Временный каталог
каждого колеса создаётся внутри `DIR`, поэтому переименование остаётся
на одной ФС и при отдельной точке монтирования кэша. После проверки
размера и SHA-256 и `fsync` каждое колесо публикуется без замены.
При обрыве GET колеса повторить ту же команду с тем же кэшем: индексы
проверяются заново, готовые файлы повторно хешируются при копировании,
недокачанное колесо загружается с начала. Повреждённый файл блокирует
выпуск; убрать его вручную после проверки. Предусмотреть место для двух
копий комплекта. Вместо `--cache` можно указать `--reuse DIR` для
чтения уже имеющихся колёс без пополнения каталога. Нужен приватный
родитель без сторонней записи (на Windows — наследуемый ACL).
Новый каталог публикуется только после полной проверки, без замены
существующего. Для сборки ниже указать его в `--wheels`.

Если на Linux после переименования не удалось выполнить `fsync` каталога,
CLI возвращает код **2** и `published_durability_unconfirmed`:
`published=true`, `durability_confirmed=false`, `retryable=false`.
При `scope=cache` опубликовано указанное в `wheel` колесо, выпуск
wheelhouse остановлен. При `scope=final` опубликован весь каталог.
**Не повторять команду автоматически.** Проверить состояние хранилища,
наличие и SHA-256 опубликованных файлов по lock, подтвердить сохранность
записи каталога до дальнейшего использования.

Из корня репозитория, с существующим приватным родительским каталогом:

```sh
set -eu
umask 077
python3.11 -B -m unittest audit.test_pod_standalone_bundle
python3.11 -B -m audit.pod_standalone_bundle assemble \
  --wheels /srv/verified/wheelhouse --bundle /srv/export/standalone
```

Сохранить `manifest_sha256` из результата **вне комплекта** в доверенной
записи выпуска. При повторной подготовке в новый каталог передать
`--expected-manifest-sha256 "$PIN"`. Это SHA-256 точных байтов
`standalone.json`, включая LF. Первый выпуск задаёт пин исходников:
проверка не обнаружит секрет, уже вписанный в утверждённый код.

Переносить только `standalone/`: `app/` по `pod_cuda_image.ALLOWLIST`
плюс `wdv3_server/standalone.py` и `wdv3_server/tenant_series.py`,
`wheels/` (72 колеса, включая
torch 2.7.1+cu126 и torchvision 0.22.1+cu126), `requirements-cuda.lock`
и `standalone.json`. Данные Manager, профили, веса, входные изображения,
ключи и файлы сессии сюда не входят. Новые файлы, даже пустые каталоги,
ссылки и изменения байтов блокируют проверку. Сохранять байты при переносе.

## Чистый хост

Проверяющий инструмент доставить независимо из доверенной ревизии в
`$HOME/check/audit/`: только `pod_standalone_bundle.py`, `pod_cuda_image.py`,
`remote_package.py`, `pod_cuda_linux.lock`. Например, подготовить эту
копию на доверенной машине (POSIX shell):

```sh
mkdir -p /srv/export/check/audit
cp audit/pod_standalone_bundle.py audit/pod_cuda_image.py audit/remote_package.py \
   audit/pod_cuda_linux.lock /srv/export/check/audit/
(cd /srv/export/check && sha256sum audit/*) > /srv/operator/check.sha256
```

На узле `check/` — новый приватный каталог из этих четырёх файлов;
`$HOME/check.sha256` и `PIN` получить по независимому доверенному каналу.
Не исполнять проверяющий код из непроверенного дерева. Использовать
приватную файловую систему без конкурирующих записей. Сам комплект
не требует доступа к checkout, внешнему wheelhouse или индексам.

```sh
set -eu
umask 077
: "${PIN:?нужен manifest_sha256 из записи выпуска}"
B="$HOME/standalone"
V="$HOME/wdv3-venv"
cd "$HOME/check"
sha256sum --strict -c "$HOME/check.sha256"
python3.11 -E -S -B -m audit.pod_standalone_bundle verify \
  --bundle "$B" --expected-manifest-sha256 "$PIN"
test "$(id -u)" -ne 0
test ! -e "$V" && test ! -L "$V" || exit 1
python3.11 -I -m venv --copies "$V"
env -i HOME="$HOME" PATH=/usr/bin:/bin PIP_CONFIG_FILE=/dev/null \
  "$V/bin/python" -I -m pip --disable-pip-version-check install \
  --no-index --no-cache-dir --no-deps --force-reinstall --only-binary=:all: \
  --require-hashes --find-links="$B/wheels" -r "$B/requirements-cuda.lock"
PIP_CONFIG_FILE=/dev/null "$V/bin/python" -I -m pip --isolated check
"$V/bin/python" -E -s -B -m audit.pod_standalone_bundle verify \
  --bundle "$B" --expected-manifest-sha256 "$PIN" --runtime
export HF_HUB_OFFLINE=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
cd "$B/app"
"$V/bin/python" -E -s -B -c 'import cv2, fastapi, uvicorn, torchvision, wdv3_server.standalone, wdv3_server.tenant_series, wdv3_server.inference_core; from Scripts.optimizer_executor import _runtime; from manager.optimizer_contract import validate_profile; from starlette.responses import Response; print("imports OK")'
```

При любом отказе остановиться. `--runtime` сверяет состав и версии
установленных дистрибутивов (кроме загрузочного pip), CUDA-сборку torch,
создание тензора на GPU и синхронизацию. Хеши проверяются у колёс и
исходников, не у установленного venv. `-B` исключает `__pycache__`
в проверяемом дереве. До этого места не нужны профиль, веса, bootstrap,
входы, SSH или сетевые запросы; для smoke закрыть исходящую сеть.

## Команда дочернего процесса

После отдельного допуска ресурсов и транспорта Manager запускает с
рабочим каталогом `$HOME/standalone/app` и приватными каналами stdin/stdout:

```sh
exec "$HOME/wdv3-venv/bin/python" -E -s -B -m wdv3_server.standalone remote
```

В stdin ровно одна JSON-строка `{token, config}` с LF от контроллера,
`device=cuda`; канал держать открытым до завершения. Не передавать секрет
через argv, окружение или файл комплекта. EOF завершает сессию. Проверить
ответ готовности, идентичность сессии и плана, `versions_sha256`, CUDA и
`127.0.0.1:8189` до передачи оригиналов. Веса и словарь проверяются отдельно
по утверждённым путям и хешам; при несовпадении остановиться.

## Серия в tenant

Для серии в том же `app/` предусмотрена отдельная точка входа
`wdv3_server.tenant_series` (поле `series_entry` в `standalone.json`,
без аргумента `remote`). Для нового состава нужен новый `manifest_sha256`.
Модуль входит только в Standalone. **Платный запуск не разрешён.**
Модуль не управляет арендой; выход процесса не подтверждает Stop у провайдера.

Оператор использует SSH с закреплённым ключом хоста, без PTY, с приватными
stdin/stdout. Вместо `{token, config}` передаётся описание серии по
[протоколу модуля](../wdv3_server/tenant_series.py): 1–256 заранее
утверждённых планов с загрузкой входов, общий срок до 24 часов. Для каждого
плана заранее нужны отдельный каталог `0700` по SHA-256 плана, пустой
журнал с парной базой привязок от `journal.initialize` и новый токен.

В течение 60 секунд после `started` отправить в stdin строку
`{"action":"warm"}` с LF. Дождаться ответа `warm` (проверка CUDA без
загрузки весов), затем последовательно активировать слоты через `activate`. До загрузки
входов сверять PID, хеши, план, журнал и авторизованный health через
SSH loopback `127.0.0.1:8189`. Переходить дальше после завершения задания
и экспорта с подтверждением локального импорта оператором. Занятый слот
повторно не использовать даже при обрыве связи.
При штатном `close` проверить `closed` и код выхода 0.

## Границы проверки

Это часть 1.7. Автономные тесты используют фиктивные байты вместо колёс.
Отдельный тест копирует реальные исходники только из `SOURCES` во временный
каталог и импортирует обе точки входа и `validate_profile` в дочернем
Python с `-I -S -B`, без checkout и `site-packages` в `sys.path`.
Отложенные импорты сторонних библиотек проверяются отдельно на чистом хосте.
Для приёмки ещё нужны фактическая чистая установка и запуск на собственном
Linux и в tenant, проверка весов и инференса, SSH loopback с обеих сторон,
отказы при подмене ключа, сервера и версии до входов, а также отдельная
проверка Docker по digest. Успех `verify` этих результатов не доказывает.
