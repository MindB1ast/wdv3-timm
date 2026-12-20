# CUDA-профиль хоста `linux-cuda-v1` (audit/pod_deploy_cuda_host.py)

Изолированный профиль хоста для tag/search рядом с prepare-профилем
`audit/pod_deploy_host.py` (тот не изменён). Объём сознательно
автономен: модуль только собирает один фиксированный Docker argv из
заранее одобренной конфигурации хоста и сверяет собранный оператором
`docker container inspect` + peer с этой конфигурацией. Он не
запускает Docker, не ходит в сеть/SSH, не арендует и **не определяет
private wire**: формат запроса запуска, ключи, сокет и relay — за
контрактом соседнего автора lifecycle (внутри контейнера control —
подписанные запросы по Unix-socket из `lifecycle`, как у prepare);
выдумывать их здесь нельзя, поэтому launch/relay функций в модуле
нет, а `evidence` — чистая проверка переданного документа, не
доказательство реального размещения.

## Одобренная конфигурация хоста

Точный набор ключей; лишние — отказ:

```python
dict(profile="linux-cuda-v1", role="tag" | "search",
     image="<64 hex локального image ID>",
     memory=<int > 0, байты лимита cgroup>,
     gpu_uuid="GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",  # полный UUID
     models="/srv/wdv3-models[/подкаталог]")        # только под выделенным корнем
```

UUID обязан быть полным (формат NVIDIA `GPU-…`08-4-4-4-12 hex);
`all`, счётчик `-1`, несколько устройств и свободный выбор GPU
запрещены на уровне одобрения и проверяются в inspect ещё раз
в точной форме нашего argv: ровно один запрос, `Count` — точный
`int` `0` (bool не int; `-1` — «все», `1` — запрос по количеству, не
по устройству), `Driver` только `""`, `DeviceIDs == [gpu_uuid]`,
`Capabilities` ровно `[["gpu"]]`. Граница `Options`: реальный CLI
оставляет карту неустановленной, и inspect сериализует её как
`null` (nil map в Go); в других версиях Docker пустая карта может
приехать как `{}` — это та же пустая карта, принимаются оба
представления, любое непустое `Options` отклоняется.
Каталог моделей — только выделенный корень `/srv/wdv3-models`
(сам или вложенный), в канонической форме: разделители mount-строки
(`,`, кавычки), контрольные символы, `/`, `//`, хвостовой `/`,
`.`/`..`-сегменты и любые служебные пути (`/state`, secrets,
control) отклоняются.

## Фиксированный argv (`build_argv`)

Никаких аргументов от агента и никакой оболочки — только одобренные
поля. Как у prepare, плюс GPU и модели:

```text
/usr/bin/docker --host=unix:///var/run/docker.sock run --detach --pull=never
  --name wdv3-cuda-<role> --network=host --user=10001:10001 --read-only
  --cap-drop=ALL --security-opt=no-new-privileges --runtime=runc
  --cgroupns=private --memory=<approved> --restart=no
  --gpus device=<approved GPU UUID>
  --mount type=volume,source=wdv3-state-<role>,target=/state,volume-nocopy
  --mount type=bind,source=<models>,target=/models,readonly,bind-recursive=disabled
  --mount type=bind,source=/run/wdv3-secrets,target=/run/secrets,readonly,bind-recursive=disabled
  --mount type=bind,source=/run/wdv3-control,target=/control,bind-recursive=disabled
  --entrypoint python sha256:<image> -m wdv3_server.lifecycle
```

- Раздельные тома по роли: `wdv3-state-tag` и `wdv3-state-search`
  никогда не пересекаются; `verify_volume` требует local driver без
  options и имя именно этой роли.
- Модели поставляются только read-only bind'ом в `/models`
  (lifecycle_cuda требует пути под `/models`); контейнер их не пишет.
- Entrypoint переопределён на resident lifecycle, как у prepare:
  `Dockerfile.cuda` сам по себе имеет ENTRYPOINT
  `python -m wdv3_server.cuda_service` (одноразовый путь), а
  хост-резидентный запуск идёт тем же образом, но через
  `wdv3_server.lifecycle` — image ID при этом тот же закреплённый.
- Loopback: сеть host'овая, порты не публикуются; слушает само
  приложение на `127.0.0.1:8189` (lifecycle/cuda_service). Доказать
  listener из inspect нельзя — это работа runtime-сверки соседнего
  wire (у prepare это `listener(pid)` по `/proc` в relay); здесь
  evidence сознательно listener не заявляет.

## Сверка inspect (`evidence`)

Чистая функция над переданным документом и peer `(pid, uid, gid)`:
running/не paused, pid>1 и uid=gid=10001 совпадают с peer;
`Name` ровно `/wdv3-cuda-<role>`; `User/Path/Args` — ровно lifecycle;
host-конфиг как у prepare
(network host, cgroupns private, pid private/пустой, readonly rootfs,
без privileged/портов/cap-add/devices/tmpfs/init/volumes-from/
group-add/device-cgroup-rules/publish-all, runtime runc, restart no,
cap-drop ALL, no-new-privileges) плюс DeviceRequests выше;
монтирования ровно четыре — `/state` (volume этой роли, RW),
`/control` (bind, RW), `/run/secrets` (bind, RO), `/models`
(bind из одобренного каталога, RO); `.Image` равен одобренному
`sha256:<id>`, `Memory` — одобренному лимиту. Реальный inspect
несёт монтирования в двух представлениях, и сверяются оба с
взаимной сверкой: запрошенные спеки — в `HostConfig.Mounts`
(`Target`/`Source`/`ReadOnly` плюс `BindOptions`/`VolumeOptions`),
фактические MountPoint — в верхнеуровневых `Mounts`
(`Destination`/`Source`/`RW`/`Name`/`Driver`, без
BindOptions/VolumeOptions). Цели в обоих наборах уникальны и
совпадают по множеству; тип и источник совпадают между наборами;
`BindOptions.NonRecursive` ровно `True` (`bind-recursive=disabled`)
и `VolumeOptions.NoCopy` ровно `True` (`volume-nocopy`) читаются из
спек; фактическое `RW` — строгий bool и инверсия запрошенного
`ReadOnly` (на `Mode` не опираемся: у readonly-монтирований от
`--mount` он может быть пустым), источник volume — вида
`…/<volume>/_data`. Граница сериализации `ReadOnly` в спеках:
false опускается Go-omitempty, поэтому для RW-целей
(`/state`, `/control`) отсутствие ключа приравнено к `false`,
но явные `null`/int отклоняются; readonly-цели (`/models`,
`/run/secrets`) по-прежнему требуют явный `True`. Возвращается proof
с image/memory/container/pid/started/gpu_uuid/**deployment_role**/volume:
`deployment_role` — лишь намерение этого хост-профиля; фактическую
роль runtime подтверждает только HMAC-контракт lifecycle, и proof
её за это не выдаёт. Это
сверка снимка inspect, не аттестация хоста и не доказательство, что
контейнер был запущен этим argv (для этого нужен relay соседнего
автора с его проверками вокруг запуска).

## Требования реального образа и хоста

- Образ собирается из `Dockerfile.cuda` (CPython 3.11-slim с
  запинненным digest, CUDA 12.6 torch из локальных колёс по хэшам,
  ENTRYPOINT `cuda_service` для одноразового пути); хост-профиль
  требует тот же локальный image ID, что одобрен оператором, и
  `--pull=never`: тег ничего не подтверждает.
- Хост обязан иметь rootful Docker Engine с доступом к
  `/var/run/docker.sock` только у root-helper'а, настроенный
  NVIDIA container toolkit так, чтобы `--gpus device=<UUID>` с
  runtime runc наполнял DeviceRequests ровно этим UUID, приватные
  cgroup v2 и том с меткой `.wdv3-volume` (как у prepare).
- Модели на хосте — заранее положенный read-only каталог под
  выделенным корнем `/srv/wdv3-models`;
  `lifecycle_cuda` дополнительно требует пути под `/models`,
  общий workspace/settings у всех слотов и GPU-совместимые роли.
- **Read-only rootfs, tmp, HOME и UID.** Rootfs контейнера
  read-only: записываемы только volume `/state` (журналы, экспорт,
  временные каталоги приложения создаются там — не в `/tmp`, на
  который tmpfs не монтируется и запись упадёт) и control bind
  (сокет). `HOME` профилем не задаётся: код не должен рассчитывать
  на записываемый `$HOME`/кэш библиотек вне volume. Всё работает от
  фиксированного UID/GID 10001:10001 — каталоги state/control на
  хосте принадлежат этому UID (0700, как у prepare), модели/secrets
  читаемы им только на чтение.
- **Эксклюзивность порта.** Сеть host'овая, а приложение слушает
  `127.0.0.1:8189`: второй контейнер на том же хосте (даже другой
  роли со своим томом) не сможет занять порт — tag и search
  резиденты на одном хосте одновременно не живут, деплойменты
  последовательны/эксклюзивны по хосту.

## Граница применимости (без host Docker профиль неприменим)

Профиль применим **только** на доверенном Linux-хосте с локальным
rootful Docker daemon и NVIDIA toolkit. Он неприменим и не должен
имитироваться на площадках без host Docker: rootless Docker,
Docker-in-Docker, containerd/CRI без Docker API, Kubernetes с GPU
operator'ом, управляемые GPU-тенанты без доступа к daemon'у — там
нет ни `--host=unix:///var/run/docker.sock`, ни inspect-документа
такой формы, и evidence здесь не существует. Для таких площадок
нужен отдельный маршрут (и отдельная проверка размещения), а не
подмена доказательств этим модулем. Также модуль не доказывает:
честность хоста, что UUID не передан ещё кому-то вне этого
контейнера, listener на loopback в момент проверки и что контейнер
запущен именно этим argv, — всё это зона соседнего wire/relay и
операторской процедуры, как у prepare.

## Проверка

```sh
python -B -m unittest audit.test_pod_deploy_cuda_host
```

Фиктивные inspect/volume документы в реальных раздельных формах
(спеки в `HostConfig.Mounts`, MountPoint без BindOptions/
VolumeOptions, `Options: null` как у CLI и позитивный вариант `{}`):
позитив для обеих ролей, фиксированный argv (один одобренный UUID
через DeviceRequests, без `all`), отказы одобрения
(короткий/строчный UUID, `all`, тег вместо image ID, нулевая память,
пути моделей вне выделенного корня или с
разделителями/кавычками/контрольными символами/неканонической
формой, лишние ключи) и отказы evidence
(all/несколько/пустой DeviceRequests, bool/ненулевой Count,
чужие Driver/непустой Options, capability не ровно `[["gpu"]]`,
privileged, опубликованные порты, runtime, память, image,
entrypoint, имя, peer; mounts: дубли целей в любом наборе,
спека≠факт по ReadOnly/RW и источникам, volume чужой роли,
RW-модели, BindOptions/VolumeOptions не по форме в спеках,
лишний mount). 5 тестов, без Docker/GPU/сети; реальные команды
хосту не выполнялись.
