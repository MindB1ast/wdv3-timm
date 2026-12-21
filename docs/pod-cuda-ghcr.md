# CUDA-образ WDV3 через GitHub Actions

[WDV3 CUDA image](../.github/workflows/wdv3-cuda.yml) работает только в
публичном `MindB1ast/wdv3-timm` на стандартном GitHub-hosted runner
`ubuntu-24.04` (x64). Ветка запуска — `experiment/dataset-manager`.
Сборка запускается только при push, в котором заголовок последнего коммита
заканчивается на `[build-wdv3-cuda]`. Создание ветки и изменение workflow
сами по себе сборку не запускают. `main` для запуска не нужен.

Для первого запуска проверьте, что в этом fork включены Actions. В коммит
или его историю должны входить `878138e`, актуальные
`audit/pod_cuda_debs.py` и `audit/pod_cuda_bundles.py`, и сам workflow.
На чистом индексе, после проверки состава и diff, запустите явной командой:

```bash
git commit --allow-empty -m "Build WDV3 CUDA image [build-wdv3-cuda]"
git push origin HEAD:refs/heads/experiment/dataset-manager
```

Маркер можно добавить в заголовок обычного коммита, в том числе первого
коммита с workflow.

Runner освобождает место только за счёт неиспользуемых предустановленных
SDK. В сеть выходят подготовительные шаги: pull базы по digest, загрузка
72 колёс с официальных источников по SHA-256 и подготовка `.deb` из
закреплённого подписанного Debian snapshot. Сборка из проверенного
allowlist-контекста использует `Dockerfile.cuda` и `--network=none`.
Публикация идёт только после build-smoke и отдельного запуска загруженного
образа без GPU под штатным UID. Эта проверка подтверждает сборку
PyTorch с CUDA 12.6 и импорты сервера; для проверки инференса нужен GPU.

Задание сборки имеет только `contents: read`. Один образ сохраняется
потоком `docker image save | gzip` и передаётся через GitHub Actions Cache
с ключом из ID запуска, номера попытки и SHA-256 файла. Архив должен
занимать меньше 9 ГиБ и помещаться в штатный лимит кэша 10 ГБ; платные
артефакты не используются. Отдельное задание публикации имеет только
`packages: write`: оно восстанавливает точный ключ, сверяет SHA-256 до
`docker image load`, затем сверяет ID и `linux/amd64` перед входом в GHCR.
В задании публикации код репозитория не загружается и не исполняется.

В summary запуска указаны тег `ghcr.io/mindb1ast/wdv3-cuda:sha-<полный SHA>`
и сверенная ссылка `ghcr.io/mindb1ast/wdv3-cuda@sha256:…`. При первой
публикации GHCR создаёт пакет приватным: владелец пакета выбирает
**Package settings → Change visibility → Public**. Для уже существующего
пакета у репозитория `MindB1ast/wdv3-timm` должен быть доступ на запись
через **Manage Actions access**.

Отдельная проверка публичности и платформы без credentials: возьмите
точный digest из summary и выполните на машине со `skopeo` и `jq`:

```bash
digest='sha256:<digest-из-summary>'
skopeo inspect --no-creds --no-tags "docker://ghcr.io/mindb1ast/wdv3-cuda@$digest" \
  | jq -e --arg digest "$digest" \
      'select(.Digest == $digest and .Os == "linux" and .Architecture == "amd64") | {Name, Digest, Os, Architecture}'
```

Материалы о составе образа: [изолированный CUDA-контекст](pod-cuda-image.md).
