#requires -Version 7.0
<#
.SYNOPSIS
Ручной запуск одной сессии слепого пилота add-staged-tagging-pilot (задачи 3.3–3.6).

.DESCRIPTION
Без оркестратора: один запуск — одна сессия opencode для одного run'а.
Скрипт собирает временный launch-каталог вне репозитория и запускает в нём
`opencode run --standalone --archived` с ролью wdv3-tagger. Сессия обязана
продолжить переданный run через tag_progress, выполнить этапы 3.3–3.6,
фиксировать счётчики и этапы в журнале, завершить кадр контрольной точкой
wdv3_tag_checkpoint по фактической последней версии (status="draft" с
direct=ID события Direct — только после успешного Direct, иначе "partial",
чтение состояния — после записи) и закончиться отчётом с фактическими
моделями и затратами.

Модели пилота (переопределяют Sol из frontmatter .opencode/agents, файлы
проекта не изменяются, копии пересобираются при каждом запуске):

  wdv3-tagger             opencode-go/hy4-flash        (primary)
  tag-discovery           opencode-go/deepseek-v4.1-flash
  tag-description-review  opencode-go/deepseek-v4.1-flash

Ограничения этой сессии:

  * MCP wdv3 идёт только через пилотную обёртку audit/staged_mcp.py:
    обёртка отказывается стартовать на любом порту, кроме 18769,
    пропускает danbooru_search только в режимах names/wiki/aliases/
    children/parents и полностью блокирует danbooru_example (просмотр
    постов), скрывая его из списка инструментов;
  * policies конфига сессии запрещают websearch и webfetch всем агентам
    независимо от их прав и отключают MCP-сервер comfyui из глобального
    конфига пользователя.

Репозиторий не читается сессией как проект: launch-каталог лежит вне репо,
так что AGENTS.md, конфиг и агенты проекта не примешиваются. Отчёты и
счётчики сессия пишет в журнал изолированного Manager (порт 18769).

.PARAMETER Run
ID run'а стадии tag изолированного Manager (WDV3_MANAGER_PORT=18769).
Обязателен для запуска сессии; для -CheckConfig необязателен.

.PARAMETER CheckConfig
Проверить только конфигурацию: пересобрать launch-каталог, сверить
источники конфига, модели, режимы и права агентов, убедиться в отсутствии
диагностик конфигурации, выполнить самопроверку обёртки и мягко проверить
здоровье изолированного Manager. Без обращений к LLM, без чтения кадров,
сети, токенов и эталона.

.PARAMETER Print
Собрать и показать текст задания и команду запуска, но не запускать
сессию. Без обращений к LLM.

.PARAMETER CliPath
Полный путь к opencode-cli.exe. По умолчанию: opencode-cli.exe из PATH,
затем ресурсы настольного приложения OpenCode.

.EXAMPLE
./audit/staged_session.ps1 -CheckConfig

.EXAMPLE
./audit/staged_session.ps1 -Run <run-id> -Print

.EXAMPLE
./audit/staged_session.ps1 -Run <run-id>
#>
[CmdletBinding()]
param(
    [string]$Run = "",
    [switch]$CheckConfig,
    [switch]$Print,
    [string]$CliPath = ""
)

$ErrorActionPreference = "Stop"

$PilotPort = 18769
$PrimaryModel = "opencode-go/hy4-flash"
$SubModel = "opencode-go/deepseek-v4.1-flash"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DataRoot = Join-Path ([System.IO.Path]::GetTempPath()) "opencode\staged959816"
$LaunchRoot = Join-Path $DataRoot "launch"
$AgentModels = [ordered]@{
    "wdv3-tagger.md"            = $PrimaryModel
    "tag-discovery.md"           = $SubModel
    "tag-description-review.md" = $SubModel
}

function Sanitize-RunId([string]$Value) {
    $clean = ($Value -replace '[^A-Za-z0-9._-]', '_')
    if ([string]::IsNullOrWhiteSpace($clean)) { $clean = "_check" }
    return $clean
}

function Resolve-Cli([string]$Explicit) {
    if ($Explicit) {
        if (-not (Test-Path -LiteralPath $Explicit)) {
            throw "CliPath не найден: $Explicit"
        }
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    $cmd = Get-Command "opencode-cli.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $desktop = Join-Path $env:LOCALAPPDATA "Programs\ai.opencode.desktop\resources\opencode-cli.exe"
    if (Test-Path -LiteralPath $desktop) { return $desktop }
    throw "opencode-cli.exe не найден: укажи -CliPath или установи настольное приложение OpenCode"
}

function Build-LaunchDir([string]$RunId) {
    $launch = Join-Path $LaunchRoot (Sanitize-RunId $RunId)
    $agentsDir = Join-Path $launch ".opencode\agents"
    New-Item -ItemType Directory -Force -Path $agentsDir | Out-Null

    $copied = @()
    foreach ($name in $AgentModels.Keys) {
        $sourcePath = Join-Path $Repo ".opencode\agents\$name"
        if (-not (Test-Path -LiteralPath $sourcePath)) {
            throw "нет файла агента проекта: $sourcePath"
        }
        $raw = Get-Content -LiteralPath $sourcePath -Raw -Encoding utf8
        $modelLines = [regex]::Matches($raw, '(?m)^model:[^\r\n]*')
        if ($modelLines.Count -ne 1) {
            throw ("в {0} ожидается ровно одна строка 'model:' в frontmatter, найдено {1}; " -f $name, $modelLines.Count) +
                "переопределение модели без правки прод-файла невозможно"
        }
        $sourceModel = ($modelLines[0].Value -replace '^model:\s*', '').Trim()
        $updated = [regex]::Replace($raw, '(?m)^model:[^\r\n]*', "model: $($AgentModels[$name])")
        Set-Content -LiteralPath (Join-Path $agentsDir $name) -Value $updated -Encoding utf8NoBOM -NoNewline
        $copied += [pscustomobject]@{
            File        = $name
            SourceModel = $sourceModel
            PilotModel  = $AgentModels[$name]
        }
    }

    $wrapper = Join-Path $Repo "audit\staged_mcp.py"
    if (-not (Test-Path -LiteralPath $wrapper)) {
        throw "нет пилотной обёртки: $wrapper"
    }

    $config = [ordered]@{
        '$schema'      = "https://opencode.ai/config.json"
        default_agent = "wdv3-tagger"
        model         = $PrimaryModel
        mcp           = [ordered]@{
            servers = [ordered]@{
                wdv3 = [ordered]@{
                    type        = "local"
                    command     = @("uv", "run", "--python", "3.12", "--script", $wrapper)
                    codemode    = $false
                    timeout     = [ordered]@{ startup = 90000 }
                    environment = [ordered]@{ WDV3_MANAGER_PORT = "$PilotPort" }
                }
            }
        }
        policies      = @(
            [ordered]@{ action = "websearch.use"; resource = "*";         effect = "deny" }
            [ordered]@{ action = "tool.use";      resource = "websearch:*"; effect = "deny" }
            [ordered]@{ action = "tool.use";      resource = "webfetch:*";  effect = "deny" }
            [ordered]@{ action = "mcp.use";       resource = "comfyui";    effect = "deny" }
        )
    }
    $configPath = Join-Path $launch ".opencode\opencode.json"
    ($config | ConvertTo-Json -Depth 12) | Set-Content -LiteralPath $configPath -Encoding utf8NoBOM

    return [pscustomobject]@{
        Launch     = $launch
        Copied     = $copied
        ConfigPath = $configPath
        Wrapper    = $wrapper
    }
}

function New-TaskMessage([string]$RunId) {
    return @"
Слепой пилот add-staged-tagging-pilot · поэтапная ветка · run $RunId.

Продолжение существующего прогона. Первым делом вызови wdv3_tag_progress(run="$RunId") и следуй закреплённой процедуре исходного запуска. Новый run не создавай. До любого повтора этапа проверяй wdv3_tag_progress и wdv3_research_log: не повторяй завершённое, продолжай с первой незавершённой контрольной точки. Если по журналу все этапы кадра завершены и осталось только его завершение через wdv3_tag_checkpoint — выполни только его, без новых версий, наблюдений и делегирований. При конфликте основания (изменившееся имя или хеш кадра) остановись с диагнозом без записи.

Выполни этапы 3.3–3.6 методики на текущем кадре этого run.

3.3. Визуальный этап. Осмотри кадр и регионы детекторной базы: wdv3_inspect_frame, wdv3_region_coverage, wdv3_view_frame; не более 4 дополнительных окон сверх базы. Наблюдения сохраняй обычными словами через wdv3_log_attempt: subject — предмет, region — ключ региона-владельца, пустой region — корень кадра. Не выдумывай теги без подтверждённого названия.

3.4. Объединение и обогащение. Собери черновик из детекторной базы и наблюдений, сверяйся с локальными знаниями wdv3_tag_context. РАЗРЕШАЮ до 2 исследований терминов на этот кадр через делегирование tag-discovery — только в режимах names, wiki, aliases, children, parents; режим posts и просмотр постов запрещены (технически заблокированы обёрткой), web-поиск недоступен. Гипотезы помечай отдельно от принятых тегов; принятые добавления сопровождай ссылкой на попытку исследования.

3.5. Ровно один независимый Direct. Делегируй tag-description-review, передав только task, image и version — без подсказок, без текста своего черновика и без идентификаторов своего run. Каждое замечание проверь по пикселям; принятые исправления сохрани отдельным черновиком от проверенной версии, отклонённые обоснуй. Предположение проверяющего не применяй автоматически.

3.6. Финальная нормализация. Канонизация имён, дедупликация, заданный порядок; сохрани неактивный черновик wdv3_propose_caption с run, used, inputs, моделями и инструментами. TXT не записывай, рабочие версии не меняй, черновики не активируй.

Завершение кадра — порядок «запись, затем чтение». Сначала сохрани финальный черновик (3.6), если он ещё не записан; затем прочитай назад фактическое состояние: wdv3_tag_progress (текущий шаг и фактическая последняя версия) и сохранённые теги черновика (wdv3_inspect_frame этой версии). Контрольную точку вызывай в конце только по этой фактической последней версии: wdv3_tag_checkpoint(run="$RunId", image=<кадр>, version=<фактическая последняя>, status, summary, direct), где summary — краткий итог с фактическими моделями и счётчиками. status="draft" с direct=<ID события Direct> — только после успешно выполненного Direct (3.5); иначе status="partial" (direct передавай, только если событие есть в журнале; неудачный Direct допустим только с partial). ID события Direct ищи через wdv3_research_log(image=<кадр>, kind="direct"): у проверяющего свой отдельный run стадии tag_description_review, поэтому не требуй равенства его run с run основной сессии; подходящую запись сверяй по task, идентификатору кадра, проверенной версии черновика и outcome. Не выдумывай ID.

После каждого завершённого этапа записывай контрольную точку через wdv3_log_attempt: результат, счётчики (дополнительные окна, исследования терминов, Direct 0/1) и ограничения.

В финальном отчёте укажи фактические модели (основная сессия и делегирования), фактические затраты (окна, исследования терминов, Direct, приблизительное время), вклад каждого этапа и ограничения. Теги вне эталона — отдельные находки, не ошибки. Эталон reference.json не открывай и никому не передавай.
"@
}

function Test-ManagerHealth {
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:$PilotPort/api/health" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

function Invoke-CliText([string]$ResolvedCli, [string[]]$Arguments) {
    $text = ""
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        $text = (& $ResolvedCli @Arguments 2>$null | Out-String).Trim()
        if ($text) { return $text }
        if ($attempt -eq 1) { Start-Sleep -Seconds 2 }
    }
    return $text
}

function Get-PilotAgents([string]$ResolvedCli) {
    # Устойчивое чтение debug agents: свежезаписанные файлы агентов изредка
    # не подхватываются приватным сервером с первого раза, поэтому при
    # неполном ответе делается вторая попытка с паузой.
    $info = @{ agents = $null; tagger = $null; discovery = $null; review = $null; text = "" }
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        $text = Invoke-CliText $ResolvedCli @("--standalone", "debug", "agents")
        $info.text = $text
        if ($text) {
            try { $info.agents = $text | ConvertFrom-Json } catch { $info.agents = $null }
        }
        if ($null -ne $info.agents) {
            $info.tagger = $info.agents | Where-Object { $_.id -eq "wdv3-tagger" }
            $info.discovery = $info.agents | Where-Object { $_.id -eq "tag-discovery" }
            $info.review = $info.agents | Where-Object { $_.id -eq "tag-description-review" }
        }
        if (($null -ne $info.tagger) -and ($null -ne $info.discovery) -and ($null -ne $info.review)) {
            return $info
        }
        if ($attempt -eq 1) { Start-Sleep -Seconds 3 }
    }
    return $info
}

function Test-AgentPermission($Agent, [string]$Action, [string]$Resource, [string]$Effect) {
    foreach ($rule in $Agent.permissions) {
        if ($rule.action -eq $Action -and $rule.resource -eq $Resource -and $rule.effect -eq $Effect) {
            return $true
        }
    }
    return $false
}

function Test-NoWebAllow($Agent) {
    foreach ($rule in $Agent.permissions) {
        if (($rule.action -eq "websearch" -or $rule.action -eq "webfetch") -and $rule.effect -eq "allow") {
            return $false
        }
    }
    return $true
}

function Invoke-ConfigCheck([string]$RunId, [string]$ResolvedCli) {
    $state = @{ checks = 0; failures = @() }

    function Add-Check([bool]$Condition, [string]$Description) {
        $state.checks += 1
        if ($Condition) {
            Write-Host "  ok: $Description" -ForegroundColor Green
        }
        else {
            $state.failures += $Description
            Write-Host "  FAIL: $Description" -ForegroundColor Red
        }
    }

    Write-Host "`nПРОВЕРКА КОНФИГУРАЦИИ ПИЛОТА (без LLM)`n" -ForegroundColor Cyan

    $built = Build-LaunchDir $RunId
    Write-Host "launch-каталог: $($built.Launch)"
    foreach ($copy in $built.Copied) {
        Write-Host ("  агент {0}: {1} -> {2}" -f $copy.File, $copy.SourceModel, $copy.PilotModel)
    }

    # Конфиг на диске: обёртка, порт, policies.
    $fileConfig = Get-Content -LiteralPath $built.ConfigPath -Raw -Encoding utf8 | ConvertFrom-Json
    Add-Check ($fileConfig.mcp.servers.wdv3.command[-1] -eq $built.Wrapper) "конфиг запускает MCP wdv3 через audit/staged_mcp.py"
    Add-Check ($fileConfig.mcp.servers.wdv3.environment.WDV3_MANAGER_PORT -eq "$PilotPort") "конфиг MCP закрепляет WDV3_MANAGER_PORT=$PilotPort"
    $policyKinds = @($fileConfig.policies | ForEach-Object { "$($_.action)|$($_.resource)|$($_.effect)" })
    Add-Check ($policyKinds -contains "websearch.use|*|deny") "policy запрещает websearch.use *"
    Add-Check ($policyKinds -contains "tool.use|websearch:*|deny") "policy жёстко блокирует websearch"
    Add-Check ($policyKinds -contains "tool.use|webfetch:*|deny") "policy жёстко блокирует webfetch"
    Add-Check ($policyKinds -contains "mcp.use|comfyui|deny") "policy отключает MCP comfyui"

    # Текст задания: обязательные элементы завершения и возобновления.
    $message = New-TaskMessage $RunId
    Add-Check ($message.Contains('wdv3_tag_checkpoint(run=')) "задание требует в конце wdv3_tag_checkpoint"
    Add-Check ($message.Contains('по этой фактической последней версии')) "задание: контрольная точка по фактической последней версии"
    Add-Check ($message.Contains('прочитай назад фактическое состояние')) "задание: чтение состояния после записи"
    Add-Check ($message.Contains('status="draft" с direct=<ID события Direct> — только после успешно выполненного Direct')) "задание: draft с direct только после успешного Direct"
    Add-Check ($message.Contains('иначе status="partial"')) "задание: иначе partial"
    Add-Check ($message.Contains('До любого повтора этапа проверяй wdv3_tag_progress и wdv3_research_log')) "задание: tag_progress и research_log до повторов"
    Add-Check ($message.Contains('осталось только его завершение через wdv3_tag_checkpoint — выполни только его, без новых версий, наблюдений и делегирований')) "задание: возобновление, если остался только checkpoint"
    Add-Check ($message.Contains('передав только task, image и version — без подсказок, без текста своего черновика и без идентификаторов своего run')) "задание: поручение Direct только task, image и version"
    Add-Check ($message.Contains('wdv3_research_log(image=<кадр>, kind="direct")')) "задание: поиск события Direct по кадру и kind, а не по run"
    Add-Check ($message.Contains('не требуй равенства его run с run основной сессии')) "задание: run проверяющего отдельный, равенство run не требуется"
    Add-Check ($message.Contains('сверяй по task, идентификатору кадра, проверенной версии черновика и outcome')) "задание: сверка записи Direct по task, кадру, версии и outcome"

    # Источники конфигурации: launch-каталог загружен, репозиторий не участвует.
    Push-Location $built.Launch
    try {
        $sourcesText = Invoke-CliText $ResolvedCli @("--standalone", "debug", "config")
        $sources = $null
        if ($sourcesText) {
            try { $sources = $sourcesText | ConvertFrom-Json } catch { $sources = $null }
        }
        Add-Check ($null -ne $sources) "debug config отвечает"
        if ($null -ne $sources) {
            $repoSources = @($sources | Where-Object { $_.path -like "$Repo*" })
            Add-Check ($repoSources.Count -eq 0) "репозиторий не участвует в источниках конфигурации"
            $launchSource = @($sources | Where-Object { $_.path -eq $built.ConfigPath })
            Add-Check ($launchSource.Count -eq 1) "launch-конфиг среди источников конфигурации"
        }

        # Агенты: модели пилота, режимы и права.
        $agentInfo = Get-PilotAgents $ResolvedCli
        Add-Check ($null -ne $agentInfo.agents) "debug agents отвечает"

        $tagger = $agentInfo.tagger
        $discovery = $agentInfo.discovery
        $review = $agentInfo.review
        Add-Check ($null -ne $tagger) "wdv3-tagger присутствует"
        Add-Check ($null -ne $discovery) "tag-discovery присутствует"
        Add-Check ($null -ne $review) "tag-description-review присутствует"
        if (($null -eq $tagger) -or ($null -eq $discovery) -or ($null -eq $review)) {
            $excerpt = ""
            if ($agentInfo.text) { $excerpt = $agentInfo.text.Substring(0, [Math]::Min(400, $agentInfo.text.Length)) }
            Write-Host "    сырой ответ debug agents (начало): $excerpt" -ForegroundColor DarkGray
        }

        if ($null -ne $tagger) {
            Add-Check ($tagger.model.providerID -eq "opencode-go" -and $tagger.model.id -eq "hy4-flash") "wdv3-tagger: opencode-go/hy4-flash (Sol переопределён)"
            Add-Check ($tagger.mode -eq "primary") "wdv3-tagger: режим primary"
            Add-Check ($tagger.steps -eq 90) "wdv3-tagger: лимит шагов 90 сохранён"
            Add-Check (Test-AgentPermission $tagger "wdv3_tag_progress" "*" "allow") "wdv3-tagger: разрешён wdv3_tag_progress (продолжение run)"
            Add-Check (Test-AgentPermission $tagger "wdv3_log_attempt" "*" "allow") "wdv3-tagger: разрешён wdv3_log_attempt (контрольные точки)"
            Add-Check (Test-AgentPermission $tagger "wdv3_research_log" "*" "allow") "wdv3-tagger: разрешён wdv3_research_log (сверка без дублей)"
            Add-Check (Test-AgentPermission $tagger "wdv3_propose_caption" "*" "allow") "wdv3-tagger: разрешён wdv3_propose_caption (неактивный черновик)"
            Add-Check (Test-AgentPermission $tagger "subagent" "tag-discovery" "allow") "wdv3-tagger: разрешено делегирование tag-discovery"
            Add-Check (Test-AgentPermission $tagger "subagent" "tag-description-review" "allow") "wdv3-tagger: разрешено делегирование tag-description-review"
            Add-Check (Test-NoWebAllow $tagger) "wdv3-tagger: нет собственных web-разрешений"
        }
        if ($null -ne $discovery) {
            Add-Check ($discovery.model.providerID -eq "opencode-go" -and $discovery.model.id -eq "deepseek-v4.1-flash") "tag-discovery: opencode-go/deepseek-v4.1-flash"
            Add-Check ($discovery.steps -eq 24) "tag-discovery: лимит шагов 24 сохранён"
            if (-not (Test-NoWebAllow $discovery)) {
                Write-Host "  инфо: у tag-discovery унаследованы web-разрешения из роли; в этой сессии они перекрыты policy deny" -ForegroundColor Yellow
            }
        }
        if ($null -ne $review) {
            Add-Check ($review.model.providerID -eq "opencode-go" -and $review.model.id -eq "deepseek-v4.1-flash") "tag-description-review: opencode-go/deepseek-v4.1-flash"
            Add-Check ($review.steps -eq 24) "tag-description-review: лимит шагов 24 сохранён"
            Add-Check (Test-AgentPermission $review "wdv3_direct_input" "*" "allow") "tag-description-review: разрешён wdv3_direct_input (Direct)"
            Add-Check (Test-NoWebAllow $review) "tag-description-review: нет web-разрешений"
        }

        # Диагностики конфигурации (невалидные policy отбрасываются с WARN).
        $previousEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $logs = (& $ResolvedCli --standalone --print-logs debug agents 2>&1 | Out-String)
        }
        finally {
            $ErrorActionPreference = $previousEap
        }
        Add-Check ($logs -notmatch "configuration normalization diagnostic") "диагностик конфигурации нет (все policy распознаны)"
    }
    finally {
        Pop-Location
    }

    # Модели существуют в каталоге провайдера.
    $catalog = Invoke-CliText $ResolvedCli @("--standalone", "models")
    Add-Check ([bool]$catalog) "каталог моделей отвечает"
    if ($catalog) {
        Add-Check ($catalog -match [regex]::Escape("opencode-go/hy4-flash")) "в каталоге есть opencode-go/hy4-flash"
        Add-Check ($catalog -match [regex]::Escape("opencode-go/deepseek-v4.1-flash")) "в каталоге есть opencode-go/deepseek-v4.1-flash"
    }

    # Самопроверка обёртки: без Manager, сети и LLM.
    Push-Location $Repo
    try {
        $previousEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $selfTest = (& uv run --python 3.12 --script $built.Wrapper --self-test 2>&1 | Out-String)
        }
        finally {
            $ErrorActionPreference = $previousEap
        }
        Add-Check ($LASTEXITCODE -eq 0 -and $selfTest -match "SELF-TEST OK") "самопроверка обёртки staged_mcp: SELF-TEST OK"
        if ($LASTEXITCODE -ne 0 -and $selfTest) {
            foreach ($line in ($selfTest -split "`r?`n") | Select-String -Pattern "FAIL|SELF-TEST" | Select-Object -First 8) {
                Write-Host "    $line" -ForegroundColor DarkGray
            }
        }
    }
    finally {
        Pop-Location
    }

    # Изолированный Manager (мягкая проверка).
    if (Test-ManagerHealth) {
        Write-Host "  ок: изолированный Manager отвечает на http://127.0.0.1:$PilotPort/api/health" -ForegroundColor Green
    }
    else {
        Write-Host "  внимание: изолированный Manager не запущен; для реального прогона подними его (docs/staged-tagging.md):" -ForegroundColor Yellow
        Write-Host "    .venv-manager/Scripts/python.exe -B -m manager --data `"%TEMP%/opencode/staged959816/db`" --port $PilotPort --detach --no-browser" -ForegroundColor Yellow
    }

    Write-Host ""
    if ($state.failures.Count -gt 0) {
        Write-Host "ПРОВЕРКА КОНФИГУРАЦИИ ПРОВАЛЕНА: $($state.failures.Count) из $($state.checks) проверок" -ForegroundColor Red
        foreach ($item in $state.failures) {
            Write-Host "  - $item" -ForegroundColor Red
        }
        return 1
    }
    Write-Host "ПРОВЕРКА КОНФИГУРАЦИИ ОК: $($state.checks) проверок" -ForegroundColor Green
    return 0
}

function Invoke-Launch([string]$RunId, [string]$ResolvedCli) {
    if (-not $RunId) {
        throw "для запуска сессии укажи -Run <id run'а стадии tag изолированного Manager>"
    }

    $built = Build-LaunchDir $RunId
    $message = New-TaskMessage $RunId
    $taskPath = Join-Path $built.Launch "task.txt"
    Set-Content -LiteralPath $taskPath -Value $message -Encoding utf8NoBOM

    Write-Host "`nЗАПУСК ПИЛОТНОЙ СЕССИИ (run $RunId)`n" -ForegroundColor Cyan
    Write-Host "launch-каталог: $($built.Launch)"
    foreach ($copy in $built.Copied) {
        Write-Host ("  агент {0}: {1} -> {2}" -f $copy.File, $copy.SourceModel, $copy.PilotModel)
    }
    Write-Host "задание сохранено: $taskPath"
    Write-Host "ограничения: MCP только через обёртку (порт $PilotPort, без posts и просмотра постов), web запрещён policy, comfyui отключён"

    if (-not (Test-ManagerHealth)) {
        Write-Host "`nИзолированный Manager не отвечает на http://127.0.0.1:$PilotPort/api/health." -ForegroundColor Red
        Write-Host "Подними его из корня проекта (docs/staged-tagging.md):"
        Write-Host "  .venv-manager/Scripts/python.exe -B -m manager --data `"%TEMP%/opencode/staged959816/db`" --port $PilotPort --detach --no-browser"
        return 2
    }
    Write-Host "изолированный Manager: здоров (порт $PilotPort)" -ForegroundColor Green

    # Быстрая сверка моделей перед тратой токенов.
    Push-Location $built.Launch
    try {
        $agentInfo = Get-PilotAgents $ResolvedCli
    }
    finally {
        Pop-Location
    }
    $tagger = $agentInfo.tagger
    $discovery = $agentInfo.discovery
    $review = $agentInfo.review
    $modelsOk = ($null -ne $tagger -and $tagger.model.providerID -eq "opencode-go" -and $tagger.model.id -eq "hy4-flash" -and
        $null -ne $discovery -and $discovery.model.providerID -eq "opencode-go" -and $discovery.model.id -eq "deepseek-v4.1-flash" -and
        $null -ne $review -and $review.model.providerID -eq "opencode-go" -and $review.model.id -eq "deepseek-v4.1-flash")
    if (-not $modelsOk) {
        Write-Host "Модели пилота не подтверждены; запусти -CheckConfig и посмотри отчёт." -ForegroundColor Red
        return 1
    }
    Write-Host "модели подтверждены: primary $PrimaryModel; tag-discovery и tag-description-review $SubModel" -ForegroundColor Green

    Write-Host "`nТекст задания:`n" -ForegroundColor Cyan
    Write-Host $message
    Write-Host ""
    Write-Host "Команда:"
    Write-Host "  `$env:WDV3_MANAGER_PORT = `"$PilotPort`""
    Write-Host "  Push-Location `"$($built.Launch)`""
    Write-Host "  & `"$ResolvedCli`" run --standalone --archived --agent wdv3-tagger --model $PrimaryModel --title `"staged-pilot-$RunId`" <task.txt>"
    Write-Host ""

    $answer = Read-Host "Сессия оплатит модели opencode-go. Запустить? (y/N)"
    if ($answer -notmatch '^[YyДд]') {
        Write-Host "Отменено, сессия не запущена."
        return 0
    }

    $env:WDV3_MANAGER_PORT = "$PilotPort"
    try {
        Push-Location $built.Launch
        & $ResolvedCli run --standalone --archived --agent wdv3-tagger --model $PrimaryModel --title "staged-pilot-$RunId" $message
        $code = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    Write-Host "`nСессия завершена с кодом $code. Журнал и счётчики — в изолированном Manager (GET /api/attempts)."
    return $code
}

function Invoke-Print([string]$RunId, [string]$ResolvedCli) {
    if (-not $RunId) {
        throw "для -Print укажи -Run <id> (чтобы собрать реальный текст задания)"
    }
    $built = Build-LaunchDir $RunId
    $message = New-TaskMessage $RunId
    $taskPath = Join-Path $built.Launch "task.txt"
    Set-Content -LiteralPath $taskPath -Value $message -Encoding utf8NoBOM

    Write-Host "`nПЕЧАТЬ ЗАДАНИЯ БЕЗ ЗАПУСКА (run $RunId)`n" -ForegroundColor Cyan
    Write-Host "launch-каталог: $($built.Launch)"
    foreach ($copy in $built.Copied) {
        Write-Host ("  агент {0}: {1} -> {2}" -f $copy.File, $copy.SourceModel, $copy.PilotModel)
    }
    Write-Host "задание сохранено: $taskPath"
    Write-Host "`nТекст задания:`n" -ForegroundColor Cyan
    Write-Host $message
    Write-Host "`nКоманда запуска (выполняет -Run):" -ForegroundColor Cyan
    Write-Host "  `$env:WDV3_MANAGER_PORT = `"$PilotPort`""
    Write-Host "  Push-Location `"$($built.Launch)`""
    Write-Host "  & `"$ResolvedCli`" run --standalone --archived --agent wdv3-tagger --model $PrimaryModel --title `"staged-pilot-$RunId`" <task.txt>"
    Write-Host ""
    return 0
}

try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$cli = Resolve-Cli $CliPath
$cliVersion = (& $cli --version 2>$null | Out-String).Trim()
Write-Host "opencode CLI: $cli ($cliVersion)"

if ($CheckConfig) {
    exit (Invoke-ConfigCheck $Run $cli)
}
elseif ($Print) {
    exit (Invoke-Print $Run $cli)
}
elseif ($Run) {
    exit (Invoke-Launch $Run $cli)
}
else {
    Write-Host "Ничего не выбрано. Примеры:"
    Write-Host "  ./audit/staged_session.ps1 -CheckConfig"
    Write-Host "  ./audit/staged_session.ps1 -Run <run-id> -Print"
    Write-Host "  ./audit/staged_session.ps1 -Run <run-id>"
    exit 2
}
