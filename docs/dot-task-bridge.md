# Dot task bridge — runbook

Автономный мост текстовых заданий OpenCode → Dot → результат по ID.
Отдельная SQLite-база моста; БД Manager не читается и не пишется, файловых,
командных инструментов нет. Реализация: пакет `dot_bridge/`
(`store`, `sender`, `http_server`, `auth`, `webhooks`, `config`).

## Режим до живого gate

По умолчанию (`DOT_BRIDGE_ALLOW_PROJECT_MATERIALS` не задан) принимаются
только задания с `kind="synthetic"` **и** текстом строго по фиксированному
шаблону `dot-bridge synthetic smoke <nonce>` (nonce: 8–64 символа
`[A-Za-z0-9_-]`); произвольный текст под видом synthetic отклоняется до
записи (`reason="synthetic_template_required"`), как и ответ не по шаблону
`dot-bridge synthetic result <nonce>`, причём nonce результата должен
совпадать с nonce исходного задания снимка (проверка `fullmatch`).
Записи с проектным материалом и старые произвольные synthetic-строки
из существующей БД при закрытом gate не выдаются, как и легаси-записи
без `target_principal` (пустой target не является wildcard),
созданные при явном opt-in, при повторном открытии базы с закрытым gate
не выдаются: `claim`/`snapshot`/`report`/`result` по ним блокируются.
Снять режим можно только после успешного живого smoke (задача 6.2) явным
`DOT_BRIDGE_ALLOW_PROJECT_MATERIALS=1` (используется офлайн-тестами как
явный opt-in на фикстуре).

Каждое задание адресуется целевому Dot-субъекту (`target_subject` в
`submit` или `DOT_BRIDGE_TARGET_SUBJECT` у отправителя): `claim` возможен
только этим субъектом (в том числе по ID через HTTP), а события
`task.created` создаются только для подписок этого субъекта.

## Зависимости

Проектным адаптерам соответствует `mcp==1.30.0`; плюс `cryptography`
(проверка JWT). Офлайн-тесты выполнены во временной venv:

```powershell
python -m venv <temp>\dotbridge-venv
<temp>\dotbridge-venv\Scripts\python.exe -m pip install "mcp==1.30.0" cryptography
<temp>\dotbridge-venv\Scripts\python.exe audit/test_dot_bridge.py
<temp>\dotbridge-venv\Scripts\python.exe audit/test_dot_webhooks.py
```

`.venv-manager` этих пакетов не содержит, `.venv-mcp` отсутствует.

## Поверхность отправителя (OpenCode, stdio)

Только `submit` / `status` / `result` / `cancel`. Пример: `docs/dot-bridge-opencode.example.jsonc`
(`mcp.servers`, `type: "local"`, `environment` со ссылками `{env:...}`,
по умолчанию `disabled: true`). Литеральных секретов в конфиге нет.

**Обязательный env отправителя** (иначе `submit` fail-closed отклоняется
до записи, а раньше задание молча оставалось `queued` без события):
`DOT_BRIDGE_DB_PATH`, `DOT_BRIDGE_SENDER_PRINCIPAL`,
`DOT_BRIDGE_TARGET_SUBJECT` и **`DOT_BRIDGE_ALLOWED_SUBJECTS`** — явный
allowlist, обязан содержать фактический target (`sub` Dot-пользователя;
несколько — через запятую). Проверка — на уровне stdio `submit` до записи;
`status`/`result`/`cancel` при этом остаются доступными. Повтор того же
idempotency key с другим target отклоняется, корректный повтор дубля не создаёт.

Проверено CLI по пути
`%LOCALAPPDATA%\Programs\ai.opencode.desktop\resources\opencode-cli.exe`
(opencode v2.5.1): `mcp --help` работает; в изолированном временном проекте
(не пользовательский конфиг) `mcp list` показал `✓ dot-task-bridge connected`.
Поле `cwd` для local-серверов поддерживается V2-документацией и этим
проверено на практике. Пользовательский конфиг не изменялся.

## Поверхность Dot (Streamable HTTP только через Tunnel)

Процесс `python -m dot_bridge.http_server` слушает loopback
(`DOT_BRIDGE_HTTP_HOST`/`DOT_BRIDGE_HTTP_PORT`, по умолчанию `127.0.0.1:8801`;
не-loopback без `DOT_BRIDGE_ALLOW_NONLOOPBACK_HTTP=1` отклоняется).
Инструменты ровно `claim` / `report` / `snapshot`; на том же endpoint —
`events` в capabilities ответа `initialize` (Streamable HTTP; поддержка MCP 2.0 через `server/discover` не заявлена) и методы
`events/list|subscribe|unsubscribe` для события `task.created`
(данные события — только `task_id` и `state`).

Аутентификация — только валидируемый OAuth access token (JWT RS256):
проверяются подпись по JWKS, `iss`, `aud`, `exp`/`nbf`, принадлежность
`sub` списку `DOT_BRIDGE_ALLOWED_SUBJECTS` и обязательные scopes
(claim `scope`/`scp` должен содержать все из `DOT_BRIDGE_JWT_REQUIRED_SCOPES`,
по умолчанию `dotbridge:access`). Заголовки с именем пользователя
и общие пароли не принимаются, fail closed при любой ошибке/JWKS-недоступности.

Discovery защищённого ресурса (RFC 9728, по
https://developers.openai.com/plugins/build/auth.md): endpoint
`GET /.well-known/oauth-protected-resource<path ресурса>` — well-known
сегмент вставляется между хостом и путём ресурса (RFC 9728): для
`resource=https://host/mcp` это
`https://host/.well-known/oauth-protected-resource/mcp`; возвращает
`resource`, `authorization_servers=[issuer]`, `scopes_supported`.
Ответ 401 несёт URL из challenge:
`WWW-Authenticate: Bearer resource_metadata="https://host/.well-known/oauth-protected-resource/mcp", scope="dotbridge:access"`;
голого `Bearer` без metadata больше нет. Когда `resource` — публичный
HTTPS-идентификатор, не являющийся фактическим origin сервера (режим
туннеля: Identifier API Auth0), URL в challenge отдельно задаётся
`DOT_BRIDGE_RESOURCE_METADATA_URL` на фактический локальный origin
(`http://127.0.0.1:8801/.well-known/oauth-protected-resource/mcp`) и
имеет приоритет над выводом по RFC 9728; без этой переменной URL
выводится из `resource` как раньше. Настройка — окружением процесса:

- `DOT_BRIDGE_JWT_ISSUER`, `DOT_BRIDGE_JWT_AUDIENCE` (= resource id),
  `DOT_BRIDGE_JWT_JWKS_URL`, `DOT_BRIDGE_RESOURCE_ID`,
  `DOT_BRIDGE_RESOURCE_METADATA_URL` (опционально, см. выше)
- `DOT_BRIDGE_JWT_REQUIRED_SCOPES` (пробелы/запятые)
- `DOT_BRIDGE_ALLOWED_SUBJECTS` (через запятую)
- `DOT_BRIDGE_TARGET_SUBJECT` — целевой субъект по умолчанию для отправителя

При отзыве субъекта из `DOT_BRIDGE_ALLOWED_SUBJECTS` сохранённые подписки
этого субъекта деактивируются при доставке: исходящие события отменяются,
транспорт не вызывается, новые события для него не создаются.
- `DOT_BRIDGE_DB_PATH` — одна и та же база у отправителя и HTTP-процесса
- `DOT_BRIDGE_SENDER_PRINCIPAL` — принципал отправителя (по умолчанию `opencode-sender`)

`GET /healthz` — процесс жив; `GET /readyz` — БД доступна и JWT настроен.

Подписки: ID детерминирован (`sub_` + хэш принципал+callback+событие+
канонические аргументы) и считается **до** challenge; `subscription_id`
передаётся и в проверку callback, и в доставку (заголовок
`X-MCP-Subscription-Id`). `eventId` доставки совпадает с `eventId` тела.
Доставка outbox: один раз сериализованное тело, сохранённый `eventId` при
ретраях, backoff с потолком, 410/413 без повторов, остановка по отписке/
истечении/отзыву. Синхронный транспорт вызывается с общим дедлайном:
вызывающая сторона прекращает ожидание по таймауту, даже если DNS заблокирован.

### Опциональный DoH для callback (5.2)

По умолчанию используется системный DNS. Если он подставляет fake-IP, в
окружении Python **HTTP-процесса** установите дополнительный пакет и задайте
переменную только этому процессу перед запуском:

```powershell
python -m pip install "dnspython>=2.8,<2.9"
python -m unittest audit.test_dot_doh
$env:DOT_BRIDGE_DOH = '1'
```

Это меняет только разрешение имени при verification и доставке. Прямой
HTTPS POST на `https://1.1.1.1/dns-query`, резерв при сетевой ошибке —
`https://8.8.8.8/dns-query`. Оба с проверкой TLS по IP, без прокси и
редиректов. Провайдер получает имя callback в DNS-вопросах A и AAAA,
без пути, параметров URL и заголовков webhook. IP-литералы проверяются локально.
Оба вопроса вместе с резервом занимают до 4 с в пределах общего дедлайна,
первая половина доступна основному серверу. Проверяются вопрос, единая цепочка
CNAME и все адреса до подключения к callback с исходным TLS-именем.
При отсутствии пакета, неверном ответе или блокировке адреса вызов завершается
ошибкой без отката на системный DNS. Для возврата к системному DNS уберите
переменную из окружения HTTP-процесса перед следующим запуском.

## Первая настройка OAuth: личный ChatGPT + Secure MCP Tunnel (Windows)

Порядок для задач 6.1a/6.2. Источники: официальные
`https://developers.openai.com/plugins/build/auth.md`,
`https://developers.openai.com/api/docs/guides/secure-mcp-tunnels.md`,
scaffold `openai-mcpkit/python-authenticated-mcp-server-scaffold` (раздел Auth0)
и `openai/tunnel-client` (`docs/onboarding.md`, `docs/configuration.md`).
Ничего ниже не обещает ни совместимости конкретного аккаунта/плана
(включая бесплатный), ни живого успеха: MCP Events доступны только в eligible
ChatGPT (web/desktop cloud) при включённых workspace controls, а доступность
Dot проверяется только живым smoke 6.2.

### Три разные идентичности — не путать

- **`sub` access-токена** — это User ID тестового пользователя **Auth0**.
  Именно он пишется в `DOT_BRIDGE_ALLOWED_SUBJECTS` (allowlist моста) и в
  `DOT_BRIDGE_TARGET_SUBJECT` (адресат заданий отправителя). Узнать заранее:
  Auth0 Dashboard → *User Management → Users* → открыть отдельного тестового
  пользователя → поле **User ID** (у database-пользователя начинается с
  `auth0|…`; у social-подключений префикс другой — копировать как есть).
- **ChatGPT ID здесь нет**: токен выдаёт Auth0 от имени тестового пользователя,
  а не ChatGPT. Вход в личный ChatGPT и consent на подключение не меняют `sub`.
- **CIMD `client_id`** — HTTPS URL документа клиента ChatGPT (не секрет),
  а **`tunnel_id`** и runtime key туннеля — третьи, независимые значения.

### Auth0: публичный IdP обязателен

Authorization server **не туннелируется**: браузер пользователя ходит на
`authorization_endpoint` напрямую, discovery и token endpoint вызывает сам
ChatGPT. Если IdP достижим только внутри частного периметра, OAuth встанет,
даже когда MCP через туннель жив. По scaffold:

1. *Applications → APIs → Create API*: Identifier = будущий canonical resource
   id моста (см. таблицу ниже), профиль Auth0, алгоритм `RS256`.
2. *Tenant Settings → Default Audience* = тот же Identifier, иначе Auth0
   вернёт зашифрованный JWE вместо проверяемого RS256 JWT.
3. *Settings → Advanced*: включить **Client ID Metadata Document (CIMD)
   Registration**; затем *Applications → Create Application → Import from URL*,
   вставить точный CIMD URL со страницы управления MCP-подключением
   (не угадывать: при CIMD это либо стабильный
   `https://chatgpt.com/oauth/client.json`, либо callback-ID-специфичный
   `https://chatgpt.com/oauth/{callback_id}/client.json` — какой именно,
   показывает UI), *Preview → Create*.
4. Доступ CIMD-клиента к API: *APIs → (API) → Application Access* — grant
   User-Delegated Access с правом `dotbridge:access` на этот API
   (per-application grant; допустим и default third-party grant, но явный
   per-app проверяемее). Токен обязан фактически нести scope в claim
   `scope`/`scp` — мост проверяет только эти claim и при их отсутствии
   отклоняет fail-closed; отдельное claim `permissions` его не заменяет.
5. Создать отдельного тестового пользователя (*User Management → Users →
   Create User*) и скопировать его User ID (`sub`) в окружение — см. выше.
   Роли Auth0 мост не читает: нужны только allowlist `sub` и scope выше.

### Что чему соответствует (issuer / aud / resource / metadata / scope)

| Значение у моста | Откуда брать |
|---|---|
| `DOT_BRIDGE_JWT_ISSUER` | поле `issuer` из discovery-документа Auth0 (`/.well-known/openid-configuration` или `/.well-known/oauth-authorization-server`) — **точная строка, включая трейлинг-слэш**; мост сравнивает `iss` без нормализации |
| `DOT_BRIDGE_JWT_JWKS_URL` | поле `jwks_uri` из того же документа, как есть |
| `DOT_BRIDGE_RESOURCE_ID` = `DOT_BRIDGE_JWT_AUDIENCE` | Identifier API из шага 1 Auth0; ChatGPT эхом шлёт его как OAuth-параметр `resource`, Auth0 обязан вернуть его в `aud` токена |
| Metadata URL (`DOT_BRIDGE_RESOURCE_METADATA_URL`) | мост сам отдаёт `GET /.well-known/oauth-protected-resource/mcp` локально; в `WWW-Authenticate` при 401 (и в tool `_meta`) идёт **этот** URL фактического локального origin (`http://127.0.0.1:8801/.well-known/oauth-protected-resource/mcp`), а не производный от Identifier; туннель переписывает его на tunnel URL. Без env-переменной — прежний вывод RFC 9728 из `resource` |
| `authorization_servers` | мост отдаёт `[DOT_BRIDGE_JWT_ISSUER]`; для туннеля `authorization_servers[0]` — единственный источник правды для поиска metadata IdP |
| `DOT_BRIDGE_JWT_REQUIRED_SCOPES` | по умолчанию `dotbridge:access` (см. шаг 4); `scopes_supported` моста = ровно этот набор |

Требования к metadata authorization server (иначе ChatGPT не пройдёт flow):
`code_challenge_methods_supported` содержит `S256` (без него MCP не
поддерживается), `client_id_metadata_document_supported: true` для CIMD,
`token_endpoint_auth_methods_supported` — методы, которые AS реально
принимает (для CIMD ChatGPT умеет `none` и `private_key_jwt`; берётся
пересечение множеств AS и CIMD-документа — сверять с фактической metadata
Auth0, не придумывать). Если AS рекламирует OIDC-scopes (`openid`, `email`,
`profile`), ChatGPT запросит их по умолчанию — убедитесь, что они разрешены
клиенту, иначе consent/token разойдутся с ожидаемым.

Redirect URI и issuer identification: точный redirect URI копируется со
страницы управления MCP-подключением. Стабильный
`https://chatgpt.com/connector_platform_oauth_redirect` ChatGPT использует,
только если AS выполняет RFC 9207: `authorization_response_iss_parameter_supported: true`
и `iss` в **каждом** ответе (успех и ошибка) точно равен metadata `issuer`
(сравнение без нормализации слешей/регистра); иначе — callback-ID-специфичный
`https://chatgpt.com/connector/oauth/{callback_id}` из UI. Локальный/угаданный
redirect в allowlist не добавлять.

PKCE S256 выполняется ChatGPT автоматически; мост его не реализует. Эталон
проверен локально (RFC 7636, приложение B): verifier
`dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk` даёт challenge
`E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM`
(SHA-256 + base64url без padding) — совпало. Свой verifier ChatGPT генерирует сам.

### Tunnel-client: embedded stub ≠ HTTP-профиль моста

`--embedded-mcp-stub` / `--embedded-stateless-mcp-stub` — встроенная демка
туннеля (инструменты `server_info`/`echo`/`uppercase`): без моста, БД и OAuth.
Она проверяет только транспорт туннеля и **не** заменяет профиль ниже.

Реальный путь — HTTP-профиль на loopback-мост (PowerShell, значения — только
плейсхолдеры; runtime key создаётся в Platform → Runtime API keys, нужен
Tunnels Read+Use, и живёт лишь в окружении процесса — не в argv/логах/файлах):

```powershell
$env:CONTROL_PLANE_API_KEY = "<runtime key>"        # не admin key
$env:CONTROL_PLANE_TUNNEL_ID = "<tunnel_…>"          # Platform tunnel settings; туннель ассоциирован с целевым ChatGPT workspace и Platform org
tunnel-client help quickstart                        # точные флаги именно вашей версии
tunnel-client init --profile dot-bridge-http --tunnel-id $env:CONTROL_PLANE_TUNNEL_ID --mcp-server-url http://127.0.0.1:8801/mcp
tunnel-client doctor --profile dot-bridge-http --explain
tunnel-client run --profile dot-bridge-http
```

Если установленная версия `init` требует `--sample`, имя уточнить через
`tunnel-client profiles samples list` и `init --help`; sample не угадывать.
До `run`: создатель туннеля — Tunnels Read+Manage, runtime-ключ и оператор
ChatGPT-подключения — Read+Use; tunnel виден в ChatGPT лишь при ассоциации
с целевым workspace. Здоровье туннеля смотреть по `/healthz` и `/readyz`
(адрес — из профиля/стартового вывода вашей версии; по умолчанию
`127.0.0.1:8080`), моста — `GET /readyz` на `127.0.0.1:8801`
(БД доступна и JWT настроен). Держите `run` живым на время создания
custom MCP (Plugins → Add custom MCP server → Connection: Tunnel →
выбрать этот `tunnel_id` → OAuth) и всех вызовов.

Проброс `Authorization`: по `tunnel-client` onboarding заголовки
`Authorization` туннель **сам** форвардит на настроенный origin MCP —
отдельного флага для этого заголовка не существует и не нужно. Кастомные
заголовки приложения форвардятся после санитизации, кроме фиксированных
proxy/hop-by-hop (включая перечисленные в `Connection`), внутренних auth и
IP-forwarding заголовков. Discovery GET защищённого ресурса туннель тоже
форвардит и переписывает URL в metadata на tunnel-service URL того же id.
Trusted origin для authorization server обязателен: по умолчанию
`tunnel-client` доверяет discovery только сконфигурированному origin MCP
(`http://127.0.0.1:8801`), а `authorization_servers[0]` моста — публичный
Auth0, то есть **другой** origin; без явного доверия discovery/OAuth к
нему не пройдёт (OAuth-protected MCP notes в `configuration.md`
tunnel-client: authorization server другого origin должен быть явно
trusted; формат — только origin без path). Отдельный opt-in
`--harpoon.oauth-forward-origin` / `HARPOON_OAUTH_FORWARD_ORIGINS`
относится к Harpoon OAuth shim, не к bearer-пути основного MCP, и здесь
не нужен; `MCP_OAUTH_DISCOVERY=disabled` не ставить. Лаунчер
`Start-DotBridge-Http.ps1` выставляет `MCP_OAUTH_TRUSTED_ORIGINS` только
в дочерние процессы `tunnel-client doctor` и `run` (не в мост и не в
`init`/`health`), значением `scheme://host[:port]` явно переданного
`-Issuer` — не из заголовков и не из произвольных данных; при ручном
запуске эквивалент — `--mcp.oauth-trusted-origin <origin issuer>` или та
же env-переменная у процесса туннеля (origin'ы разделяются переводом
строки). Неизвестных значений и адресов не придумывать: брать из
`help`/`doctor --explain` установленной версии.

### Окружение процесса моста (без значений в репозитории)

```powershell
$env:DOT_BRIDGE_JWT_ISSUER = "<issuer из discovery Auth0, точная строка>"
$env:DOT_BRIDGE_JWT_AUDIENCE = "<Identifier API Auth0>"
$env:DOT_BRIDGE_RESOURCE_ID = "<тот же Identifier API = resource>"
$env:DOT_BRIDGE_RESOURCE_METADATA_URL = "http://127.0.0.1:8801/.well-known/oauth-protected-resource/mcp"
$env:DOT_BRIDGE_JWT_JWKS_URL = "<jwks_uri из discovery Auth0>"
$env:DOT_BRIDGE_JWT_REQUIRED_SCOPES = "dotbridge:access"
$env:DOT_BRIDGE_ALLOWED_SUBJECTS = "<User ID тестового пользователя Auth0>"
$env:DOT_BRIDGE_TARGET_SUBJECT = "<тот же User ID тестового пользователя Auth0>"
```

### Проверенный синтетический пример

Проверено локально `fullmatch` и равенством nonce (длина 19, внутри 8–64
и набора `[A-Za-z0-9_-]`): при nonce `smoke7Kq2Fitler2026` задание —
`dot-bridge synthetic smoke smoke7Kq2Fitler2026`, ожидаемый ответ Dot —
`dot-bridge synthetic result smoke7Kq2Fitler2026`. Это офлайн-проверка
шаблона, а не живой цикл: живой успех фиксирует только задача 6.2.

## Ручные шаги пользователя (не выполнены автоматически)

1. (6.1a) По разделу «Первая настройка OAuth» выше: `tunnel-client` с
   embedded stub переключить на HTTP-профиль собственного моста
   (`--mcp-server-url http://127.0.0.1:8801/mcp`); runtime key — только
   в окружении процесса, без аргументов/логов. Проверить
   `tunnel-client doctor --profile <name> --explain`, `/healthz`, `/readyz`
   на Windows и что вызывающий через Tunnel различим как OAuth-субъект
   (`sub` тестового пользователя Auth0 из allowlist). Без различимого
   принципала — стоп.
2. (6.2) Подписка Dot на `task.created`, verification, синтетический цикл
   `submit` → доставка → `claim` без ручной пересылки → `report` → `result`
   по тому же ID; след без секретов в ChatGPT и локальном журнале; отписка.
   До успеха проектные данные остаются заблокированы режимом синтетики.

## Диагностика попыток 6.2 (без секретов)

Живой тест показал: Dot видит инструменты и событие `task.created`, но две
попытки завершились `Unable to complete task request` при 0 записей в
`verification_cache` и подписках (+8 HTTP 200, +4 HTTP 202 по логам туннеля).
Для следующего запуска в существующей приватной SQLite ведётся журнал
`diagnostics` (последние 200 записей): время, фиксированное имя метода
(`initialize`/`tools/list`/`events/list`/`events/subscribe`/
`events/unsubscribe`/`other`), исход auth (только allowlisted reason, тело
до авторизации не разбирается), этап (`received`/`auth`/`callback_verify`/
`delivery`), итог (`ok` или allowlisted reason) и числовой HTTP-статус
callback, если был. URL, заголовков, идентификаторов, токенов, payload и
текстов исключений в журнале нет; ошибки записи его не ломают.

Прочитать после попытки (та же БД, что у живого процесса; открыть только
для чтения через API моста):

```powershell
python -c "from dot_bridge.config import BridgeConfig; from dot_bridge.store import BridgeStore; [print(r) for r in BridgeStore(BridgeConfig.from_env()).diagnostics(100)]"
```

Либо напрямую только таблицу журнала:
`SELECT ts, method, auth, stage, outcome, status, detail FROM diagnostics ORDER BY id DESC LIMIT 100;`
(время — ISO-8601 UTC в выводе API; в таблице хранится epoch).

Только при `outcome=non_public_address` (verification и delivery) журнал
дополнительно хранит `detail` из фиксированных категорий — без хоста, IP,
URL и любого произвольного текста: `h=<класс хоста>;a=<категории адресов>`
(все заблокированные при смешанном ответе). Классы хоста:
`api_openai_com` (точный `api.openai.com`), `chatgpt_com` (точный
`chatgpt.com`), `sub_openai_com`, `sub_chatgpt_com`, `openai_org`,
`other_host`. Классы адресов: `fake_ip_198_18_15` (диапазон 198.18.0.0/15 —
признак fake-IP/TUN, напр. FlClashX), `loopback`, `private`, `ipv6_ula`,
`special_other`. Reason при этом не меняется, защита не ослабляется:
соединение к заблокированным адресам не открывается. Пример чтения:
`h=api_openai_com;a=fake_ip_198_18_15` = callback на точный
`api.openai.com`, DNS вернул только fake-IP адреса прокси.

Дополнительно: неожиданные исключения без `reason` (fallback
`verification_failed`) пишут `detail` с категорией типа (`;ty=ssl|timeout|os|value|type|attribute|lookup|runtime|other`)
и фазой из снимка транспорта; статус пишется, если доступен. Найденный
корень одного такого случая: дубликат `PhaseTracker` в store без
`expired()` ломал реальный путь перед send (`AttributeError` →
`verification_failed`); остался единый класс из `webhooks`, полный путь
подтверждает ровно один подписанный POST на verify и на deliver.

При таймауте (verification/delivery) тот же `detail` несёт фазу транспорта
фиксированными токенами: `ph=<dns|connect|tls|send|read_headers|read_body|external>;fam=<v4|v6|mixed|none>;c=<порядковый>/<всего кандидатов>;ms=<мс в фазе>`.
`ph=external` — срабатывание внешнего дедлайна у произвольной тестовой
функции без снимка; для реального транспорта при срабатывании внешнего
таймера пишется снимок его последней фазы с меткой `;ext=1` (напр.
`ph=connect;fam=v4;c=1/1;ms=250;ext=1`, фаза per-call, потокобезопасно, без
общего глобального состояния). Граница одна — от начала bounded-вызова:
реальный транспорт обязан укладываться в тот же абсолютный дедлайн и не
начинает POST после него. Кандидатам connect/TLS
выделяется только равная доля остатка общего бюджета (10 с сохраняется):
зависший первый IP не съедает время остальных, повторных POST после отправки
нет, отправка после дедлайна не выполняется. Наблюдавшийся ранее живой случай
(`events/subscribe ok` → через ~10 с `callback_verify timeout`) — история;
его корень для одной из попыток был найден офлайн (см. выше про дубликат
`PhaseTracker`), а более поздняя успешная попытка зафиксирована ниже.

Если домен попадает в `other_host`, мост намеренно не записывает его имя —
заранее **предлагается** (не реализовано и не включается молча) локальный
ручной способ опознавания вне моста: пользователь сам выполняет DNS-запрос
искомого callback-домена на своей машине (напр. `nslookup <домен>` /
`Resolve-DnsName <домен>` средствами операционной системы, вне журнала
моста) и сверяет полученные адреса/категории с `detail` по времени попытки.
Добавлять захват хоста/IP в БД или логи не предлагается.

6.1a по факту выполнен: Windows `doctor` успешен (лаунчер иначе
прекращается), health 200, Dot реально перечислил три инструмента и
событие, вызовы через HTTP прошли JWT с allowlist.

Живой результат 2026-12-18 (со слов тестирующего агента): успешная
verification подписки `task.created` подтверждена Dot пользователю в
17:54:59 UTC; первое задание без allowlist отменено через MCP в 18:04:23 UTC;
новый настоящий stdio MCP `submit` из OpenCode в 18:04:23 UTC создал
`task_ca0aae36eb3d4eeea57ba85140c53dde` (синтетический режим), один outbox,
одна попытка доставки `delivered`; один самостоятельный claim замечен
примерно через 110 с после submit (это время наблюдения, не точное время
выполнения claim), состояние `reported`, `result` по ID с точным
совпадением nonce, без ручной пересылки. 6.2 остаётся открытой до проверки
явной отписки успешной подписки и подтверждения следа в ChatGPT; ничего
не отключалось.

## Отключение (6.3)

1. В OpenCode: `disabled: true` для сервера отправителя (или удалить запись).
2. Остановить HTTP-процесс моста и `tunnel-client`.
3. В ChatGPT/Dot: отписка (`events/unsubscribe`) / удалить плагин или
   tunnel-ассоциацию в UI.
4. Отозвать/ротировать runtime key туннеля и секреты подписок (только через
   окружение/`{env:...}`); SQLite оставить замороженной до явного решения.

Репетиция офлайн выполнена тестами: после остановки HTTP-процесса запросы
отклоняются (`test_disconnect_rehearsal`), отозванный/неразрешённый субъект и
истёкший токен отклоняются (`JwtAuth`), чужая отписка не останавливает доставку,
повторная отписка идемпотентна. Живая репетиция отключения — часть 6.2.
Автоматического пробуждения OpenCode и бесплатности Dot/Tunnel код не обещает.
