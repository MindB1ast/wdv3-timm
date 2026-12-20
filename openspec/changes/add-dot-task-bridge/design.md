# Design

## Context

См. `proposal.md` (Why) и `specs/dot-task-bridge/spec.md` (требования). Сверено с официальными документами: MCP Events (`https://developers.openai.com/plugins/build/mcp-events.md`), Secure MCP Tunnel (`https://developers.openai.com/api/docs/guides/secure-mcp-tunnels.md`), MCP в OpenCode V2 (`https://opencode.ai/v2/docs/mcp-servers`).

Наблюдаемые реалии проекта и платформ:

- Существующие адаптеры проекта (`wdv3_mcp.py`, `wdv3_optimizer_mcp.py`) — локальные stdio MCP на FastMCP, ходят в loopback Manager и к мосту отношения не имеют: мост не должен читать/писать БД Manager, поэтому это отдельный автономный модуль.
- OpenCode V2: серверы лежат под `mcp.servers`, локальный — `type: "local"`, `command` массивом, секреты в `environment` ссылками `{env:NAME}` (не `$NAME`), отключение — `disabled: true`; remote (Streamable HTTP) — `type: "remote"` + абсолютный `url`, OAuth по умолчанию или `oauth: false` только при ином documented credential.
- Tunnel: `tunnel-client` внутри доверенной границы делает только исходящий HTTPS к OpenAI (`api.openai.com:443`, опционально mTLS `mtls.api.openai.com:443`), long-poll очереди и форвардит JSON-RPC в локальный MCP (stdio-команда или HTTP URL, доступный клиенту туннеля). Нужны `tunnel_id`, runtime API key, ассоциации Platform org + ChatGPT workspace; создание — Tunnels Read+Manage, запуск/выбор — Read+Use. Лимиты по умолчанию: 10 MiB сериализованный конверт, 120 с абсолютный бюджет запроса, 600 запр./мин, очередь 1000. AuthZ сервера OAuth discovery может идти через туннель, но authorization server сам автоматически не туннелируется.
- Events: объявляются capability `events` в `initialize` (или `server/discover` для протокола `2026-07-28`) на том же аутентифицированном Streamable HTTP endpoint, что и tools; методы `events/list|subscribe|unsubscribe`; доставка только webhook; нужна persistent subscription storage и исходящий HTTPS на callback; payload одного POST ≤ 256 KiB; подпись Standard Webhooks; проверка callback подписанным одноразовым challenge до отправки данных; polling/`gap`/`terminated` этим интеграционным профилем не поддерживаются.
- MCP Events доступны только в eligible ChatGPT (web/desktop cloud) и для dots при включённых workspace controls — отсюда ранний smoke-gate, а не предположение о доступности.

## Goals / Non-Goals

**Goals:**

- Две минимальные поверхности с общей очередью SQLite и явными правами.
- Синтетический живой smoke до проектных данных и офлайн-симуляция всего lifecycle без сети.

**Non-Goals:**

- Публичный ingress, публичная публикация плагина, сторонние auth bridge и ключи Codex.
- Автоматическое пробуждение OpenCode, обещание бесплатности Dot/Tunnel, чтение путей проекта, команды, правки, БД Manager.

## Decisions

### 1. Два процесса, одна очередь

Отдельный stdio-процесс отправителя (OpenCode) и отдельный HTTP-процесс для Dot/Tunnel; общая — только SQLite-база моста и политики. Обоснование: разные принципалы и права; отправитель не может `claim`/`report`, Dot не может отправительского `submit`/`result`.

Альтернативы отклонены: один процесс с обоими транспортами (смешивает права и жизненный цикл); прямое подключение OpenCode к HTTP endpoint Dot (не даёт пользовательской Dot-подписки и разделения прав).

### 2. Модель SQLite

Таблицы (семантически): `jobs` (id, idempotency_key UNIQUE по отправителю, kind, snapshot text, state, principal owner, lease_token_hash, lease_expires_at, claim_count, result text nullable, created/updated/deadline), `subscriptions` (детерминированный id из принципала+callback+event+канонических аргументов, principal, callback URL, secret_enc или эквивалент ограниченного доступа, expires/refresh_before, cursor=null), `outbox` (event_id UNIQUE, subscription id, payload ≤ 256 KiB, attempts, next_attempt_at, last_status), `deliveries`/`attempts` аудит без секретов. Один писатель через транзакции и `busy_timeout`; `claim` — атомный условный UPDATE/SELECT по сроку lease.

Альтернативы: файлы/очередь в памяти — отклонены (нужен переживающий перезапуск outbox и подписки по Events); отдельная БД Manager — запрещена границей change.

Lease token и `whsec_` секреты: в базе хранить только хэш lease token (сравнение при `report`); signing secret подписки нужен для подписи, поэтому хранится в той же ограниченной локальной базе с правами только владельцу процесса, не логируется и не попадает в снимки; ротация при refresh — замена секрета с коротким окном двойной подписи, как в Events docs.

### 3. Tunnel как единственный путь к Dot

HTTP endpoint слушает loopback (или частный адрес внутри той же границы), `tunnel-client` с `--mcp-server-url` на него; публичный listener не открывается. Аутентификация настраивается при создании custom MCP в ChatGPT по Tunnel-документации и проверяется на endpoint; дополнительно endpoint принимает только вызовы с различаемым принципалом — если в smoke принципал через туннель не различим для владения подписками/lease, работа останавливается, а не подменяется статичным общим секретом без проверки. Runtime key `tunnel-client` задаётся окружением (`CONTROL_PLANE_API_KEY`), не аргументами/логами.

Альтернатива «публичный HTTPS proxy» отклонена для этой задачи: расширяет поверхность без нужды.

### 4. Events и callback

Endpoint объявляет `events` и реализует `events/list`, `events/subscribe`, `events/unsubscribe`. Пользователь заранее поручает Dot отслеживать `task.created`. При первом `submit` задание и записи outbox для подходящих активных подписок записываются одной транзакцией. Повторный `submit` не создаёт новое событие. После фиксации транзакции отправляется уведомление с данными `{task_id, state}` без текста задания и токенов. Dot запрашивает задание через `claim` по ID; проверяются права и актуальность задания. После `report` отправитель читает `result` по ID. Завершение не порождает новое `task.created`.

Callback verification и доставка — общий validated transport: только HTTPS без credentials/fragment, без прокси и редиректов, DNS разрешается и валидируется на момент соединения, соединение идёт на проверенный IP с сохранением исходного хоста для TLS (защита от rebinding), таймаут ограничен. Лимиты из docs: `whsec_` ключ декодируется в 24–64 байта, challenge одноразовый/короткий/свежий `webhook-id`, сравнение в constant time, успешная verification кэшируется ограниченно по принципалу+URL; при ошибке — JSON-RPC `-32015` с `data.reason`. Доставка — одна подпись на попытку, тело сериализуется один раз, `eventId` сохраняется при ретраях, 410/413 не повторяются; подписка идемпотентна по каноническому JSON аргументов, `refreshBefore` конечен (TTL `null` не принимается без явного решения на smoke).

Уточнение 5.2 для smoke 6.2: только `DOT_BRIDGE_DOH=1` заменяет системный resolver callback на прямой DoH (Cloudflare, резерв Google при недоступности транспорта). Провайдер получает только DNS-вопросы A и AAAA об имени; TLS проверяется по фиксированному IP. В общем бюджете выделяется до 4 с на оба вопроса и резерв. Некорректный ответ или непубличный адрес блокирует вызов без перехода на другой DNS; проверенный IP и исходный TLS-хост используются как прежде.

Альтернативы: polling/streaming — не поддерживаются интеграцией ChatGPT; невалидированный `fetch` — запрещён docs как небезопасный для произвольных подписчиков.

### 5. Лимиты как часть контракта

Конфиг задаёт меньшие из действующих пределов: снимок задания и `report` — заметно ниже 10 MiB конверта Tunnel с запасом на сериализацию; событие — ≤ 256 KiB; сроки: deadline задания, lease TTL краткий, бюджет запроса ≤ 120 с учитывает очередь Tunnel. Превышения — явные ошибки до записи.

### 6. Офлайн-симуляция и живой smoke разделены

Офлайн: фальшивый callback HTTP-сервер и инъектируемый validated transport/resolver в тестах, локальный MCP-клиент к HTTP endpoint без Tunnel, перезапуск процессов на той же SQLite, повторные/просроченные lease и webhook-дубли. Живой успех подтверждает только синтетический smoke с пользователем через реальный аккаунт; mock помечается именно как mock.

## Risks / Trade-offs

- [Dot/Pro 100/Windows или workspace controls недоступны] → smoke-gate до проектных данных; при блокере стоп, отключение и отзыв, проект не страдает.
- [Tunnel несовместим с Events-подпиской end-to-end (callback идёт не через туннель, а исходящим HTTPS локального хоста к ChatGPT callback URL)] → smoke проверяет полный цикл subscribe→verification→delivery→unsubscribe именно в этой связке; при несовместимости — стоп и пересмотр change, а не молчаливый fallback.
- [Принципал через Tunnel не различим] → нельзя надёжно владеть подписками/lease; критерий остановки smoke (см. Решение 3).
- [Секрет подписки в SQLite] → права на файл/каталог только владельцу, секреты не в логах, ротация при отзыве; компромисс осознан, ключи Codex не участвуют.
- [Длинные задания vs 120 с Tunnel] → работа Dot не обязана укладываться в один MCP-запрос: `claim` краток, результат — отдельным `report`; долгие вызовы запрещены политикой.
- [Windows-совместимость `tunnel-client` и loopback admin UI] → проверяется `tunnel-client doctor --profile ... --explain` и `/healthz`/`/readyz` на smoke-машине пользователя.

## Migration Plan

1. Проверить доступ Dot, привязку Tunnel и обычный вызов инструмента. У встроенной заглушки v0.0.23 проверен `uppercase`; проверка Events и `doctor --profile` относится к собственному серверу.
2. Реализовать минимальный мост по `tasks.md` и проверить его офлайн на синтетических данных. Для живой проверки подключить HTTP-профиль с проверкой принципала, выполнить `doctor` и проверки готовности. Конфигурация отправителя отключена по умолчанию (`disabled: true`); пользователь включает её и проверяет `opencode mcp list`. Подтвердить подписку и полный цикл `task.created` без ручной пересылки задания. До успеха проектные данные заблокированы.
3. Rollback: отключить сервер в OpenCode, остановить `tunnel-client` и HTTP-процессы, unsubscribe/удалить плагин или ассоциацию tunnel, отозвать runtime key, ротировать секреты подписок; SQLite оставить замороженной до явного решения пользователя об удалении.

## Open Questions

- Поддержит ли Dot на конкретном аккаунте Pro 100/Windows подписку и запуск по `task.created` — проверяется живым вызовом.
- Различимость принципала через Tunnel для подписок — разрешает smoke; если нет, нужен пересмотр change до проектных данных.
- Поддерживает ли установленная Windows версия `tunnel-client` нужный профиль — проверяется doctor на машине пользователя.
