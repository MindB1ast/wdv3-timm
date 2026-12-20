# /// script
# requires-python = ">=3.12"
# ///
"""Пилотная stdio-обёртка сервера WDV3 MCP для add-staged-tagging-pilot.

Проксирует JSON-RPC (MCP) между OpenCode и реальным сервером проекта
``wdv3_mcp.py`` с ограничениями только пилота, без правок прод-файлов:

* отказывается стартовать, если ``WDV3_MANAGER_PORT`` не равен
  изолированному порту пилота 18769 — пилотная сессия не может
  молча подключиться к рабочему Manager (порт 8765 по умолчанию);
* блокирует ``danbooru_search`` во всех режимах, кроме
  names/wiki/aliases/children/parents (posts и неизвестные режимы
  отклоняются локально и никогда не пересылаются дальше);
* полностью блокирует ``danbooru_example`` (просмотр постов) и
  убирает его из ``tools/list``, чтобы модель его не видела;
* пишет каждую попытку discovery-семейства в stderr как свидетельство
  затрат (разрешённые — с режимом, заблокированные — с причиной).

Всё остальное пересылается без изменений. ``remember_tag`` не входит
в запрещённый перечень и проходит с журналированием; чтобы запретить
и его, добавьте имя в ``HIDDEN_TOOLS``.

Запуск как MCP-сервера выполняет OpenCode по конфигурации пилотной
сессии. Отдельная самопроверка без Manager, сети и LLM::

    uv run --python 3.12 --script audit/staged_mcp.py --self-test
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

PILOT_PORT = "18769"
ALLOWED_MODES = ("names", "wiki", "aliases", "children", "parents")
HIDDEN_TOOLS = ("danbooru_example",)
REPO_ROOT = Path(__file__).resolve().parent.parent
CHILD_ARGS = ["uv", "run", "--python", "3.12", "--script", str(REPO_ROOT / "wdv3_mcp.py")]

BLOCK_MODE_TEXT = (
    "Пилотное ограничение add-staged-tagging-pilot: режим {mode} инструмента "
    "danbooru_search запрещён. Разрешены только режимы names, wiki, aliases, "
    "children, parents; режим posts и просмотр постов исключены из пилота. "
    "Запрос не был отправлен."
)
BLOCK_EXAMPLE_TEXT = (
    "Пилотное ограничение add-staged-tagging-pilot: просмотр постов "
    "(danbooru_example) запрещён. Разрешены только режимы names, wiki, "
    "aliases, children, parents инструмента danbooru_search. "
    "Запрос не был отправлен."
)


def log(message: str) -> None:
    try:
        sys.stderr.buffer.write(f"[staged-mcp] {message}\n".encode("utf-8"))
        sys.stderr.buffer.flush()
    except (BrokenPipeError, ValueError, OSError):
        pass


def blocked_response(request_id: Any, text: str) -> bytes:
    return (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"content": [{"type": "text", "text": text}], "isError": True},
            },
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")


def inspect_client_message(message: dict[str, Any]) -> str | None:
    """Причина блокировки вызова инструмента или None, если вызов разрешён."""
    if message.get("method") != "tools/call":
        return None
    params = message.get("params") or {}
    name = params.get("name")
    if name == "danbooru_example":
        log("blocked danbooru_example (просмотр постов запрещён в пилоте)")
        return BLOCK_EXAMPLE_TEXT
    if name == "danbooru_search":
        arguments = params.get("arguments") or {}
        mode = arguments.get("mode")
        if mode not in ALLOWED_MODES:
            log(f"blocked danbooru_search mode={mode!r}")
            return BLOCK_MODE_TEXT.format(mode=repr(mode))
        log(f"allowed danbooru_search mode={mode}")
        return None
    if name == "remember_tag":
        arguments = params.get("arguments") or {}
        log(f"forwarding remember_tag name={arguments.get('name')!r}")
    return None


def _write(stream: Any, payload: bytes) -> None:
    try:
        stream.write(payload)
        stream.flush()
    except (BrokenPipeError, ValueError, OSError):
        pass


def pump_client_to_server(source: Any, sink: Any) -> None:
    for raw in iter(source.readline, b""):
        try:
            message = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            _write(sink, raw)
            continue
        if not isinstance(message, dict):
            _write(sink, raw)
            continue
        reason = inspect_client_message(message)
        if reason is None:
            _write(sink, raw)
        else:
            _write(sys.stdout.buffer, blocked_response(message.get("id"), reason))
    try:
        sink.close()
    except (BrokenPipeError, ValueError, OSError):
        pass


def pump_server_to_client(source: Any, sink: Any) -> None:
    for raw in iter(source.readline, b""):
        try:
            message = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            _write(sink, raw)
            continue
        if isinstance(message, dict):
            result = message.get("result")
            if isinstance(result, dict) and isinstance(result.get("tools"), list):
                tools = result["tools"]
                kept = [
                    item
                    for item in tools
                    if not (isinstance(item, dict) and item.get("name") in HIDDEN_TOOLS)
                ]
                if len(kept) != len(tools):
                    removed = sorted(
                        str(item.get("name"))
                        for item in tools
                        if isinstance(item, dict) and item.get("name") in HIDDEN_TOOLS
                    )
                    result["tools"] = kept
                    raw = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
                    log(f"tools/list: скрыты инструменты {', '.join(removed)}")
        _write(sink, raw)


def serve() -> int:
    port = os.environ.get("WDV3_MANAGER_PORT", "")
    if port != PILOT_PORT:
        log(
            f"отказ запуска: WDV3_MANAGER_PORT={port or '<не задан>'}, "
            f"ожидается {PILOT_PORT} (изолированный Manager пилота). Пилотная "
            "сессия не должна подключаться к рабочему Manager."
        )
        return 2
    child = subprocess.Popen(CHILD_ARGS, cwd=str(REPO_ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    if child.stdin is None or child.stdout is None:  # pragma: no cover
        log("не удалось открыть потоки дочернего процесса")
        return 1
    to_server = threading.Thread(target=pump_client_to_server, args=(sys.stdin.buffer, child.stdin), daemon=True)
    to_client = threading.Thread(target=pump_server_to_client, args=(child.stdout, sys.stdout.buffer), daemon=True)
    to_server.start()
    to_client.start()
    log(f"пилотная обёртка запущена: порт {PILOT_PORT}, дочерний pid {child.pid}")

    child_gone = threading.Event()

    def watch() -> None:
        child.wait()
        child_gone.set()

    threading.Thread(target=watch, daemon=True).start()

    while not child_gone.is_set() and to_server.is_alive():
        time.sleep(0.2)

    if child_gone.is_set():
        try:
            child.stdin.close()
        except (BrokenPipeError, ValueError, OSError):
            pass
        to_client.join(timeout=10)
        log(f"дочерний процесс завершился с кодом {child.returncode}")
        return child.returncode if child.returncode is not None else 1

    try:
        child.stdin.close()
    except (BrokenPipeError, ValueError, OSError):
        pass
    try:
        return child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:
            return child.wait(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover
            child.kill()
            return child.wait(timeout=10)


def say(message: str) -> None:
    try:
        sys.stdout.buffer.write((message + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()
    except (BrokenPipeError, ValueError, OSError):
        pass


def self_test() -> int:
    failures: list[str] = []
    checks = 0

    def check(condition: bool, description: str) -> None:
        nonlocal checks
        checks += 1
        if condition:
            say(f"  ok: {description}")
        else:
            failures.append(description)
            say(f"  FAIL: {description}")

    say("[self-test] локальная логика фильтра")
    for mode in ALLOWED_MODES:
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "danbooru_search", "arguments": {"run": "selftest", "mode": mode, "query": "x"}},
        }
        check(inspect_client_message(message) is None, f"danbooru_search mode={mode} разрешён")
    for mode in ("posts", "example", "remember", "unknown", None):
        arguments: dict[str, Any] = {"run": "selftest", "query": "x"}
        if mode is not None:
            arguments["mode"] = mode
        message = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "danbooru_search", "arguments": arguments},
        }
        reason = inspect_client_message(message)
        check(isinstance(reason, str) and "запрещён" in reason, f"danbooru_search mode={mode!r} блокируется")
    message = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "danbooru_example", "arguments": {"run": "selftest", "post": 1}},
    }
    reason = inspect_client_message(message)
    check(isinstance(reason, str) and "запрещён" in reason, "danbooru_example блокируется")
    message = {
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "remember_tag", "arguments": {"run": "selftest", "name": "x"}},
    }
    check(inspect_client_message(message) is None, "remember_tag проходит с журналированием")

    say("[self-test] живой stdio-обмен с реальным дочерним сервером (без Manager и сети)")
    env = os.environ.copy()
    env["WDV3_MANAGER_PORT"] = PILOT_PORT
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve())],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        lines: queue.Queue[bytes | None] = queue.Queue()

        def read_stdout() -> None:
            assert proc.stdout is not None
            for raw in iter(proc.stdout.readline, b""):
                lines.put(raw)
            lines.put(None)

        threading.Thread(target=read_stdout, daemon=True).start()

        def send(payload: dict[str, Any]) -> None:
            assert proc.stdin is not None
            proc.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            proc.stdin.flush()

        def receive(timeout: float, want_id: Any) -> dict[str, Any] | None:
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    raw = lines.get(timeout=remaining)
                except queue.Empty:
                    return None
                if raw is None:
                    return None
                try:
                    message = json.loads(raw.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if (
                    isinstance(message, dict)
                    and message.get("id") == want_id
                    and ("result" in message or "error" in message)
                ):
                    return message

        send(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "staged-selftest", "version": "1.0"},
                },
            }
        )
        response = receive(timeout=180, want_id=10)
        check(response is not None and isinstance(response.get("result"), dict), "initialize отвечает")
        if response is not None and isinstance(response.get("result"), dict):
            server_info = response["result"].get("serverInfo") or {}
            check(server_info.get("name") == "WDV3", "serverInfo.name == WDV3")

        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 11, "method": "tools/list", "params": {}})
        response = receive(timeout=60, want_id=11)
        names: list[Any] = []
        if response is not None and isinstance(response.get("result"), dict):
            names = [item.get("name") for item in response["result"].get("tools", []) if isinstance(item, dict)]
        check("danbooru_search" in names, "tools/list содержит danbooru_search")
        check("danbooru_example" not in names, "tools/list скрывает danbooru_example")

        send(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "danbooru_search", "arguments": {"run": "selftest", "mode": "posts", "query": "test"}},
            }
        )
        response = receive(timeout=30, want_id=12)
        text = ""
        if response is not None and isinstance(response.get("result"), dict):
            for part in response["result"].get("content", []):
                if isinstance(part, dict) and part.get("type") == "text":
                    text += str(part.get("text", ""))
            check(bool(response["result"].get("isError")) and "запрещён" in text, "mode=posts блокируется, запрос не уходит")
        else:
            check(False, "mode=posts блокируется, запрос не уходит")

        send(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "danbooru_example", "arguments": {"run": "selftest", "post": 1}},
            }
        )
        response = receive(timeout=30, want_id=13)
        if response is not None and isinstance(response.get("result"), dict):
            check(bool(response["result"].get("isError")), "danbooru_example блокируется по stdio")
        else:
            check(False, "danbooru_example блокируется по stdio")

        assert proc.stdin is not None
        proc.stdin.close()
        code = proc.wait(timeout=60)
        check(code == 0, f"обёртка завершается кодом 0 (фактически {code})")
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr is not None else ""
        check("пилотная обёртка запущена" in stderr, "стартовая строка обёртки в stderr")
        check("blocked danbooru_search mode='posts'" in stderr, "блокировка posts отражена в журнале")
        check("blocked danbooru_example" in stderr, "блокировка example отражена в журнале")
    except Exception as error:  # pragma: no cover
        failures.append(f"живая часть самопроверки: {error!r}")
        say(f"  FAIL: живая часть самопроверки: {error!r}")
        try:
            proc.kill()
        except OSError:
            pass

    say("")
    if failures:
        say(f"SELF-TEST FAILED: {len(failures)} из {checks} проверок провалены")
        for item in failures:
            say(f"  - {item}")
        return 1
    say(f"SELF-TEST OK: {checks} проверок пройдено")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv[1:]:
        return self_test()
    return serve()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
