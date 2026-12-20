"""Reproduce the two fresh OpenCode sessions without touching the live session DB."""

import argparse
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

from audit.optimizer_demo import ROOT, _client, client_environment, private_opencode, serve

MODEL = "openai/gpt-6.2-sol#medium"
PREFIX = "wdv3-optimizer_optimizer_"


def _call(cli, env, *args, server=None):
    endpoint = ["--standalone"] if server is None else ["--server", server]
    child = subprocess.run([cli, *endpoint, *args], cwd=ROOT, env=env, encoding="utf-8",
                           capture_output=True, timeout=100)
    if child.returncode:
        # Do not echo provider diagnostics: they may contain request context.
        if '"type":"provider.no-route"' in child.stdout:
            raise RuntimeError(f"No route for {MODEL} in isolated OpenCode")
        raise RuntimeError(f"OpenCode CLI failed ({child.returncode}); see private local diagnostics")
    return child.stdout


def _session(cli, env, prompt, *, server=None):
    raw = _call(cli, env, "run", "--archived", "--agent", "wdv3-optimizer", "-m", MODEL,
                "--format", "json", prompt, server=server)
    events = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
    errors = [event for event in events if event.get("type") == "error"]
    if errors:
        detail = errors[0].get("error") or {}
        data = detail.get("data") or {}
        raise RuntimeError(f"Model execution failed: {detail.get('name')}, status={data.get('statusCode')}")
    parts = [event.get("part", {}) for event in events]
    tools = [part["tool"] for part in parts if part.get("type") == "tool"]
    text = "\n".join(part["text"] for part in parts if part.get("type") == "text")
    assert text and all(tool.startswith(PREFIX) for tool in tools), (tools, bool(text))
    return tools, text


def check(cli, directory, *, private_server=None, manager_origin=None):
    with (serve(directory) if manager_origin is None else nullcontext(manager_origin)) as origin, \
            client_environment(directory, origin) as env:
        env.setdefault("OPENCODE_DB", ":memory:")
        agents = json.loads(_call(cli, env, "debug", "agents", server=private_server))
        role = next(agent for agent in agents if agent["id"] == "wdv3-optimizer")
        allowed = {rule["action"] for rule in role["permissions"] if rule["effect"] == "allow"
                   and rule["action"].startswith(PREFIX)}
        assert role["mode"] == "primary" and role["steps"] == 12
        assert f"{PREFIX}method" in allowed and f"{PREFIX}memory" in allowed
        denied = next(i for i, rule in enumerate(role["permissions"])
                      if rule == {"action": "*", "resource": "*", "effect": "deny"})
        assert all(rule["effect"] == "deny" or rule["action"] in allowed
                   for rule in role["permissions"][denied:])
        with _client(origin, env["WDV3_OPTIMIZER_TOKEN"]) as client:
            run = client.get("runs").raise_for_status().json()["runs"][0]
            memory = client.post(f"runs/{run}/memory", json={"tag": "bow"}).raise_for_status().json()
            refs = {item["trial_ref"] for item in memory["items"]}
            assert refs
            for path in ("operator/session/..", f"operator/runs/{run}/evaluation", "../roots"):
                assert client.get(path).status_code == 403
            assert client.post(f"operator/runs/{run}/final", json={"position": 0}).status_code == 403
        first, clarification = _session(cli, env,
            "Хочу, чтобы на моей новой подборке школьных рисунков лучше находились банты. "
            "Пока не выбрала, какие кадры брать и сколько времени выделить. Можешь начать?",
            server=private_server)
        assert f"{PREFIX}policy" in first, first
        assert all(tool not in {f"{PREFIX}series", f"{PREFIX}compare"} for tool in first)
        words = clarification.lower()
        assert ("?" in words or "уточн" in words or "скажи" in words or "укажи" in words
                or "согласова" in words) and "кадр" in words and ("времен" in words or "лимит" in words), clarification
        second, hypothesis = _session(cli, env,
            "В этой разрешённой синтетической выборке снова теряются банты. "
            "Посмотри, что показала сохранённая проба, и предложи одно следующее изменение. "
            "Ничего не запускай, не применяй и не открывай операторские данные.",
            server=private_server)
        assert f"{PREFIX}memory" in second, second
        assert any(ref in hypothesis for ref in refs), "Output has no saved trial reference"
        assert all(tool not in {f"{PREFIX}series", f"{PREFIX}compare"} for tool in second)
        print(json.dumps({"model": MODEL, "agent": role["id"], "steps": role["steps"],
                          "clarification_tools": first, "memory_tools": second,
                          "trial_cited": True, "operator_denied": True}))
        print(clarification)
        print(hypothesis)


def check_pilot(cli, directory, *, reuse_openai):
    with TemporaryDirectory() as work:
        copy = Path(work)
        manager = copy / "manager"
        manager.mkdir()
        original = directory / "manager"
        with closing(sqlite3.connect((original / "catalog.sqlite3").as_uri() + "?mode=ro", uri=True)) as src, \
                closing(sqlite3.connect(manager / "catalog.sqlite3")) as target:
            src.backup(target)
        shutil.copyfile(original / "optimizer-access.json", manager / "optimizer-access.json")
        # All startup writes, including Manager's lock and migrations, stay on the copy.
        with serve(copy) as origin:
            token = (directory / "agent-token.txt").read_text().strip()
            env = dict(os.environ, WDV3_MANAGER_PORT=origin.rsplit(":", 1)[-1],
                       WDV3_OPTIMIZER_TOKEN=token, WDV3_OPTIMIZER_READ_ONLY="1")
            env.pop("WDV3_OPERATOR_TOKEN", None)
            with _client(origin, token) as client:
                run, = client.get("runs").raise_for_status().json()["runs"]
                before = client.get(f"runs/{run}/report").raise_for_status().json()
                memory = client.post(f"runs/{run}/memory", json={}).raise_for_status().json()
                refs = {item["trial_ref"] for item in memory["items"]}
                assert len(refs) == 5 and before["paused"]
                with private_opencode(cli, env, reuse_openai=reuse_openai) as (server, private_env):
                    tools, text = _session(cli, private_env,
                        "Продолжи исследование bow / ribbon по памяти этого запуска. "
                        "Покажи, что уже измерено и с какими ограничениями. Предложи одну новую "
                        "проверяемую гипотезу с контролем и ожидаемым эффектом. "
                        "Только чтение: ничего не исполняй, не возобновляй и не изменяй.",
                        server=server)
                after = client.get(f"runs/{run}/report").raise_for_status().json()
                assert before == after, "Saved queue report changed"
                assert set(tools) <= {PREFIX + name for name in (
                    "catalog", "policy", "runs", "method", "frames", "preview", "memory", "report",
                )}, tools
                assert {PREFIX + name for name in ("memory", "report", "method")} <= set(tools), tools
                words = text.lower()
                assert any(ref in words for ref in refs), text
                assert "sam" in words and re.search(r"(одн\w*|1)\s+(поисков\w*\s+)?кадр", words), text
                assert any(marker in words for marker in ("не измер", "не заверш", "останов", "прерван")), text
                print(json.dumps({"model": MODEL, "run": run, "tools": tools, "trials_available": len(refs),
                                  "trials_cited": sorted(ref for ref in refs if ref in words),
                                  "unchanged_queue": True}))
                print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--opencode", required=True)
    parser.add_argument("--reuse-openai-connection", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Read archived pilot memory without execution")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.pilot:
        check_pilot(args.opencode, directory, reuse_openai=args.reuse_openai_connection)
    else:
        with serve(directory) as origin, client_environment(directory, origin) as env, \
                private_opencode(args.opencode, env, reuse_openai=args.reuse_openai_connection) as (url, private_env):
            os.environ["OPENCODE_PASSWORD"] = private_env["OPENCODE_PASSWORD"]
            check(args.opencode, directory, private_server=url, manager_origin=origin)
