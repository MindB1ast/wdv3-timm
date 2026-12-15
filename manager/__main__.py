import argparse
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from uuid import uuid4

import httpx
import uvicorn

from .api import create_app
from .locking import locked
from .vocabularies import prepare

DIST = Path(__file__).with_name("dist")
PROTOCOL = 1


def options(argv=None):
    p = argparse.ArgumentParser(description="WDV3 Dataset Manager")
    default = Path(os.getenv("LOCALAPPDATA", Path.home())) / "WDV3/Manager"
    p.add_argument("--data", type=Path, default=os.getenv("WDV3_MANAGER_DATA", default))
    p.add_argument("--port", type=int, default=os.getenv("WDV3_MANAGER_PORT", "8765"))
    for flag in (
        "install",
        "no-vocab",
        "retry-vocab",
        "no-browser",
        "launch",
        "detach",
        "serve",
    ):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args(argv)
    if not 1 <= a.port <= 65535:
        p.error("Invalid port")
    a.data = a.data.expanduser().resolve()
    return a


def bundle():
    index = DIST / "index.html"
    if not index.is_file():
        raise ValueError(
            "Missing manager/dist/index.html; restore manager/dist from Git"
        )
    paths = re.findall(r'"/(assets/[\w.-]+\.(?:js|css))"', index.read_text("utf8"))
    if not all(
        any(p.endswith(ext) for p in paths) for ext in (".js", ".css")
    ) or not all((DIST / p).is_file() for p in paths):
        raise ValueError("Incomplete web client; restore manager/dist from Git")
    return {
        "/": index.read_bytes(),
        **{"/" + p: (DIST / p).read_bytes() for p in paths},
    }


def serve(args, marker):
    with locked(args.data / ".server.lock"):
        instance = {
            "protocol": PROTOCOL,
            "id": uuid4().hex,
            "port": args.port,
            "pid": os.getpid(),
        }
        with socket.create_server(("127.0.0.1", args.port)) as sock:
            app = create_app(args.data, instance=instance)
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(instance), "ascii")
            tmp.replace(marker)
            try:
                uvicorn.Server(
                    uvicorn.Config(app, access_log=False, proxy_headers=False)
                ).run(sockets=[sock])
            finally:
                marker.unlink(missing_ok=True)


def ready(url, marker, port, files):
    try:
        instance = json.loads(marker.read_text("ascii"))
        if (
            instance["port"] != port
            or instance["protocol"] != PROTOCOL
            or not instance["id"]
        ):
            return False
        with httpx.Client(base_url=url, timeout=2, trust_env=False) as client:
            return client.get("/api/health").json() == {
                "ok": True,
                "instance": instance,
            } and all(client.get(p).content == body for p, body in files.items())
    except (OSError, ValueError, TypeError, KeyError, httpx.HTTPError):
        return False


def start(args, url, marker, files):
    try:
        with locked(args.data / ".server.lock"):
            pass
    except TimeoutError:
        if ready(url, marker, args.port, files):
            return None
        raise ValueError(
            "Manager already running for these data. Check port or restart it after updating."
        ) from None
    # Match the server's POSIX TIME_WAIT reuse policy on a quick restart.
    try:
        socket.create_server(("127.0.0.1", args.port)).close()
    except OSError as exc:
        raise ValueError(
            f"Port {args.port} unavailable; choose --port or WDV3_MANAGER_PORT"
        ) from exc
    marker.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-B",
        "-m",
        "manager",
        "--serve",
        "--data",
        args.data,
        "--port",
        str(args.port),
    ]
    log = args.data / "manager.log"
    with log.open("ab") as out:
        child = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=out if args.detach else None,
            stderr=subprocess.STDOUT if args.detach else None,
            creationflags=subprocess.CREATE_NO_WINDOW
            if args.detach and os.name == "nt"
            else 0,
            start_new_session=args.detach and os.name != "nt",
        )
    deadline = time.monotonic() + 90
    while child.poll() is None:
        if ready(url, marker, args.port, files):
            return child
        if time.monotonic() > deadline:
            child.terminate()
            break
        time.sleep(0.15)
    raise RuntimeError(
        f"Manager failed to start. See {log if args.detach else 'console'}"
    )


def main():
    args = options()
    args.data.mkdir(parents=True, exist_ok=True)
    marker = args.data / "instance.json"
    if args.serve:
        return serve(args, marker)
    files = bundle()
    url = f"http://127.0.0.1:{args.port}/"
    with locked(args.data / ".launch.lock", 180):
        if args.launch or args.install or args.retry_vocab:
            prepare(args.data, args.retry_vocab, args.no_vocab)
        if args.install:
            return
        child = start(args, url, marker, files)
    print(url, flush=True)
    if args.launch and not args.no_browser and not args.detach:
        webbrowser.open(url)
    if child and not args.detach:
        return child.wait()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        sys.exit(f"WDV3 Manager: {exc}")
