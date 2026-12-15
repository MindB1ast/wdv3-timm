"""Optional local launch bridge. No manager dependencies in ComfyUI."""

import asyncio
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def allowed(request):
    host = request.headers.get("Host", "")
    return (
        request.remote in ("127.0.0.1", "::1")
        and bool(re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?", host))
        and request.headers.get("Origin") == f"{request.scheme}://{host}"
        and not any(
            k.lower() in ("forwarded", "x-real-ip")
            or k.lower().startswith("x-forwarded-")
            for k in request.headers
        )
    )


def launch():
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PYTHON") and k not in ("VIRTUAL_ENV", "CONDA_PREFIX")
    }
    env.update(PYTHON_MANAGER_AUTOMATIC_INSTALL="false", PYTHONIOENCODING="utf-8")
    candidates = [
        ["py", "-3.12"],
        ["uv", "run", "--offline", "--no-project", "--python", "3.12", "python"],
        ["python3.12"],
        ["python"],
    ]
    if sys.version_info[:2] == (3, 12):
        candidates.insert(0, [sys.executable])
    opts = {
        "cwd": ROOT,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "encoding": "utf-8",
        "errors": "replace",
        "creationflags": subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    }
    for cmd in candidates:
        try:
            probe = subprocess.run(
                [*cmd, "-c", "import sys,venv;sys.exit(sys.version_info[:2]!=(3,12))"],
                timeout=10,
                check=False,
                **opts,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if not probe.returncode:
            break
    else:
        raise RuntimeError("Установите Python 3.12 и выполните install.bat")
    result = subprocess.run(
        [*cmd, "-B", "manager_launcher.py", "--detach"],
        timeout=360,
        check=False,
        **opts,
    )
    last = result.stdout.strip().splitlines()[-1:] or [""]
    if result.returncode or not re.fullmatch(r"http://127\.0\.0\.1:\d+/", last[0]):
        raise RuntimeError(f"Проверьте install.bat: {last[0][-400:]}")
    return last[0]


def register(server):
    from aiohttp import web

    @server.routes.post("/wdv3/manager")
    async def open_manager(request):
        if not allowed(request):
            raise web.HTTPForbidden()
        try:
            return web.json_response({"url": await asyncio.to_thread(launch)})
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            return web.json_response({"error": str(exc)}, status=503)
