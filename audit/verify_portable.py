"""Exercise an extracted portable archive twice against disposable user data."""

import argparse
import base64
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlencode

WINDOWS = sys.platform == "win32"


def extract(archive, dest):
    if WINDOWS:
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as z:
            z.extractall(dest, filter="data")
    root = dest / "WDV3-Manager"
    assert {p.name for p in root.iterdir()} == {
        "manager",
        "Scripts",
        "python",
        "LICENSE-vue.txt",
        "LICENSE-lucide-vue-next.txt",
        "README.txt",
        "start_manager.bat" if WINDOWS else "start_manager.sh",
    }
    for path in root.rglob("*"):
        assert path.suffix not in (
            ".sqlite3",
            ".safetensors",
            ".onnx",
            ".pt",
            ".ckpt",
            ".env",
            ".pyc",
            ".key",
        )
        assert path.name not in (
            "selected_tags.csv",
            "instance.json",
            "node_modules",
            ".env",
            ".git",
            "token",
        )
    return root


def verify(archive, work):
    data = work / "Данные"
    pics = work / "Фото"
    pics.mkdir()
    (pics / "a.png").write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
    )
    (pics / "a.txt").write_text("dress, hairclip", "utf8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "WDV3_MANAGER_DATA": str(data),
        "WDV3_MANAGER_PORT": str(port),
        "WDV3_NO_PAUSE": "1",
        "PIP_NO_INDEX": "1",
        "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1",
        "NO_PROXY": "127.0.0.1",
    }
    if WINDOWS:
        env["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    else:
        tools = work / "tools"
        tools.mkdir()
        (tools / "dirname").symlink_to("/usr/bin/dirname")
        env["PATH"] = str(tools)
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, method="GET", body=None):
        req = urllib.request.Request(
            url + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Origin": url, "Content-Type": "application/json"},
        )
        with client.open(req, timeout=10) as response:
            raw = response.read()
            return (
                json.loads(raw)
                if response.headers.get_content_type() == "application/json"
                else raw
            )

    for attempt in (1, 2):
        root = extract(archive, work / f"Проверка {attempt}")
        script = root / ("start_manager.bat" if WINDOWS else "start_manager.sh")
        assert os.access(script, os.X_OK)
        cmd = [str(script), "--detach"]
        subprocess.run(cmd, cwd=work, env=env, check=True, timeout=60)
        instance = json.loads((data / "instance.json").read_text("ascii"))
        assert request("/api/health")["instance"] == instance
        try:
            subprocess.run(cmd, cwd=work, env=env, check=True, timeout=60)
            assert request("/api/health")["instance"] == instance
            page = request("/").decode()
            assets = re.findall(r'"/(assets/[^"]+)"', page)
            assert len(assets) >= 2 and all(request("/" + s) for s in assets)
            assert not (data / "vocabularies").exists()
            if attempt == 1:
                rid = request("/api/roots?" + urlencode({"path": pics}), "POST")
                request(f"/api/scan?root={rid}", "POST")
                tag = request(
                    "/api/library/cards",
                    "POST",
                    {"name": "dress", "description": "garment"},
                )
                request(
                    "/api/library/cards", "POST", {**tag, "description": "clothing"}
                )
            assert request("/api/images?q=dress")["count"] == 1
            assert request("/api/picture/1?thumb=true").startswith(b"\xff\xd8")
            hit = request("/api/library?q=clothing")["items"][0]
            card = request("/api/library/cards/" + hit["id"])
            assert card["name"] == "dress" and len(card["history"]) == 2
            print(
                "OK",
                attempt,
                instance["pid"],
                assets,
                card["name"],
                len(card["history"]),
            )
        finally:
            os.kill(instance["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                with socket.socket() as check:
                    check.settimeout(0.1)
                    if check.connect_ex(("127.0.0.1", port)):
                        break
                time.sleep(0.1)
            else:
                raise TimeoutError("Server still running")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        verify(args.archive, Path(work))
