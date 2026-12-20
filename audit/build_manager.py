"""Build the portable Manager on the target OS with Python 3.12+."""

import argparse
import hashlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

if __package__:
    from .remote_package import COMFY, SCRIPTS as ENGINE_SCRIPTS, regular
else:  # python audit/build_manager.py
    from remote_package import COMFY, SCRIPTS as ENGINE_SCRIPTS, regular

ROOT = Path(__file__).resolve().parents[1]
# LocalServer runs a separately configured Python from the portable root.
# Include the engine sources fingerprinted by version_pin, not its ML environment.
SCRIPTS = (
    *(name + ".py" for name in ENGINE_SCRIPTS.split()),
    "optimizer_export.py",
    "optimizer_graph.py",
    "region_worker.py",
    "remote_snapshot.py",
    "result_catalog.py",
    "result_package.py",
    "sam3_backend.py",
    "sam_checkpoint.py",
    "sam_masks.py",
    "tag_review.py",
    "tagger_models.json",
)
SERVER_MODULES = (
    "__init__", "__main__", "app", "archive_semantics", "archive_stream",
    "contract", "cuda_service", "delivery", "inference", "inference_core",
    "inference_export", "journal", "manifest", "prepare", "receipts",
    "resident_models", "runtime", "simulation", "standalone", "uploads",
)
MODULES = (
    "__main__",
    "api",
    "authoring",
    "catalog",
    "changes",
    "comfy_evidence",
    "comfy_review",
    "comparative",
    "danbooru",
    "direct",
    "discovery",
    "dot_research_api",
    "dot_research_coordinator",
    "dot_research_deltas",
    "dot_research_history",
    "dot_research_pilot",
    "dot_research_policy",
    "dot_research_protocol",
    "dot_research_review_queue",
    "dot_research_sender",
    "dot_research_snapshots",
    "dot_research_store",
    "dot_research_visual",
    "dot_research_visual_api",
    "dot_research_visual_gate",
    "gallery",
    "generation",
    "history",
    "horde",
    "impact",
    "journal",
    "knowledge",
    "library",
    "lineage",
    "locking",
    "methods",
    "migrations",
    "optimizer_activation",
    "optimizer_api",
    "optimizer_catalog",
    "optimizer_contract",
    "optimizer_data",
    "optimizer_evaluation",
    "optimizer_memory",
    "optimizer_method",
    "optimizer_planner",
    "optimizer_queue",
    "optimizer_review",
    "optimizer_store",
    "original_review",
    "pod_api",
    "pod_archive",
    "pod_archive_check",
    "pod_archive_parity",
    "pod_archive_wire",
    "pod_client",
    "pod_local",
    "pod_loopback",
    "pod_preparation",
    "pod_preparation_groups",
    "pod_supervisor",
    "pod_transport",
    "pod_upload",
    "primary",
    "region_jobs",
    "review_types",
    "tag_context",
    "tag_execution",
    "tag_jobs",
    "vocabularies",
)
RUNTIMES = {
    "win32": (
        "pc-windows-msvc",
        "6fba7f2ae506facf41d457ea8293c7497910a675c69a4e954875169410a50402",
        "python/python.exe",
    ),
    "linux": (
        "unknown-linux-gnu",
        "731af898886c5f821890dc901eca3c651cca8e51fa7308c159d12a1194aeac91",
        "python/bin/python3.12",
    ),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime(folder, source):
    target, digest, binary = RUNTIMES[sys.platform]
    if source is None:
        url = (
            "https://releases.astral.sh/github/python-build-standalone/releases/download/"
            f"20261003/cpython-3.12.15%2B20261003-x86_64-{target}-install_only_stripped.tar.gz"
        )
        source = folder.parent / "runtime.tar.gz"
        with (
            urllib.request.urlopen(url, timeout=90) as response,
            source.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
    if sha(source) != digest:
        raise ValueError(f"Incorrect CPython SHA-256: {source}")
    with tarfile.open(source) as bundle:
        bundle.extractall(folder, filter="data")
    python = folder / binary
    cmd = [python, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run(
        [
            *cmd,
            "install",
            "--no-compile",
            "--only-binary=:all:",
            "--no-warn-script-location",
            "-r",
            ROOT / "manager/requirements.txt",
        ],
        check=True,
    )
    subprocess.run([*cmd, "check"], check=True)
    subprocess.run(
        [
            python,
            "-I",
            "-B",
            "-c",
            """
import sqlite3,ssl,sys,certifi
from PIL import Image
from io import BytesIO
sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE tags USING fts5(name)')
assert ssl.create_default_context(cafile=certifi.where()).get_ca_certs()
buf=BytesIO()
Image.new('RGB',(16,16)).save(buf,'PNG')
Image.open(buf).load()
print(sys.version,ssl.OPENSSL_VERSION,sqlite3.sqlite_version,Image.__version__)
""",
        ],
        check=True,
    )
    # Console scripts generated by pip contain absolute build paths.
    for tool in ("fastapi", "httpx", "uvicorn", "idna"):
        cli = (
            folder
            / "python"
            / ("Scripts/" + tool + ".exe" if sys.platform == "win32" else "bin/" + tool)
        )
        cli.unlink(missing_ok=True)
    for cache in folder.rglob("__pycache__"):
        shutil.rmtree(cache)
    return python


def application(folder):
    files = [Path("Scripts") / name for name in SCRIPTS]
    files.extend(Path(f"comfy_{name}.py") for name in COMFY.split())
    files.extend(Path("wdv3_server") / (name + ".py") for name in SERVER_MODULES)
    files.extend(Path("manager") / (name + ".py") for name in MODULES)
    files.extend((Path("audit/remote_package.py"), Path("audit/remote_package_yolo.py")))
    files.append(Path("docs/optimizer-method.md"))
    files.extend(Path("examples") / ("comfyui_wdv3_" + name + ".json") for name in (
        "pipeline_yolo", "multi_yolo", "multi_sam", "evidence", "tag_rule_preset", "incremental_folder",
    ))
    dist = Path("manager/dist")
    files.append(dist / "index.html")
    for asset in re.findall(
        r'"/(assets/[\w.-]+\.(?:js|css))"',
        (ROOT / dist / "index.html").read_text("utf8"),
    ):
        files.append(dist / asset)
    for relative in files:
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(regular(ROOT / relative), target)
    for dep in ("vue", "lucide-vue-next"):
        shutil.copyfile(
            ROOT / "manager/node_modules" / dep / "LICENSE",
            folder / f"LICENSE-{dep}.txt",
        )
    source = ROOT / "audit/portable"
    shutil.copyfile(source / "README.txt", folder / "README.txt")
    windows = sys.platform == "win32"
    launcher = folder / ("start_manager.bat" if windows else "start_manager.sh")
    launcher.write_text(
        (source / launcher.name).read_text("utf8"),
        "utf8",
        newline="\r\n" if windows else "\n",
    )
    launcher.chmod(0o755)


def _portable_owner(member):
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    return member


def package(folder, output):
    if sys.platform == "win32":
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(folder.parent))
    else:
        with tarfile.open(output, "w:gz", compresslevel=6) as archive:
            archive.add(folder, arcname=folder.name, filter=_portable_owner)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--runtime", type=Path, help="Local copy of pinned CPython archive"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.version):
        parser.error("Invalid version")
    if sys.platform not in RUNTIMES or platform.machine().lower() not in (
        "amd64",
        "x86_64",
    ):
        parser.error("Build on Windows or Linux x86-64")
    out = ROOT / "dist" / args.version
    out.mkdir(parents=True, exist_ok=True)
    suffix = "windows-x86_64.zip" if sys.platform == "win32" else "linux-x86_64.tar.gz"
    name = f"WDV3-Manager-{args.version}-{suffix}"
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work) / "WDV3-Manager"
        python = runtime(folder, args.runtime)
        application(folder)
        subprocess.run(
            [python, "-EsB", "-c",
             "from manager.__main__ import bundle; bundle(); "
             "import manager.tag_execution, manager.pod_local, manager.pod_loopback, "
             "wdv3_server.standalone"],
            cwd=folder,
            check=True,
        )
        package(folder, Path(work) / name)
        shutil.move(Path(work) / name, out / name)
    print(sha(out / name), name)


if __name__ == "__main__":
    main()
