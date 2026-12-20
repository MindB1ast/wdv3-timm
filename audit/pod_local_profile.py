"""Preview or install a single ordinary Full ViT CPU profile."""
import argparse
from dataclasses import asdict
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import warnings

from Scripts.inference_plan import file_digest
from Scripts.low_ram_loaders import validate_fp32_safetensors
from manager.optimizer_contract import validate_profile
from wdv3_server import standalone
from wdv3_server.archive_stream import V2
from wdv3_server.cuda_service import _check_profiles
from wdv3_server.inference import cpu_vit_workspace, version_pin
from wdv3_server.manifest import Memory

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def _pin_worker():
    """Read only model location and budget; never receive operator credentials."""
    from importlib.metadata import version

    if not sys.flags.no_user_site or not sys.flags.utf8_mode:
        raise ValueError("Unexpected Python environment")
    for package in ("fastapi", "uvicorn", "torch", "timm", "Pillow", "safetensors"):
        version(package)
    wd, ram = sys.argv[1:]
    settings = dict(device="cpu", wd_models={"vit": Path(wd)}, yolo_models={})
    print(version_pin(settings, Memory(int(ram), 0), schema=V2))


def _server_pin(python, wd, workspace):
    # Match manager.pod_local._Launch before Python initializes sys.path.
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR")
           if k in os.environ}
    system = Path(env.get("SystemRoot", r"C:\Windows")) / "System32"
    env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1",
               PATH=os.pathsep.join((str(python.parent), str(system) if os.name == "nt" else os.defpath)))
    command = [str(python), "-B", "-s", "-c",
               "from audit.pod_local_profile import _pin_worker; _pin_worker()",
               str(wd), str(workspace.ram)]
    try:
        result = subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Не удалось проверить Python сервера") from exc
    if result.returncode or not re.fullmatch(rb"[0-9a-f]{64}\r?\n", result.stdout):
        raise ValueError("Не удалось получить pin V2. Проверьте зависимости Python сервера "
                         "без user-site и PYTHONPATH")
    return result.stdout.strip().decode("ascii")


def _sources(wd):
    files = {}
    for name in standalone._WD_FILES:
        try:
            files[name] = standalone._source(wd, wd / name)
        except FileNotFoundError:
            if name in ("config.json", "model.safetensors", "selected_tags.csv"):
                raise
    return files


def build(wd, yolo):
    # Keep the venv launcher even if it is a symlink to the base Python.
    python = Path(sys.executable).absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("Недоступен Python сервера")
    wd = standalone._directory(wd.absolute())
    yolo = standalone._directory(yolo.absolute())
    before = _sources(wd)
    weights = wd / "model.safetensors"
    labels = wd / "selected_tags.csv"
    workspace = cpu_vit_workspace(validate_fp32_safetensors(weights))
    vocabulary = file_digest(labels)
    profile = validate_profile(dict(
        schema_version=1, name="Full ViT CPU", detectors=[],
        tagger=dict(model="vit", weights_sha256=file_digest(weights), labels_sha256=vocabulary),
        full=dict(gen_threshold=0.35, char_threshold=0.85)))
    _check_profiles([profile], {"vit": wd}, {},
                    SimpleNamespace(vocabulary_sha256=vocabulary), vocabulary)
    pin = _server_pin(python, wd, workspace)
    if before != _sources(wd):
        raise ValueError("Файлы ViT изменились при проверке")
    cpu = dict(versions_sha256=pin, workspace=asdict(workspace))
    local = dict(python=str(python), wd_models=str(wd), yolo_models=str(yolo), devices=dict(cpu=cpu))
    row = dict(id="full-vit", profile=profile, vocabulary=str(labels), local=local, remote=None)
    return dict(schema="tag-execution-v1", profiles=[row])


def _write(path, text):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    # The name can be replaced even between an identity check and unlink.
    # Leave failed writes for operator inspection, never remove by pathname.
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text + "\n")


def save(directory, text, operator):
    directory = directory.absolute()
    standalone._directory(directory.parent)
    if os.path.lexists(directory):
        standalone._directory(directory)
    config = directory / "tag-execution.json"
    key = directory / "tag-operator.sha256"
    if os.path.lexists(config):
        raise FileExistsError(str(config))
    if operator:
        if os.path.lexists(key) or os.path.lexists(directory / "optimizer-access.json"):
            raise FileExistsError("Авторизация оператора уже настроена")
        from manager.optimizer_api import _token_digest

        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            digest = _token_digest(getpass.getpass("Ключ оператора: "))
        if not digest:
            raise ValueError("Ключ: 32–128 символов A–Z, a–z, 0–9, _ или -")
    directory.mkdir(mode=0o700, exist_ok=True)
    standalone._directory(directory)
    try:
        if operator:
            _write(key, digest)
        _write(config, text)
    except OSError as exc:
        raise OSError(f"Запись прервана: {exc}. Проверьте оставшиеся файлы в {directory}") from exc
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--wd-models", type=Path, default=MODELS / "taggers" / "wd-vit-tagger-v3")
    parser.add_argument("--yolo-models", type=Path, default=MODELS / "yolo")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Вывести JSON (по умолчанию)")
    mode.add_argument("--save", type=Path, metavar="DATA", help="Каталог данных Manager")
    parser.add_argument("--operator-key", action="store_true", help="Запросить ключ через getpass")
    args = parser.parse_args(argv)
    if args.operator_key and not args.save:
        parser.error("--operator-key требует --save")
    try:
        text = json.dumps(build(args.wd_models, args.yolo_models), ensure_ascii=False, indent=2)
        print(save(args.save, text, args.operator_key) if args.save else text)
    except ImportError as exc:
        parser.error(f"Несовместимое окружение Python: {exc}")
    except (OSError, ValueError, EOFError, getpass.GetPassWarning) as exc:
        parser.error(str(exc) or "Не удалось прочитать ключ")


if __name__ == "__main__":
    main()
