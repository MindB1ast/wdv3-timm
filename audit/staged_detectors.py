"""Reproducible detector-branch route for the staged tagging pilot (task 3.2).

The pilot runs the EXISTING graph ``examples/comfyui_wdv3_pipeline_yolo.json``
unchanged (it is published verbatim as ``Workflows -> WDV3 Tests -> Pipeline
Yolo``). The graph ends in the Results Viewer node, so the result is read from
the running graph itself through the ComfyUI history API (the viewer's
``wdv3_results`` UI payload carries the full per-image results JSON) and every
run is converted into the standard ``.package`` snapshot, which the isolated
Dataset Manager imports through its stock ``POST /api/import/{image}`` route.

Runtime parameters are overridden only in memory, pinned by the pilot method
revision:

* WD model ``animetimm/convnextv2_huge.dbv4-full``, device ``cpu``,
  ``download_missing=false`` (local files only, no network, no keys);
* thresholds general ``0.35`` / character ``0.75``;
* persistent evidence cache ``off`` — the graph feeds a LoadImage tensor, and
  cached_evidence refuses a persistent cache for IMAGE input without
  ``cache_dataset_root``;
* YOLO sources: the locally installed person/face weights, cpu, no downloads.

``check`` performs every offline verification plus an optional live schema
check against a private backend started with
``--disable-all-custom-nodes --whitelist-custom-nodes wdv3-timm`` on a free
port with isolated input/temp/output directories. It never queues a prompt.
``run`` executes the measurement: one graph run per (frame, detector), a
``.package`` per run, one stock import per package, a machine-readable report.
Any unavailable route piece stops the run with a diagnosis; regions are never
substituted by hand.

The isolated Manager of the pilot serves root 1 =
``C:/Users/annak/Downloads/WDV3-Danbooru-959816/Blind`` at
``http://127.0.0.1:18769``, so the pilot frames are addressed by their
root-relative names ``01.png``…``04.png`` and every package carries the same
``dataset_relative_path``. Before any stage the script re-checks frame names
and sha256 against the journal fixation task ``staged-blind-frames``.

``run`` is resumable by repeating the same command: already imported runs are
re-verified against the Manager version (snapshot_id + region count) and
skipped; a run interrupted after its measurement is finished from the saved
detail without re-queueing the graph; a run interrupted before its result is
an UNKNOWN outcome — automatic resubmission is forbidden and requires the
explicit ``--rerun-unknown`` operator decision. A previous report from a
different route configuration is never resumed.
"""

import argparse
import base64
import contextlib
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GRAPH_PATH = ROOT / "examples" / "comfyui_wdv3_pipeline_yolo.json"
HUGE = "animetimm/convnextv2_huge.dbv4-full"
GENERAL_THRESHOLD = 0.35
CHARACTER_THRESHOLD = 0.75
CACHE_MODE = "off"
DEVICE = "cpu"
PILOT_FRAMES = ("01.png", "02.png", "03.png", "04.png")
DETECTORS = {
    "person": {
        "model": "person_yolov8m-seg.pt",
        "source_name": "person",
        "classes": "0",
        "confidence": 0.35,
    },
    "face": {
        "model": "face_yolov9c.pt",
        "source_name": "face",
        "classes": "0",
        "confidence": 0.35,
    },
}
UPLOAD_SUBFOLDER = "wdv3-staged-pilot"
DEFAULT_COMFY = Path(os.environ.get("LOCALAPPDATA", "")).joinpath(
    "Comfy-Desktop", "ComfyUI-Installs", "ComfyUI (1)", "ComfyUI",
)
DEFAULT_DATASET = (
    Path.home() / "Downloads" / "WDV3-Danbooru-959816" / "Blind"
)
DEFAULT_MANAGER = "http://127.0.0.1:18769"
# Stable journal task that fixed the four Blind frames by name and sha256
# before any pilot stage (task 2.2 of add-staged-tagging-pilot).
FIXATION_TASK = "staged-blind-frames"
REPORT_NAME = "staged-detectors.json"
# Both imports of one frame form its detector branch; a single parent version
# is chosen by region count, ties resolved by --detectors order.
BASE_RULE = (
    "детекторная ветка кадра = оба импорта (person и face); единый parent "
    "для propose_regions/propose_caption — версия прогона с наибольшим числом "
    "регионов, при равенстве — первый детектор из --detectors; регионы и "
    "локальные теги второго прогона доступны по его версии через inspect_frame"
)

# Widget order of each node class, as defined by the installed extension code.
WIDGETS = {
    "LoadImage": ["image", "upload"],
    "WDV3ModelLoader": [
        "model", "device", "download_missing", "local_model_path", "repo_id",
    ],
    "WDV3Options": [
        "general_threshold", "character_threshold", "image_batch_size",
        "region_batch_size", "replace_underscores", "escape_parentheses",
        "remove_tags", "prefix_tags", "suffix_tags", "remove_tags_regex",
        "tag_separator", "sam_batch_size", "cache_mode", "cache_dataset_root",
        "cache_refresh", "low_memory_mode",
    ],
    "WDV3Tagger": [],
    "WDV3Preview": ["preview_limit"],
    "WDV3RegionRules": [
        "general_threshold", "character_threshold", "remove_from_full",
        "remove_from_regions", "add_to_regions", "require_full_confirmation",
        "only_from_source", "allowed_tags", "full_image_only_tags",
        "remove_tags_from_full_regex", "remove_tags_from_region_regex",
        "exclude_from_region_regex", "only_from_source_regex",
        "allowed_tags_regex", "full_image_only_tags_regex",
        "child_tag_route", "tag_enabled",
    ],
    "WDV3YOLODetector": [
        "model", "source_name", "confidence", "classes", "custom_model_path",
        "device", "download_missing",
    ],
}
# Connection-typed inputs that the saved graph may wire for each class.
LINK_INPUTS = {
    "WDV3Tagger": (
        "images", "wd_model", "detectors", "sam_regions", "options",
        "sam_model", "sources",
    ),
    "WDV3Preview": ("results_json", "images", "sam_regions"),
    "WDV3RegionRules": (
        "child_detectors", "child_sam_model", "child_sources",
        "local_operations", "aggregate_operations",
    ),
    "WDV3YOLODetector": ("rules", "previous_detectors"),
}
# Widget slots kept for positional mapping of the saved graph but absent from
# the live node schema (frontend upload control); they must not enter the prompt.
UI_ONLY_INPUTS = {"LoadImage": {"upload"}}
# Pinned runtime values that must remain live combo choices on the backend.
REQUIRED_CHOICES = {
    ("WDV3ModelLoader", "device"): ["cpu"],
    ("WDV3Options", "cache_mode"): [CACHE_MODE],
    ("WDV3YOLODetector", "device"): ["cpu"],
    ("WDV3YOLODetector", "model"): sorted(
        config["model"] for config in DETECTORS.values()
    ),
}


class RouteError(RuntimeError):
    """The detector route is unavailable; stop with this diagnosis."""

    def __init__(self, reason, details=None):
        super().__init__(reason)
        self.reason = reason
        self.details = details if details is not None else []

    def report(self):
        return {"reason": self.reason, "details": self.details}


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_graph(path):
    try:
        graph = json.loads(Path(path).read_text(encoding="utf8"))
    except (OSError, ValueError) as error:
        raise RouteError("Граф недоступен или повреждён", [str(path), str(error)])
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        raise RouteError("Файл не является UI-графом ComfyUI", [str(path)])
    return graph


def widgets_for(node):
    """Map the saved widgets_values onto current widget names."""
    cls = node["type"]
    names = WIDGETS.get(cls)
    if names is None:
        raise RouteError(
            "Граф содержит ноду вне маршрута пилота",
            [f"{cls} (id {node['id']})"],
        )
    values = node.get("widgets_values", [])
    if len(values) != len(names):
        raise RouteError(
            f"Схема ноды {cls} не совпадает с текущим расширением",
            [f"в графе {len(values)} значений виджетов, ожидается {len(names)}",
             "перезапустите проверку схем с работающим ComfyUI"],
        )
    return dict(zip(names, values))


def link_inputs(graph):
    """Resolve UI links into API-prompt input references."""
    links = {row[0]: row for row in graph["links"] if isinstance(row, list) and len(row) >= 5}
    wired = {}
    for node in graph["nodes"]:
        wired[node["id"]] = {}
        for entry in node.get("inputs", []):
            link_id = entry.get("link")
            if link_id is None:
                continue
            row = links.get(link_id)
            if row is None or row[3] != node["id"]:
                raise RouteError("Граф содержит битую связь", [str(entry)])
            wired[node["id"]][entry["name"]] = [str(row[1]), row[2]]
    return wired


def graph_prompt(graph, image_name, detector_key):
    """Convert the saved UI graph into an API prompt with in-memory overrides."""
    config = DETECTORS.get(detector_key)
    if config is None:
        raise RouteError(
            "Неизвестный детектор маршрута",
            [f"{detector_key}; доступные: {', '.join(DETECTORS)}"],
        )
    wired = link_inputs(graph)
    prompt, by_class = {}, {}
    for node in graph["nodes"]:
        widgets = widgets_for(node)
        overlap = set(widgets) & set(wired[node["id"]])
        if overlap:
            raise RouteError(
                "Имена виджетов и входов совпали", [node["type"], *sorted(overlap)]
            )
        prompt[str(node["id"])] = {
            "class_type": node["type"],
            "inputs": {**widgets, **wired[node["id"]]},
        }
        by_class.setdefault(node["type"], []).append(node["id"])
    unknown = sorted(set(by_class) - set(WIDGETS))
    if unknown:
        raise RouteError("Граф содержит посторонние ноды", unknown)
    for cls, dropped in UI_ONLY_INPUTS.items():
        for node_id in by_class.get(cls, []):
            for name in dropped:
                prompt[str(node_id)]["inputs"].pop(name, None)
    for cls in WIDGETS:
        found = by_class.get(cls, [])
        if len(found) != 1:
            raise RouteError(
                f"Граф должен содержать ровно одну ноду {cls}",
                [f"найдено {len(found)}"],
            )
    single = {cls: ids[0] for cls, ids in by_class.items()}
    # Pilot runtime parameters, in memory only; the graph file stays untouched.
    prompt[str(single["LoadImage"])]["inputs"]["image"] = image_name
    prompt[str(single["WDV3ModelLoader"])]["inputs"].update(
        repo_id=HUGE, device=DEVICE, download_missing=False
    )
    prompt[str(single["WDV3Options"])]["inputs"].update(
        general_threshold=GENERAL_THRESHOLD,
        character_threshold=CHARACTER_THRESHOLD,
        cache_mode=CACHE_MODE,
    )
    prompt[str(single["WDV3YOLODetector"])]["inputs"].update(
        model=config["model"], source_name=config["source_name"],
        confidence=config["confidence"], classes=config["classes"],
        device=DEVICE, download_missing=False,
    )
    return prompt, single


def structure_checks(graph):
    """Fail early when the saved graph no longer matches the pilot route."""
    checks, wired, by_class = [], link_inputs(graph), {}
    for node in graph["nodes"]:
        by_class.setdefault(node["type"], []).append(node["id"])
    tagger, preview = by_class["WDV3Tagger"][0], by_class["WDV3Preview"][0]
    yolo, loader = by_class["WDV3YOLODetector"][0], by_class["WDV3ModelLoader"][0]
    options, load_image = by_class["WDV3Options"][0], by_class["LoadImage"][0]
    rules = by_class["WDV3RegionRules"][0]
    expectations = {
        "теггер получает изображение из LoadImage": (
            wired[tagger].get("images") == [str(load_image), 0]),
        "теггер получает модель из Load Tagger Model": (
            wired[tagger].get("wd_model") == [str(loader), 0]),
        "теггер получает настройки из Tagging Settings": (
            wired[tagger].get("options") == [str(options), 0]),
        "теггер получает детекторы из YOLO Detector": (
            wired[tagger].get("detectors") == [str(yolo), 0]),
        "YOLO Detector получает правила из Region Tag Rules": (
            wired[yolo].get("rules") == [str(rules), 0]),
        "просмотрщик получает results_json из теггера": (
            wired[preview].get("results_json") == [str(tagger), 1]),
        "просмотрщик получает исходное изображение": (
            wired[preview].get("images") == [str(load_image), 0]),
        "в графе нет SAM-ветки": (
            not {"sam_model", "sources", "sam_regions"} & set(wired[tagger])),
    }
    for name, ok in expectations.items():
        checks.append({"name": name, "ok": bool(ok),
                       "detail": "" if ok else "связи графа не совпадают с маршрутом"})
    return checks


def model_directories(comfy):
    """Mirror the extension's own WD model resolution, including preprocess.json."""
    from Scripts.tagger_catalog import model_path

    extension = comfy / "custom_nodes" / "wdv3-timm"
    return [
        model_path(extension / "models" / "taggers", HUGE),
        model_path(comfy / "models" / "wdv3" / "taggers", HUGE),
    ]


def huge_kit_check(comfy):
    required = ("config.json", "selected_tags.csv", "preprocess.json")
    for directory in model_directories(comfy):
        missing = [name for name in required if not (directory / name).is_file()]
        weights = [
            name for name in ("model.safetensors", "pytorch_model.bin")
            if (directory / name).is_file()
        ]
        if not missing and weights:
            return {
                "name": "локальный комплект huge",
                "ok": True,
                "detail": str(directory / weights[0]),
                "directory": str(directory),
                "weights_sha256": None,
            }
        if missing or weights:
            return {
                "name": "локальный комплект huge",
                "ok": False,
                "detail": "неполный комплект: " + ", ".join(
                    missing or ["нет model.safetensors/pytorch_model.bin"]
                ) + f" ({directory})",
            }
    return {
        "name": "локальный комплект huge",
        "ok": False,
        "detail": "комплект huge не найден в установке ComfyUI",
    }


def yolo_directories(comfy):
    extension = comfy / "custom_nodes" / "wdv3-timm"
    return [
        comfy / "models" / "wdv3" / "yolo",
        extension / "models" / "yolo",
        comfy / "models" / "ultralytics" / "bbox",
        comfy / "models" / "ultralytics" / "segm",
    ]


def yolo_check(comfy, detector_key):
    config = DETECTORS[detector_key]
    found = [
        directory / config["model"]
        for directory in yolo_directories(comfy)
        if (directory / config["model"]).is_file()
    ]
    return {
        "name": f"веса детектора {detector_key}",
        "ok": bool(found),
        "detail": str(found[0]) if found else (
            f"{config['model']} не найден в установке ComfyUI; "
            "маршрут не подменяет детекторы вручную"
        ),
    }


def frame_paths(dataset, frames):
    return [(Path(f).as_posix(), dataset / Path(f)) for f in frames]


def resolve_sources(args, manager=None):
    """Frame source files. The Manager root is authoritative; --dataset is a
    cross-check, because dataset_relative_path must equal the Manager row path."""
    base = Path(args.dataset)
    if manager is not None:
        base = Path(manager.root_check(args.root)["path"])
    return frame_paths(base, args.frames), base


def frame_checks(sources):
    checks = []
    for relative, path in sources:
        name = f"кадр {relative}"
        if not path.is_file():
            checks.append({"name": name, "ok": False,
                           "detail": f"нет файла {path}"})
            continue
        with Image.open(path) as image:
            try:
                orientation = image.getexif().get(274, 1)
            except (SyntaxError, ValueError):
                orientation = 1
            size = list(image.size[::-1] if orientation in (5, 6, 7, 8) else image.size)
        checks.append({
            "name": name, "ok": True,
            "detail": f"{size[0]}x{size[1]}, sha256 {sha256_file(path)}",
            "size": size, "sha256": sha256_file(path),
        })
    return checks


def parse_fixation(items, frames):
    """Extract name->sha256 pairs recorded by the fixation journal task."""
    fixed = {}
    for item in items:
        for row in item.get("evidence", []):
            name, separator, digest = row.partition(":")
            if separator and name in frames and name not in fixed:
                fixed[name] = digest.strip().lower()
    return fixed


def fixation_check(manager, frames, digests):
    name = f"фиксация кадров {FIXATION_TASK}"
    try:
        listing = manager.request(
            "GET", "/attempts", params={"task": FIXATION_TASK, "page": 1}
        ).json()
    except RouteError as error:
        return {"name": name, "ok": False,
                "detail": "журнал недоступен: " + error.report()["reason"]}
    fixed = parse_fixation(listing["items"], set(frames))
    missing = [frame for frame in frames if frame not in fixed]
    if not listing["items"] or missing:
        return {
            "name": name, "ok": False,
            "detail": "в журнале нет sha256 для " + ", ".join(missing or frames),
        }
    mismatches = [
        f"{frame}: файл {digests[frame]} против журнала {fixed[frame]}"
        for frame in frames if fixed[frame] != digests.get(frame, "")
    ]
    return {
        "name": name, "ok": not mismatches,
        "detail": "; ".join(mismatches) or (
            f"имена и sha256 всех {len(frames)} кадров совпали с журналом"
        ),
    }


class Manager:
    """Stock Manager HTTP client: resolve frames, import packages."""

    def __init__(self, base):
        self.base = str(base).rstrip("/")
        self.origin = self.base.split("/api", 1)[0]
        self.session = requests.Session()
        self.session.headers.update({"Origin": self.origin})
        self.session.trust_env = False

    def request(self, method, path, **kwargs):
        try:
            response = self.session.request(
                method, f"{self.base}/api{path}", timeout=60, **kwargs
            )
        except requests.RequestException as error:
            raise RouteError(
                "Менеджер недоступен", [self.base, str(error)]
            )
        if not response.ok:
            raise RouteError(
                "Менеджер отклонил запрос",
                [f"{method} {path}", response.text[:400]],
            )
        return response

    def roots(self):
        return self.request("GET", "/roots").json()["roots"]

    def root_check(self, root):
        rows = [r for r in self.roots() if r["id"] == root]
        if not rows:
            known = ", ".join(f"{r['id']}={r['path']}" for r in self.roots())
            raise RouteError(
                "Корень изолированного Manager не найден",
                [f"root={root}", f"доступные: {known or 'нет'}"],
            )
        return rows[0]

    def image_by_path(self, root, relative):
        listing = self.request(
            "GET", "/images", params={"root": root, "folder": relative, "page": 1}
        ).json()
        matches = [row for row in listing["items"] if row["path"] == relative]
        if len(matches) != 1:
            raise RouteError(
                "Кадр не зарегистрирован в Manager однозначно",
                [f"{relative}: найдено {len(matches)} из {listing['count']}"],
            )
        return matches[0]

    def import_package(self, image, package_dir):
        ids = self.request(
            "POST", f"/import/{image}", params={"path": str(package_dir)}
        ).json()
        if not isinstance(ids, list) or len(ids) != 1:
            raise RouteError(
                "Штатный импорт вернул неожиданный результат", [str(ids)]
            )
        return ids[0]

    def version(self, image, version_id):
        return self.request(
            "GET", f"/version/{image}", params={"id": version_id}
        ).json()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def log_tail(path, limit=2500):
    try:
        return Path(path).read_text(encoding="utf8", errors="replace")[-limit:]
    except OSError:
        return ""


def stop_process(process):
    try:
        import psutil

        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in children:
            child.terminate()
        psutil.wait_procs(children, timeout=5)
    except (ImportError, Exception):
        pass
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextlib.contextmanager
def launched_backend(comfy, work, timeout=240):
    """Private CPU backend of the real install; isolated input/temp/output."""
    python = comfy / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise RouteError(
            "Не найден Python установки ComfyUI", [str(python), str(comfy)]
        )
    scratch = work / "server"
    for name in ("input", "temp", "output", "ultralytics", "mpl"):
        (scratch / name).mkdir(parents=True, exist_ok=True)
    port = free_port()
    command = [
        str(python), "-u", str(comfy / "main.py"), "--cpu",
        "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch",
        "--offline", "--disable-all-custom-nodes",
        "--whitelist-custom-nodes", "wdv3-timm",
        "--input-directory", str(scratch / "input"),
        "--temp-directory", str(scratch / "temp"),
        "--output-directory", str(scratch / "output"),
    ]
    env = {
        **os.environ, "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "YOLO_CONFIG_DIR": str(scratch / "ultralytics"),
        "MPLCONFIGDIR": str(scratch / "mpl"),
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
    }
    log_path = scratch / "comfy.log"
    with log_path.open("w", encoding="utf8", errors="replace") as log:
        process = subprocess.Popen(
            command, cwd=comfy, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + timeout
        while True:
            if process.poll() is not None:
                raise RouteError(
                    "Backend ComfyUI завершился при старте",
                    [f"exit {process.returncode}", log_tail(log_path)],
                )
            try:
                requests.get(f"{url}/object_info", timeout=5).raise_for_status()
                break
            except requests.RequestException:
                pass
            if time.monotonic() > deadline:
                raise RouteError(
                    "Backend ComfyUI не отвечает",
                    [f"превышено {timeout:.0f} с", log_tail(log_path)],
                )
            time.sleep(1)
        yield url, command
    finally:
        stop_process(process)


def schema_checks(url):
    """Compare live node schemas with the widget mapping used by the route."""
    try:
        catalog = requests.get(f"{url}/object_info", timeout=60).json()
        stats = requests.get(f"{url}/system_stats", timeout=60).json()
    except requests.RequestException as error:
        raise RouteError("Схемы нод недоступны", [url, str(error)])
    checks = []
    for cls, expected in WIDGETS.items():
        info = catalog.get(cls)
        if info is None:
            checks.append({"name": f"нода {cls}", "ok": False,
                           "detail": "нода не зарегистрирована в ComfyUI"})
            continue
        live = [
            name
            for group in ("required", "optional")
            for name in info.get("input", {}).get(group, {})
        ]
        expected_live = [
            name for name in expected
            if name not in UI_ONLY_INPUTS.get(cls, ())
        ]
        actual = [name for name in live if name in set(expected_live)]
        ok = actual == expected_live
        missing_links = [
            name for name in LINK_INPUTS.get(cls, ()) if name not in live
        ]
        if missing_links:
            ok = False
        detail = "" if ok else (
            f"виджеты: {actual or 'нет'} вместо {expected_live}; "
            f"нет входов {missing_links}" if missing_links else
            f"виджеты: {actual or 'нет'} вместо {expected_live}"
        )
        checks.append({
            "name": f"схема ноды {cls}", "ok": ok, "detail": detail,
            "extra_inputs": [n for n in live if n not in expected
                             and n not in LINK_INPUTS.get(cls, ())],
        })
    devices = stats.get("devices", [])
    cpu_only = all("cuda" not in str(device).lower() for device in devices)
    checks.append({
        "name": "окружение CPU", "ok": cpu_only,
        "detail": "; ".join(str(d.get("name", d)) for d in devices) or "нет устройств",
        "versions": stats.get("versions") or {},
    })
    unsupported = []
    for (cls, widget), wanted in REQUIRED_CHOICES.items():
        info = catalog.get(cls, {})
        values = None
        for group in ("required", "optional"):
            spec = info.get("input", {}).get(group, {}).get(widget)
            if not spec or not isinstance(spec, (list, tuple)):
                continue
            if isinstance(spec[0], list):
                values = spec[0]
            elif len(spec) > 1 and isinstance(spec[1], dict):
                options = spec[1].get("options")
                if isinstance(options, list):
                    values = options
            break
        if values is None:
            unsupported.append(f"{cls}.{widget}: не является списком выбора")
            continue
        for value in wanted:
            if value not in values:
                unsupported.append(f"{cls}.{widget}: нет значения {value!r}")
    checks.append({
        "name": "значения параметров пилота", "ok": not unsupported,
        "detail": "; ".join(unsupported) or "все закреплённые значения доступны",
    })
    return checks


def offline_checks(args):
    checks = []
    graph = load_graph(args.graph)
    checks.append({
        "name": "граф маршрута",
        "ok": True,
        "detail": str(Path(args.graph).resolve()),
        "sha256": sha256_file(args.graph),
    })
    checks.extend(structure_checks(graph))
    try:
        graph_prompt(graph, "probe.png", "person")
        checks.append({"name": "сборка API-промпта", "ok": True,
                       "detail": "параметры пилота применены в памяти"})
    except RouteError as error:
        checks.append({"name": "сборка API-промпта", "ok": False,
                       "detail": error.report()["reason"]})
    kit = huge_kit_check(args.comfy)
    if kit["ok"]:
        directory = Path(kit["directory"])
        weights = (
            "model.safetensors"
            if (directory / "model.safetensors").is_file()
            else "pytorch_model.bin"
        )
        kit["weights_sha256"] = sha256_file(directory / weights)
    checks.append(kit)
    for detector in args.detectors:
        checks.append(yolo_check(args.comfy, detector))
    manager = Manager(args.manager) if args.manager else None
    try:
        sources, base = resolve_sources(args, manager)
    except RouteError as error:
        sources, base = frame_paths(Path(args.dataset), args.frames), Path(args.dataset)
        checks.append({"name": "Manager", "ok": False,
                       "detail": error.report()["reason"],
                       "details": error.report()["details"]})
    checks.extend(frame_checks(sources))
    digests = {
        relative: sha256_file(path)
        for relative, path in sources if path.is_file()
    }
    if manager is not None:
        try:
            root = manager.root_check(args.root)
            dataset = Path(args.dataset).resolve()
            same = Path(root["path"]).resolve() == dataset
            checks.append({
                "name": "корень Manager", "ok": same,
                "detail": f"root={root['id']} {root['path']}"
                + ("" if same else f" не совпадает с --dataset {dataset}"),
            })
            for relative, _ in sources:
                row = manager.image_by_path(args.root, relative)
                checks.append({"name": f"кадр {relative} в Manager", "ok": True,
                               "detail": f"image {row['id']}"})
            checks.append(fixation_check(manager, args.frames, digests))
        except RouteError as error:
            checks.append({"name": "Manager", "ok": False,
                           "detail": error.report()["reason"],
                           "details": error.report()["details"]})
    return checks


def command_check(args):
    work = Path(args.work) if args.work else (
        Path(tempfile.gettempdir()) / "opencode" / "wdv3-staged-detectors"
    )
    work.mkdir(parents=True, exist_ok=True)
    checks = offline_checks(args)
    if args.launch or args.url:
        context = (
            contextlib.nullcontext((str(args.url), None))
            if args.url else launched_backend(args.comfy, work)
        )
        with context as (url, command):
            if command:
                checks.append({"name": "приватный backend", "ok": True,
                               "detail": " ".join(command)})
            try:
                checks.extend(schema_checks(url))
            except RouteError as error:
                checks.append({"name": "проверка схем", "ok": False,
                               "detail": error.report()["reason"],
                               "details": error.report()["details"]})
    report = {
        "status": "ok" if all(check["ok"] for check in checks) else "failed",
        "checks": checks,
    }
    (work / "check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "ok" else 1


def frame_png_base64(path):
    """EXIF-oriented RGB PNG of the source frame, base64 for the package."""
    with Image.open(path) as original:
        picture = ImageOps.exif_transpose(original)
    try:
        rgb = picture.convert("RGB")
    finally:
        picture.close()
    try:
        buffer = BytesIO()
        rgb.save(buffer, format="PNG")
    finally:
        rgb.close()
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_package(detail, source, relative, out_dir):
    """Turn one run's public results JSON into the standard import package."""
    from Scripts.result_files import export_package
    from Scripts.result_package import ResultPackage

    frame = json.loads(json.dumps(detail))
    frame["image_png"] = frame_png_base64(source)
    frame["dataset_relative_path"] = Path(relative).as_posix()
    package = ResultPackage.from_results([frame])
    image = package.data()["images"][0]
    manifest = export_package(package, out_dir, mode="skip")
    return image, Path(manifest).parent


def upload_frame(session, url, source):
    name = Path(source).name
    with source.open("rb") as stream:
        response = session.post(
            f"{url}/upload/image",
            files={"image": (name, stream)},
            data={"subfolder": UPLOAD_SUBFOLDER, "overwrite": "true"},
            timeout=120,
        )
    if not response.ok:
        raise RouteError("ComfyUI не принял кадр", [
            f"upload {name}", response.text[:400],
        ])
    uploaded = response.json()
    return f"{uploaded.get('subfolder', '')}/{uploaded['name']}"


def wait_history(session, url, prompt_id, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            history = session.get(f"{url}/history/{prompt_id}", timeout=30).json()
        except requests.RequestException as error:
            raise RouteError("История ComfyUI недоступна", [str(error)])
        entry = history.get(prompt_id)
        if entry is not None:
            status = entry["status"]
            if status.get("status_str") != "success" or not status.get("completed"):
                errors = [
                    {
                        "node": (message[1] or {}).get("node_id"),
                        "error": (message[1] or {}).get("exception_message"),
                    }
                    for message in status.get("messages", [])
                    if message[0] == "execution_error"
                ]
                raise RouteError(
                    "ComfyUI не выполнил граф; детекторная ветка остановлена",
                    errors or [json.dumps(status)[:400]],
                )
            return entry
        if time.monotonic() > deadline:
            raise RouteError(
                "Превышено время выполнения графа",
                [f"{timeout:.0f} с; увеличьте --timeout после замера задачи 1.2"],
            )
        time.sleep(2)


def extract_detail(entry, preview_id, detector, source, relative, size):
    outputs = entry.get("outputs", {})
    node = outputs.get(str(preview_id)) or outputs.get(preview_id)
    results = (node or {}).get("wdv3_results") or []
    if not results:
        raise RouteError(
            "Запущенный граф не вернул результаты Results Viewer",
            [f"output node {preview_id}", "нет wdv3_results в истории"],
        )
    detail = results[0]["detail"]
    if detail.get("model", {}).get("model_id") != HUGE:
        raise RouteError(
            "Граф выполнился другой моделью WD",
            [str(detail.get("model", {}).get("model_id")), HUGE],
        )
    if list(detail.get("image_size", [])) != list(size):
        raise RouteError(
            "Размер результата не совпадает с кадром",
            [f"результат {detail.get('image_size')}", f"кадр {size}"],
        )
    options = detail.get("settings", {}).get("options", {})
    if options.get("general_threshold") != GENERAL_THRESHOLD or (
        options.get("character_threshold") != CHARACTER_THRESHOLD
    ):
        raise RouteError(
            "Пороги результата не совпадают с ревизией методики",
            [json.dumps({k: options.get(k) for k in (
                "general_threshold", "character_threshold")})],
        )
    rows = detail.get("detectors", {}).get(detector["source_name"])
    if rows is None:
        raise RouteError(
            "Результат не содержит источник детектора",
            [detector["source_name"], ", ".join(detail.get("detectors", {})) or "нет источников"],
        )
    return detail, rows


def submit_prompt(session, url, graph, image_name, detector_key):
    prompt, _ = graph_prompt(graph, image_name, detector_key)
    try:
        response = session.post(f"{url}/prompt", json={"prompt": prompt}, timeout=30)
    except requests.RequestException as error:
        raise RouteError("ComfyUI не принял промпт", [str(error)])
    if not response.ok:
        raise RouteError(
            "ComfyUI отклонил граф до выполнения",
            [response.text[:600]],
        )
    submitted = response.json()
    if submitted.get("node_errors"):
        raise RouteError(
            "ComfyUI отклонил ноды графа; маршрут недоступен",
            [json.dumps(submitted["node_errors"], ensure_ascii=False)[:600]],
        )
    return submitted["prompt_id"]


def route_signature(args):
    """Identity of the measurement; a resumed report must carry the same one."""
    return {
        "graph_sha256": sha256_file(args.graph),
        "model_repo_id": HUGE,
        "thresholds": {"general": GENERAL_THRESHOLD,
                       "character": CHARACTER_THRESHOLD},
        "cache_mode": CACHE_MODE,
        "detectors": {key: DETECTORS[key] for key in args.detectors},
        "manager": args.manager,
        "root": args.root,
        "frames": list(args.frames),
    }


def load_previous(work):
    path = work / REPORT_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None


def verify_import(manager, image_id, run):
    """Re-check a recorded import against the live Manager version."""
    try:
        state = manager.version(image_id, run["manager_version"])
    except RouteError as error:
        return False, error.report()["reason"]
    record = state.get("record", {})
    if record.get("snapshot_id") != run.get("snapshot_id"):
        return False, (
            f"snapshot_id версии {run['manager_version']} не совпал: "
            f"{record.get('snapshot_id')}"
        )
    if len(state.get("regions", {})) != run.get("regions_in_version"):
        return False, "число регионов версии изменилось"
    return True, ""


def resume_plan(previous, signature, sources, detectors, work, manager, rows,
                rerun_unknown):
    """Per (frame, detector): skip a verified import, finish one from its saved
    detail, run a never-submitted pair, or forbid an undetermined outcome."""
    plan, notes = {}, []
    if previous is None:
        for relative, _ in sources:
            for detector in detectors:
                plan[(relative, detector)] = {"action": "run"}
        return plan, notes
    if previous.get("route_signature") != signature:
        raise RouteError(
            "Отчёт предыдущего прогона принадлежит другой конфигурации "
            "маршрута; продолжение запрещено",
            ["укажите новый --work или удалите " + REPORT_NAME],
        )
    recorded = {}
    for entry in previous.get("frames", []):
        for run in entry.get("runs", []):
            recorded.setdefault(entry["frame"], {})[run["detector"]] = run
    for relative, _ in sources:
        for detector in detectors:
            run = recorded.get(relative, {}).get(detector)
            if run is None:
                plan[(relative, detector)] = {"action": "run"}
                continue
            state = run.get("state")
            if state == "imported":
                ok, reason = verify_import(manager, rows[relative]["id"], run)
                if not ok:
                    raise RouteError(
                        "Записанный импорт не прошёл сверку с Manager; "
                        "продолжение без решения оператора запрещено",
                        [f"{relative}/{detector}", reason],
                    )
                plan[(relative, detector)] = {"action": "skip", "run": run}
                notes.append(f"{relative}/{detector}: импорт сверен, пропуск")
            elif state == "measured" and run.get("detail") and (
                work / run["detail"]
            ).is_file():
                plan[(relative, detector)] = {"action": "finish", "run": run}
                notes.append(
                    f"{relative}/{detector}: импорт досылается из сохранённого "
                    "detail без повторной отправки графа"
                )
            else:
                plan[(relative, detector)] = {
                    "action": "run" if rerun_unknown else "forbidden",
                    "run": run,
                    "reason": (
                        "исход отправки не определён (прервано до результата)"
                        if state != "measured" else
                        "detail завершённого прогона не найден"
                    ),
                }
    return plan, notes


def import_and_verify(manager, image_id, detail, source, relative, packages):
    """Package one measured run and import it through the stock route."""
    image_record, package_path = build_package(detail, source, relative, packages)
    version_id = manager.import_package(image_id, package_path)
    state = manager.version(image_id, version_id)
    return image_record, package_path, version_id, state


def detector_branch(runs, order):
    """Contract for choosing both per-frame imports of the detector branch."""
    versions = {run["detector"]: run["manager_version"] for run in runs
                if run.get("state") == "imported"}
    if not versions:
        return None
    candidates = [key for key in order if key in versions]
    best = max(
        candidates,
        key=lambda key: (
            next(run.get("regions", 0) for run in runs
                 if run["detector"] == key),
            -order.index(key),
        ),
    )
    return {
        "versions": versions,
        "base": versions[best],
        "base_detector": best,
        "no_detections": {
            run["detector"]: run.get("no_detections") for run in runs
        },
        "base_rule": BASE_RULE,
    }


def command_run(args):
    if args.url and args.launch:
        raise SystemExit("Укажите либо --launch, либо --url, не оба")
    work = Path(args.work).resolve()
    if work.is_relative_to(ROOT):
        raise SystemExit("--work должен быть вне репозитория")
    work.mkdir(parents=True, exist_ok=True)
    (work / "runs").mkdir(exist_ok=True)
    packages = work / "packages"
    checks = offline_checks(args)
    failures = [c for c in checks if not c["ok"]]
    if failures:
        report = {
            "status": "route_unavailable",
            "diagnosis": "Проверки маршрута не прошли; инференс не запускался",
            "checks": checks,
        }
        (work / REPORT_NAME).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    graph = load_graph(args.graph)
    preview_id = graph_preview_id(graph)
    manager = Manager(args.manager)
    manager.root_check(args.root)
    sources, base = resolve_sources(args, manager)
    signature = route_signature(args)
    rows = {
        relative: manager.image_by_path(args.root, relative)
        for relative, _ in sources
    }
    previous = load_previous(work)
    try:
        plan, notes = resume_plan(
            previous, signature, sources, args.detectors, work, manager, rows,
            args.rerun_unknown,
        )
    except RouteError as error:
        report = {
            "status": "route_unavailable",
            "diagnosis": error.report()["reason"],
            "failures": [error.report()],
            "checks": checks,
        }
        (work / REPORT_NAME).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1
    forbidden = [
        f"{relative}/{detector}: {item['reason']}"
        for (relative, detector), item in plan.items()
        if item["action"] == "forbidden"
    ]
    if forbidden:
        report = {
            "status": "route_unavailable",
            "diagnosis": (
                "Обнаружены прогоны с неопределённым исходом; автоматическая "
                "повторная отправка запрещена. Явно подтвердите решение "
                "флагом --rerun-unknown или продолжите вручную по журналу"
            ),
            "failures": [{"reason": reason} for reason in forbidden],
            "resume_notes": notes,
            "checks": checks,
        }
        (work / REPORT_NAME).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    needs_backend = any(
        item["action"] == "run" for item in plan.values()
    )
    if needs_backend and not (args.launch or args.url):
        raise SystemExit("Для новых прогонов укажите --launch или --url")
    if needs_backend and args.launch:
        context = launched_backend(args.comfy, work)
    elif needs_backend:
        context = contextlib.nullcontext((str(args.url), None))
    else:
        context = contextlib.nullcontext((None, None))
    report = {
        "status": "complete",
        "diagnosis": None,
        "resumed": previous is not None,
        "resume_notes": notes,
        "route": {
            "graph": {"path": str(Path(args.graph).resolve()),
                      "sha256": sha256_file(args.graph)},
            "comfyui": str(Path(args.comfy).resolve()),
            "model": {"repo_id": HUGE, "device": DEVICE, "download_missing": False},
            "thresholds": {"general": GENERAL_THRESHOLD,
                           "character": CHARACTER_THRESHOLD},
            "cache_mode": CACHE_MODE,
            "detectors": {k: DETECTORS[k] for k in args.detectors},
            "dataset": str(base),
            "manager": args.manager,
            "root": args.root,
            "frames": args.frames,
        },
        "route_signature": signature,
        "frames": [],
        "limitations": [],
        "failures": [],
        "checks": checks,
    }

    def save():
        (work / REPORT_NAME).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )

    session = requests.Session()
    session.trust_env = False
    stopped = None
    try:
        with context as (url, command):
            if command:
                report["route"]["backend"] = {
                    "url": url, "command": command,
                    "launch_note": "приватный порт, изолированные input/temp/output",
                }
                save()
            if needs_backend:
                for check in schema_checks(url):
                    if not check["ok"]:
                        raise RouteError(
                            "Схемы нод не совпадают с маршрутом",
                            [check["detail"]],
                        )
            for relative, source in sources:
                entry = {"frame": relative, "sha256": sha256_file(source),
                         "runs": []}
                report["frames"].append(entry)
                if stopped:
                    entry["skipped"] = stopped
                    save()
                    continue
                row = rows[relative]
                entry["image"] = row["id"]
                size = (row["width"], row["height"])
                needs_upload = any(
                    plan[(relative, key)]["action"] == "run"
                    for key in args.detectors
                )
                image_name = None
                if needs_upload:
                    try:
                        image_name = upload_frame(session, url, source)
                    except RouteError as error:
                        stopped = error.report()["reason"]
                        report["failures"].append(
                            {"frame": relative, **error.report()}
                        )
                        entry["skipped"] = stopped
                        save()
                        continue
                for detector_key in args.detectors:
                    detector = DETECTORS[detector_key]
                    item = plan[(relative, detector_key)]
                    action = item["action"]
                    stem = f"{Path(relative).stem}-{detector_key}"
                    detail_path = work / "runs" / f"{stem}.detail.json"
                    if action == "skip":
                        entry["runs"].append(
                            dict(item["run"], resumed=True, verified=True)
                        )
                        save()
                        continue
                    if action == "finish":
                        run = dict(item["run"])
                        entry["runs"].append(run)
                        try:
                            detail = json.loads(
                                (work / run["detail"]).read_text(
                                    encoding="utf8"
                                )
                            )
                            fake_history = {
                                "outputs": {
                                    str(preview_id): {
                                        "wdv3_results": [{"detail": detail}]
                                    }
                                }
                            }
                            detail, region_rows = extract_detail(
                                fake_history, preview_id, detector, source,
                                relative, size,
                            )
                            image_record, package_path, version_id, state = (
                                import_and_verify(
                                    manager, row["id"], detail, source,
                                    relative, packages,
                                )
                            )
                        except (RouteError, ValueError, OSError) as error:
                            stopped = (
                                error.report()["reason"]
                                if isinstance(error, RouteError) else str(error)
                            )
                            report["failures"].append({
                                "frame": relative, "detector": detector_key,
                                "reason": stopped,
                                "details": (
                                    error.report()["details"]
                                    if isinstance(error, RouteError)
                                    else [str(error)]
                                ),
                            })
                            break
                        run.update(
                            snapshot_id=image_record["snapshot_id"],
                            policy_digest=image_record["policy_digest"],
                            package=str(package_path),
                            manager_version=version_id,
                            merged_tags=len(state.get("tags", [])),
                            regions_in_version=len(state.get("regions", {})),
                            state="imported",
                            finished_from_detail=True,
                        )
                        save()
                        continue
                    # action == "run": a never-submitted pair (or an explicitly
                    # acknowledged --rerun-unknown redo).
                    run = {
                        "detector": detector_key,
                        "model": detector["model"],
                        "source_name": detector["source_name"],
                        "state": "submitted",
                        "prompt_id": None,
                    }
                    entry["runs"].append(run)
                    try:
                        run["prompt_id"] = submit_prompt(
                            session, url, graph, image_name, detector_key
                        )
                    except RouteError as error:
                        run.pop("prompt_id", None)
                        stopped = error.report()["reason"]
                        report["failures"].append({
                            "frame": relative, "detector": detector_key,
                            **error.report(),
                        })
                        break
                    save()
                    started = time.monotonic()
                    try:
                        history = wait_history(
                            session, url, run["prompt_id"], args.timeout
                        )
                        duration = time.monotonic() - started
                        detail, region_rows = extract_detail(
                            history, preview_id, detector, source, relative,
                            size,
                        )
                    except RouteError as error:
                        stopped = error.report()["reason"]
                        report["failures"].append({
                            "frame": relative, "detector": detector_key,
                            **error.report(),
                        })
                        break
                    detail_path.write_text(
                        json.dumps(detail, ensure_ascii=False),
                        encoding="utf8",
                    )
                    run.update(
                        state="measured",
                        duration_s=round(duration, 1),
                        regions=len(region_rows),
                        no_detections=len(region_rows) == 0,
                        detail=str(detail_path.relative_to(work)),
                    )
                    save()
                    try:
                        image_record, package_path, version_id, state = (
                            import_and_verify(
                                manager, row["id"], detail, source, relative,
                                packages,
                            )
                        )
                    except (RouteError, ValueError, OSError) as error:
                        stopped = (
                            error.report()["reason"]
                            if isinstance(error, RouteError) else str(error)
                        )
                        report["failures"].append({
                            "frame": relative, "detector": detector_key,
                            "reason": stopped,
                            "details": (
                                error.report()["details"]
                                if isinstance(error, RouteError)
                                else [str(error)]
                            ),
                        })
                        break
                    run.update(
                        state="imported",
                        snapshot_id=image_record["snapshot_id"],
                        policy_digest=image_record["policy_digest"],
                        package=str(package_path),
                        manager_version=version_id,
                        merged_tags=len(state.get("tags", [])),
                        regions_in_version=len(state.get("regions", {})),
                    )
                    save()
    except KeyboardInterrupt:
        stopped = (
            "Прервано оператором; повторный запуск продолжит с контрольной "
            "точки без пересылки сверенных записей"
        )
    for entry in report["frames"]:
        entry["detector_branch"] = detector_branch(
            entry["runs"], args.detectors
        )
    report["limitations"] = [
        f"{entry['frame']}: детектор {run['detector']} не нашёл регионов; "
        "детекторная ветка равна результату полного кадра"
        for entry in report["frames"]
        for run in entry["runs"]
        if run.get("no_detections")
    ]
    finished = all(
        sum(1 for run in entry["runs"] if run.get("state") == "imported")
        == len(args.detectors)
        for entry in report["frames"]
    ) and len(report["frames"]) == len(sources)
    if stopped or not finished:
        report["status"] = "route_unavailable"
        report["diagnosis"] = stopped or (
            "Не все пары кадр×детектор импортированы; продолжите тем же --work"
        )
    save()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "complete" else 1


def graph_preview_id(graph):
    for node in graph["nodes"]:
        if node["type"] == "WDV3Preview":
            return node["id"]
    raise RouteError("В графе нет ноды Results Viewer")


def positive(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("значение должно быть положительным")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Детекторная ветка пилота 3.2: существующий граф, "
        "штатный импорт, без новых или правленых графов."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--comfy", type=Path, default=DEFAULT_COMFY,
                       help="корень реальной установки ComfyUI Desktop")
        p.add_argument("--graph", type=Path, default=GRAPH_PATH,
                       help="существующий UI-граф маршрута")
        p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                       help="каталог с кадрами Blind")
        p.add_argument("--frames", default=",".join(PILOT_FRAMES),
                       help="относительные пути кадров через запятую")
        p.add_argument("--detectors", default=",".join(DETECTORS),
                       help="детекторы через запятую: person,face")
        p.add_argument("--manager", default=DEFAULT_MANAGER,
                       help="адрес изолированного Manager (по умолчанию "
                            f"{DEFAULT_MANAGER})")
        p.add_argument("--root", type=int, default=1,
                       help="id корня изолированного Manager")
        p.add_argument("--launch", action="store_true",
                       help="запустить приватный backend установки на свободном "
                            "порту (CPU, offline, изолированные папки)")
        p.add_argument("--url",
                       help="уже работающий backend; загрузки попадут в его "
                            "папку input")

    check = sub.add_parser(
        "check", help="проверить маршрут без инференса (схемы — без очереди)"
    )
    common(check)
    check.add_argument("--work", help="каталог для отчёта проверки")

    run = sub.add_parser("run", help="выполнить измерение 3.2 и импорт")
    common(run)
    run.add_argument("--work", required=True,
                     help="каталог артефактов прогона вне репозитория")
    run.add_argument("--timeout", type=positive, default=1800,
                     help="лимит одного запуска графа в секундах")
    run.add_argument("--rerun-unknown", action="store_true",
                     help="явное решение оператора: повторить пары с "
                          "неопределённым исходом вместо запрета отправки")

    args = parser.parse_args(argv)
    args.comfy = Path(args.comfy)
    args.graph = Path(args.graph)
    args.dataset = Path(args.dataset)
    args.frames = [f.strip().replace("\\", "/") for f in args.frames.split(",") if f.strip()]
    args.detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    unknown = [d for d in args.detectors if d not in DETECTORS]
    if unknown:
        raise SystemExit(f"Неизвестные детекторы: {', '.join(unknown)}")
    if args.command == "check":
        return command_check(args)
    return command_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
