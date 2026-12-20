"""Single-flight WD jobs. Keep large score vectors out of version JSON."""

import json
import os
import subprocess
from pathlib import Path
from threading import Lock, Thread
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .gallery import check_image
from .history import state_for, writable

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "vit": "wd-vit-tagger-v3",
    "big": "wd-eva02-large-tagger-v3",
    "huge": "animetimm/convnextv2_huge.dbv4-full",
}


def required_files(name):
    """Mirror load_tagger: animetimm folders must also pin preprocess.json."""
    files = ["selected_tags.csv", "config.json", "model.safetensors"]
    if name.startswith("animetimm/"):
        files.append("preprocess.json")
    return files


class Target(BaseModel):
    key: str
    padding: float = Field(0, ge=0, le=500)


class Inference(BaseModel):
    version: int
    stamp: int
    profile: str = "vit"
    items: list[Target] = Field(min_length=1, max_length=4)
    general: float = Field(0.35, ge=0, le=1)
    character: float = Field(0.75, ge=0, le=1)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


class RegionJobs:
    def __init__(self, cat):
        self.cat = cat
        self.lock = Lock()
        self.folder = cat.data / "region-jobs"
        self.folder.mkdir(exist_ok=True)
        self.python = Path(
            os.getenv(
                "WDV3_REGION_PYTHON",
                ROOT
                / ".venv"
                / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
            )
        ).resolve()
        self.models = Path(
            os.getenv("WDV3_REGION_MODELS", ROOT / "models/taggers")
        ).resolve()
        for path in self.folder.glob("*/*.json"):
            if path.name.endswith(".scores.json"):
                continue
            data = json.loads(path.read_text("utf8"))
            if data["state"] == "running":
                save(
                    path,
                    data | {"state": "interrupted", "reason": "Перезапуск Manager"},
                )

    @staticmethod
    def ready(info):
        """Booleans stay valid for callers that pin the profile gate in tests."""
        return info is True or isinstance(info, dict) and bool(info["ready"])

    def missing(self, key):
        folder = self.models / PROFILES[key]
        return [
            name
            for name in required_files(PROFILES[key])
            if not (folder / name).is_file()
        ]

    def profiles(self):
        runnable = self.python.is_file() and (
            ROOT / "Scripts/region_worker.py"
        ).is_file()
        payload = {}
        for key, name in PROFILES.items():
            absent = self.missing(key)
            payload[key] = {
                "model": name,
                "ready": runnable and not absent,
                "missing": absent,
            }
        return payload

    def start(self, image: int, query: Inference):
        info = self.profiles().get(query.profile)
        absent = info.get("missing") if isinstance(info, dict) else []
        if not self.ready(info):
            reason = "Недоступен профиль WD: проверьте интерпретатор и локальные веса"
            if absent:
                reason = (
                    f"Недоступен профиль WD {query.profile}"
                    f" ({PROFILES[query.profile]}): нет {', '.join(absent)}"
                )
            raise ValueError(reason)
        # The worker resolves aliases or full repo IDs, never folder names.
        name = PROFILES[query.profile]
        with self.cat.open() as db:
            db.execute("BEGIN")
            row = writable(db, image, query.stamp)
            path = check_image(row)
            regions = state_for(db, image, query.version).get("regions", {})
            if any(t.key not in regions for t in query.items):
                raise ValueError("Неизвестный регион")
            items = [
                dict(**t.model_dump(), bbox=regions[t.key]["bbox"]) for t in query.items
            ]
        job = {
            "id": uuid4().hex,
            "image": image,
            "version": query.version,
            "digest": row["digest"],
            "profile": name if "/" in name else query.profile,
            "items": items,
            "state": "running",
            "rules": {
                "region_gen_threshold": query.general,
                "region_char_threshold": query.character,
            },
        }
        target = self.folder / str(image) / (job["id"] + ".json")
        target.parent.mkdir(exist_ok=True)
        if not self.lock.acquire(False):
            raise ValueError("WD уже обрабатывает пакет")
        try:
            save(target, job)
            Thread(target=self.execute, args=(target, job, path), daemon=True).start()
        except Exception:
            self.lock.release()
            raise
        return job

    def execute(self, target, job, path):
        result = target.with_suffix(".output")
        try:
            proc = subprocess.run(
                [str(self.python), "-m", "Scripts.region_worker", str(result)],
                cwd=ROOT,
                check=False,
                timeout=240,
                capture_output=True,
                encoding="utf8",
                errors="replace",
                env={**os.environ, "PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1"},
                input=json.dumps(job | {"path": str(path), "models": str(self.models)}),
            )
            if proc.returncode:
                raise ValueError(proc.stderr[-700:] or f"WD: exit {proc.returncode}")
            data = json.loads(result.read_text("utf8"))
            save(target.with_suffix(".scores.json"), data.pop("scores"))
            save(target, job | data | {"state": "ready"})
        except subprocess.TimeoutExpired:
            save(
                target, job | {"state": "timeout", "reason": "WD: превышено 240 секунд"}
            )
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            save(target, job | {"state": "error", "reason": str(exc)})
        finally:
            self.lock.release()
            result.unlink(missing_ok=True)

    def routes(self, app):
        app.get("/api/region-wd")(self.profiles)
        app.post("/api/region-wd/{image}")(self.start)

        @app.get("/api/region-wd/{image}/{job}")
        def result(image: int, job: UUID, raw: bool = False):
            path = self.folder / str(image) / (job.hex + ".json")
            data = json.loads(path.read_text("utf8"))
            if raw and data["state"] == "ready":
                data["scores"] = json.loads(
                    path.with_suffix(".scores.json").read_text("utf8")
                )
            return data

        @app.get("/api/region-wd/{image}")
        def history(image: int, version: int):
            with self.cat.open() as db:
                state = state_for(db, image, version)
                ancestors = {
                    r[0]
                    for r in db.execute(
                        """WITH RECURSIVE tree(id) AS (
                    SELECT ? UNION SELECT parent FROM versions JOIN tree ON versions.id=tree.id
                    WHERE parent IS NOT NULL) SELECT id FROM tree""",
                        (version,),
                    )
                }
            rows = []
            for path in (self.folder / str(image)).glob("*.json"):
                if path.name.endswith(".scores.json"):
                    continue
                data = json.loads(path.read_text("utf8"))
                if data["version"] not in ancestors:
                    continue
                for i, item in enumerate(data["items"]):
                    r = state.get("regions", {}).get(item["key"], {})
                    rows.append(
                        dict(
                            **item,
                            id=data["id"],
                            version=data["version"],
                            state=data["state"],
                            profile=data["profile"],
                            reason=data.get("reason"),
                            stale=r.get("bbox") != item["bbox"],
                            tags=data["tags"][i] if "tags" in data else {},
                        )
                    )
            return rows
