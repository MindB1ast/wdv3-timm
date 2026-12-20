"""Single-flight, text-only AI Horde adapter. No credential in job state."""

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from io import BytesIO
from math import log
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

import httpx
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .catalog import one

MODEL = "Anima-Turbo-v1.1"
LANDSCAPE = "safe, anime scenery, no humans, red lighthouse, blue sea, white clouds, grass, daytime"
ACTIVE = {"queued", "processing", "cancelling"}
SIZES = (
    (1024, 1024),
    (1088, 960),
    (1152, 896),
    (1216, 832),
    (1344, 768),
    (1472, 704),
    (1536, 640),
)


def resolution(width, height):
    if min(width, height) <= 0:
        raise ValueError("Размеры кадра неизвестны")
    ratio = max(width, height) / min(width, height)
    size = min(SIZES, key=lambda pair: abs(log(pair[0] / pair[1] / ratio)))
    return size if width >= height else size[::-1]


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=1500)
    seed: int = Field(ge=0, le=4294967295)
    image: int | None = Field(default=None, gt=0)
    direct: str | None = None


class Horde:
    def __init__(self, data: Path, catalog=None):
        self.catalog = catalog
        self.folder = data / "horde"
        self.lock = Lock()
        self.active = None

    def save(self, job):
        path = self.folder / (job["id"] + ".json")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(job, ensure_ascii=False), "utf8")
        temp.replace(path)
        self.active = job["id"] if job["state"] in ACTIVE else None
        return job

    def read(self, uid):
        return json.loads((self.folder / f"{UUID(str(uid))}.json").read_text("utf8"))

    def call(self, method, path, body=None):
        headers = {"Client-Agent": "WDV3:0.1:github.com/MindB1ast/wdv3-timm"}
        if method != "GET":
            key = (
                Path((self.folder / "key.path").read_text("utf-8-sig").strip())
                .read_text("utf-8-sig")
                .strip()
            )
            if (
                not key
                or key == "0000000000"
                or not all(33 <= ord(c) <= 126 for c in key)
            ):
                raise ValueError("Invalid Horde key")
            headers["apikey"] = key
        with httpx.Client(
            base_url="https://aihorde.net/api/v2/generate/", trust_env=False, timeout=12
        ) as client:
            response = client.request(method, path, headers=headers, json=body)
            response.raise_for_status()
            return response.json()

    def plan(self, image: int | None = None):
        if image is None:
            return {"width": 1024, "height": 1024}
        with self.catalog.open() as db:
            row = one(
                db, "SELECT width,height FROM images WHERE id=? AND present=1", image
            )
        source = [row["width"], row["height"]]
        width, height = resolution(*source)
        return {"image": image, "source_size": source, "width": width, "height": height}

    def submit(self, request: Generation):
        with self.lock:
            if self.active:
                raise ValueError("Активное задание: " + self.active)
            allowed = self.folder / "prompts.json"
            prompts = (
                json.loads(allowed.read_text("utf-8-sig")) if allowed.exists() else []
            )
            if request.prompt != LANDSCAPE and (
                not isinstance(prompts, list) or request.prompt not in prompts
            ):
                raise ValueError("Текст не разрешён для AI Horde")
            if not (self.folder / "key.path").is_file():
                raise ValueError("Настройте horde/key.path")
            image = request.image
            if request.direct is not None:
                with self.catalog.open() as db:
                    prior = json.loads(
                        one(db, "SELECT body FROM attempts WHERE id=?", request.direct)[
                            "body"
                        ]
                    )
                if (
                    prior["kind"] != "direct"
                    or "reviewed_tags" not in prior
                    or image not in (None, prior["image"])
                ):
                    raise ValueError("Нужен отчёт Direct этого кадра")
                image = prior["image"]
            plan = self.plan(image)
            body = {
                "prompt": request.prompt,
                "models": [MODEL],
                "nsfw": False,
                "censor_nsfw": True,
                "shared": False,
                "r2": False,
                "params": {
                    "width": plan["width"],
                    "height": plan["height"],
                    "steps": 10,
                    "cfg_scale": 1,
                    "sampler_name": "er_sde",
                    "scheduler": "simple",
                    "seed": str(request.seed),
                    "n": 1,
                },
            }
            job = self.save(
                {
                    "id": str(uuid4()),
                    "state": "submission_unknown",
                    "request": body,
                    "resolution": plan,
                    "direct": request.direct,
                    "created": time.time(),
                    "timeout": 1800,
                }
            )
            try:
                data = self.call("POST", "async", body)
                job.update(
                    remote=str(UUID(data["id"])),
                    state="queued",
                    kudos=data.get("kudos"),
                    warnings=[w.get("code") for w in data.get("warnings", [])],
                )
            except httpx.HTTPStatusError as exc:
                job["http"] = exc.response.status_code
                if 400 <= job["http"] < 500:
                    job["state"] = "rejected"
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                httpx.HTTPError,
            ) as exc:
                job["error"] = type(exc).__name__
            return self.save(job)

    def collect(self, job):
        result = self.call("GET", "status/" + job["remote"])
        images = result["generations"]
        if not images:
            job["state"] = "empty"
            return
        item = images[0]
        job.update(
            model=item.get("model"), seed=item.get("seed"), shared=result.get("shared")
        )
        if item.get("censored") or item.get("state") in ("censored", "csam"):
            job["state"] = "censored"
            return
        if item.get("state", "ok") != "ok":
            job["state"] = "failed"
            return
        raw = base64.b64decode(item["img"], validate=True)
        with Image.open(BytesIO(raw), formats=["WEBP", "PNG", "JPEG"]) as image:
            params = job["request"]["params"]
            if image.size != (params["width"], params["height"]):
                job.update(
                    state="failed",
                    error="Unexpected dimensions",
                    actual_size=image.size,
                )
                return
            image.convert("RGB").save(self.folder / (job["id"] + ".png"))
        job["state"] = "ready"

    def tick(self):
        with self.lock:
            if not self.active:
                return
            job = self.read(self.active)
            expired = time.time() - job["created"] >= job["timeout"]
            job.pop("error", None)
            try:
                if expired or job["state"] == "cancelling":
                    self.call("DELETE", "status/" + job["remote"])
                    job["state"] = "expired" if expired else "cancelled"
                else:
                    info = self.call("GET", "check/" + job["remote"])
                    job.update(
                        position=info.get("queue_position"), eta=info.get("wait_time")
                    )
                    if info["faulted"]:
                        job["state"] = "failed"
                    elif info["done"]:
                        self.collect(job)
                    else:
                        job["state"] = (
                            "processing" if info.get("processing") else "queued"
                        )
            except (
                httpx.HTTPError,
                OSError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                Image.DecompressionBombError,
            ) as exc:
                job["error"] = type(exc).__name__
                if expired or job["state"] == "cancelling":
                    job["state"] = "cancel_unknown"
                elif (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code == 404
                ):
                    job["state"] = "unavailable"
            self.save(job)

    async def worker(self):
        while True:
            await asyncio.sleep(10)
            if self.active:
                await asyncio.to_thread(self.tick)

    @asynccontextmanager
    async def lifespan(self, app):
        for path in self.folder.glob("????????-????-????-????-????????????.json"):
            if self.read(path.stem)["state"] in ACTIVE:
                self.active = path.stem
                break
        task = asyncio.create_task(self.worker())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def routes(self, app):
        app.get("/api/horde/size")(self.plan)
        app.post("/api/horde")(self.submit)

        @app.get("/api/horde")
        def status(job: UUID | None = None):
            uid = job or self.active
            return (
                self.read(uid)
                if uid
                else {"state": "idle", "model": MODEL, "example": LANDSCAPE}
            )

        @app.post("/api/horde/cancel")
        def cancel(job: UUID):
            with self.lock:
                current = self.read(job)
                if current["state"] in ACTIVE:
                    return self.save(current | {"state": "cancelling"})
                return current

        @app.get("/api/horde/image")
        def image(job: UUID):
            if self.read(job)["state"] != "ready":
                raise ValueError("Нет готового результата")
            return FileResponse(self.folder / f"{job}.png", media_type="image/png")
