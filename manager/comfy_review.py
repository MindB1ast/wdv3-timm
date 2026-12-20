"""Read stopped ComfyUI exports from the Manager's local, provider-specific inbox."""

import json
import stat
from hashlib import sha256
from io import BytesIO
from typing import Annotated, Literal
from uuid import UUID

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .catalog import one, safe
from .comfy_evidence import receipt, direct_export
from .direct import STAGE
from .journal import Text
from .methods import encode, snapshot

Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
PairId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class Facts(BaseModel):
    # Keep additional actual conditions: unknown differences must block comparison.
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)
    template: Literal["image_anima_base_v1"]
    model: Text
    model_sha256: Hash
    graph_sha256: Hash
    environment_sha256: Hash
    seed: int = Field(ge=0, lt=2**64)
    width: int = Field(gt=0, le=8192)
    height: int = Field(gt=0, le=8192)
    steps: int = Field(gt=0)
    cfg: float
    sampler: Text
    scheduler: Text
    negative_prompt: str


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    prompt_id: str
    direct: Text
    image: int = Field(gt=0)
    version: int = Field(gt=0)
    prompt: str = Field(min_length=1)
    file: Literal["A.png", "B.png"]
    sha256: Hash
    settings: Facts


class Export(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_id: Literal["wdv3.comfy-pair.v1"] = Field(alias="schema")
    provider: Literal["comfyui"]
    pair: PairId
    jobs: list[Job] = Field(min_length=1, max_length=2)
    reason: str = ""


class ImportPair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run: Text
    pair: PairId


def read_file(cat, pair, name, limit):
    path = safe(cat.data, f"comfyui/{pair}/{name}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
        raise ValueError("Недопустимый файл ComfyUI")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if not raw or len(raw) != info.st_size:
        raise ValueError("Изменился файл ComfyUI")
    return raw


def png(cat, pair, job):
    raw = read_file(cat, pair, job.file, 32 << 20)
    if sha256(raw).hexdigest() != job.sha256:
        raise ValueError("Изменился PNG ComfyUI")
    size = job.settings.width, job.settings.height
    if size[0] * size[1] > 4_194_304:
        raise ValueError("Слишком большой PNG")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as im:
            if im.size != size or im.is_animated:
                raise ValueError("Неверные размеры или тип PNG")
            im.verify()
        with Image.open(BytesIO(raw), formats=["PNG"]) as im:
            im.load()
    except (SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Повреждён PNG") from exc
    return raw


def direct_report(db, job):
    row = one(db, "SELECT body FROM attempts WHERE id=?", job.direct)
    prior = json.loads(row["body"])
    if (
        prior["kind"] != "direct"
        or prior["outcome"] != "success"
        or prior["image"] != job.image
        or prior["version"] != job.version
        or not prior.get("reviewed_tags")
        or not job.prompt.strip()
        or job.prompt != ", ".join(prior["reviewed_tags"])
    ):
        raise ValueError("Результат не соответствует завершённому Direct")
    one(db, "SELECT id FROM versions WHERE id=? AND image=?", job.version, job.image)
    return prior


def export(cat, db, pair):
    proof = receipt(pair)
    hashes = proof["hashes"]
    def verified(name, limit=16 << 20):
        data = read_file(cat, pair, name, limit)
        if sha256(data).hexdigest() != hashes.get(name):
            raise ValueError("Changed ComfyUI evidence: " + name)
        return data

    raw = verified("manifest.json", 1 << 20)
    manifest = Export.model_validate_json(raw)
    jobs = manifest.jobs
    plan = json.loads(verified("plan.json"))
    policy = json.loads(verified("policy.json"))
    stop = json.loads(verified("stop.json"))
    verified("environment.json", 64 << 20)
    if "traffic.json" in hashes:
        verified("traffic.json")
    if (proof["pair"] != pair or proof["session"] != stop["session"] or stop["status"] != "stopped"
            or direct_export(db, plan) != policy["direct_export"]
            or [j.model_dump() for j in jobs] != proof["jobs"]
            or bool(manifest.reason) != (len(jobs) == 1)):
        raise ValueError("Invalid execution receipt")
    if (
        manifest.pair != pair
        or len({j.image for j in jobs}) != 1
        or any(
            len({getattr(j, key) for j in jobs}) != len(jobs)
            for key in ("version", "direct", "prompt_id", "id")
        )
        or len(jobs) == 2
        and [j.file for j in jobs] != ["A.png", "B.png"]
    ):
        raise ValueError("Неверная пара ComfyUI")
    for job in jobs:
        side = job.file[0]
        verified(side+".history.json", 64 << 20)
        verified(side+".graph.json")
        if hashes.get(job.file) != job.sha256:
            raise ValueError("Invalid PNG receipt")
        if (
            job.id != pair + "-" + job.file[0]
            or str(UUID(job.prompt_id)) != job.prompt_id
            or not all(
                s.strip()
                for s in (
                    job.settings.model,
                    job.settings.sampler,
                    job.settings.scheduler,
                )
            )
        ):
            raise ValueError("Неизвестное задание или параметры ComfyUI")
    return jobs, sha256(raw).hexdigest(), manifest.reason


def binding(db, uid):
    return db.execute(
        "SELECT response FROM observations WHERE query=? ORDER BY id LIMIT 1",
        (encode({"comfyui": uid}),),
    ).fetchone()


def artifact(cat, db, uid):
    row = binding(db, uid)
    if not row:
        raise ValueError("Импортируйте задание ComfyUI")
    pin = json.loads(row["response"])
    jobs, digest, _ = export(cat, db, pin["pair"])
    if digest != pin["manifest_sha256"]:
        raise ValueError("Изменился манифест ComfyUI")
    job = next(j for j in jobs if j.id == pin["id"])
    direct_report(db, job)
    return job.model_dump() | pin | {"provider": "comfyui"}, png(cat, pin["pair"], job)


def routes(app, cat):
    @app.post("/api/review/comfyui/import")
    def register(ref: ImportPair):
        with cat.open(True) as db:
            jobs, digest, reason = export(cat, db, ref.pair)
            if snapshot(db, ref.run)["stage"] != STAGE:
                raise ValueError("Нужен запуск проверки описания")
            for job in jobs:
                direct_report(db, job)
                png(cat, ref.pair, job)
                pin = {
                    "pair": ref.pair,
                    "id": job.id,
                    "manifest_sha256": digest,
                    "pair_size": len(jobs),
                    "partial_reason": reason,
                }
                for uid in (job.id, job.prompt_id):
                    prior = binding(db, uid)
                    if prior and json.loads(prior["response"]) != pin:
                        raise ValueError(
                            "Задание ComfyUI уже связано с другим результатом"
                        )
                    if not prior:
                        db.execute(
                            "INSERT INTO observations(run,query,response) VALUES(?,?,?)",
                            (ref.run, encode({"comfyui": uid}), encode(pin)),
                        )
        return {
            "provider": "comfyui",
            "pair": ref.pair,
            "jobs": [j.id for j in jobs],
            "manifest_sha256": digest,
            "complete": len(jobs) == 2,
            "reason": reason,
        }
