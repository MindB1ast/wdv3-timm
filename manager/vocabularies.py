"""Download only pinned vocabulary files, never model weights."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "models/taggers"
WD = "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"
DIGESTS = {
    "SmilingWolf/wd-eva02-large-tagger-v3": WD,
    "SmilingWolf/wd-vit-tagger-v3": WD,
    "animetimm/caformer_b36.dbv4-full": "d99cf8cc1293bb7c7671b425d25e5f3688f6937f191ab6957de93acfefdb0e55",
    "animetimm/convnextv2_huge.dbv4-full": "c08f1359510e09355728d2a61e7a29e38ace8533b0f1018b18da493db723fecd",
}


def fetch(client, url, digest):
    data = bytearray()
    with client.stream("GET", url) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            if len(data) > 4_000_000:
                raise ValueError("CSV > 4 MB")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("SHA-256 mismatch")
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    if not {"tag_id", "name", "category", "count"}.issubset(
        rows.fieldnames or []
    ) or not next(rows, None):
        raise ValueError("Invalid CSV")
    return data


def prepare(data, retry=False, offline=False):
    cache = data / "vocabularies"
    marker = cache / "warnings.json"
    if offline or (marker.exists() and not retry):
        return
    cache.mkdir(parents=True, exist_ok=True)
    revisions = {
        x["repo_id"]: x["revision"]
        for x in json.loads((ROOT / "Scripts/tagger_models.json").read_text("utf8"))
    }
    warnings = {}
    token = os.getenv("HF_TOKEN")
    with httpx.Client(
        timeout=10,
        follow_redirects=True,
        headers={"Authorization": f"Bearer {token}"} if token else {},
    ) as client:
        for repo, digest in DIGESTS.items():
            name = repo.removeprefix("SmilingWolf/")
            relative = Path(name) / "selected_tags.csv"
            target = cache / relative
            if (LOCAL / relative).is_file():
                continue
            try:
                if (
                    target.is_file()
                    and hashlib.sha256(target.read_bytes()).hexdigest() == digest
                ):
                    continue
                raw = fetch(
                    client,
                    f"https://huggingface.co/{repo}/resolve/{revisions[repo]}/selected_tags.csv",
                    digest,
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(target)
            except (OSError, httpx.HTTPError, ValueError, csv.Error) as exc:
                code = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError)
                    else type(exc).__name__
                )
                warnings[name] = (
                    f"{repo}: {code}. Check HF_TOKEN or network; retry: --retry-vocab"
                )
                print(warnings[name], flush=True)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(warnings), "utf8")
    tmp.replace(marker)


def load(kb, local):
    cache = kb.cat.data / "vocabularies"
    errors = kb.import_models(local)
    marker = cache / "warnings.json"
    warnings = json.loads(marker.read_text("utf8")) if marker.exists() else {}
    for repo, digest in DIGESTS.items():
        name = repo.removeprefix("SmilingWolf/")
        relative = Path(name) / "selected_tags.csv"
        path = cache / relative
        if (local / relative).exists():
            continue
        if name in warnings:
            errors.append(warnings[name])
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                kb.import_csv(name, path)
            else:
                errors.append(f"{name}: SHA-256 mismatch; retry: --retry-vocab")
    return errors
