"""Default probe writes stripe-probe.json outside git. Single mode only prints.

peak_wset is the process lifetime high-water mark, not decoder allocations.
Single mode includes cases() and imports; child mode includes interpreter startup.
"""
import hashlib
import json
import struct
import subprocess
import sys

import psutil
from PIL import Image

from audit import cohort_stripes as stripes
from audit import danbooru_cohort as c
from audit.cohort_originals import original_path
from manager.optimizer_data import image_identity


def measure(case, method):
    process = psutil.Process()
    initial = process.memory_info()
    path = original_path(case["post"], c.ROOT / "frames")
    if method == "standard":
        need = 24 * case["pixels"] + max(32 * stripes.MIB, 2 * path.stat().st_size)
        stripes.guard(max(need, case["estimate"]))
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != case["sha"]:
            raise ValueError
        result = image_identity(raw)
    else:
        result = stripes.identity(path, case["post"]["md5"], case["sha"])
    info = process.memory_info()
    if psutil.virtual_memory().available < stripes.RESERVE:
        raise stripes.InsufficientMemory
    return dict(identity=result, peak_mib=round(info.peak_wset/stripes.MIB, 2),
                extra_mib=round((info.peak_wset-initial.rss)/stripes.MIB, 2))


def child(case, method):
    if psutil.virtual_memory().available < stripes.RESERVE + 48 * stripes.MIB + case["estimate"]:
        return None
    proc = subprocess.run([sys.executable, "-B", "-m", "audit.cohort_stripe_probe", method],
                          input=json.dumps(case), text=True, capture_output=True, timeout=90)
    if proc.returncode:
        raise ValueError
    return json.loads(proc.stdout)


def cases():
    current = c.read(c.ROOT / "inventory-api-v3.json")["current"]
    files = c.read(c.ROOT / "stage-v3.json")["files"]
    chosen = {}
    for key, sha in files.items():
        post = current[key]
        path = original_path(post, c.ROOT / "frames")
        size = path.stat().st_size
        with path.open("rb") as stream:
            header = stream.read(30)
        if post["file_ext"] == "webp":
            width, height = stripes.webp_size(header)
            kind = "WEBP"
        elif post["file_ext"] == "png":
            width, height = struct.unpack(">II", header[16:24])
            if header[25] not in (4, 6):
                continue
            kind = "PNG"
        else:
            with Image.open(path, formats=["JPEG"]) as image:
                width, height = image.size
                kind = "progressive" if image.info.get("progressive") else "JPEG"
        pixels = width * height
        estimate = stripes.estimate(kind, width, height, size)
        targets = {kind: estimate}
        if kind == "JPEG":
            targets["medium JPEG"] = abs(pixels - 4_000_000)
            targets["largest JPEG"] = -pixels
        for label, rank in targets.items():
            if label not in chosen or chosen[label][0] > rank:
                chosen[label] = rank, dict(post=post, pixels=pixels, estimate=estimate, sha=sha)
    return {key: value[1] for key, value in chosen.items()}


def probe():
    stripes.guard(8 * stripes.MIB)
    historical = {r["file_sha256"]: r for r in c.read(c.ROOT / "collection.json")["entries"]}
    measurements = []
    for label, case in cases().items():
        item = dict(kind=label, mp=round(case["pixels"]/1e6, 3),
                    estimate_mib=round(case["estimate"]/stripes.MIB, 1))
        compact = child(case, "stripes")
        standard = child(case, "standard") if compact else None
        item["striped"] = compact is not None
        item["standard"] = standard is not None
        if compact:
            identity = compact.pop("identity")
            item["striped"] = compact
            if standard:
                if standard.pop("identity") != identity:
                    raise ValueError
                item["standard"] = standard
            if case["sha"] in historical:
                saved = historical[case["sha"]]
                if any(saved[k] != identity[k] for k in ("width", "height", "pixel_sha256")):
                    raise ValueError
                item["receipt_match"] = True
        print(item, flush=True)
        measurements.append(item)
    c.save(c.ROOT / "stripe-probe.json", dict(at=c.now(), results=measurements))


def single(label, method):
    """Lifetime peak includes cases(); the comparison runs after the first reading."""
    stripes.guard(8 * stripes.MIB)
    if method not in ("stripes", "standard"):
        raise ValueError
    case = cases()[label]
    stats = measure(case, method)
    identity = stats.pop("identity")
    try:
        other = measure(case, "standard" if method == "stripes" else "stripes")
        if other["identity"] != identity:
            raise ValueError
        parity = True
    except stripes.InsufficientMemory:
        parity = None
    print(label, method, round(case["pixels"]/1e6, 3), stats, "parity", parity)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 1:
            probe()
        elif len(sys.argv) == 3:
            single(sys.argv[1], sys.argv[2])
        else:
            try:
                value = measure(json.load(sys.stdin), sys.argv[1])
            except stripes.InsufficientMemory:
                value = None
            print(json.dumps(value))
    except stripes.InsufficientMemory:
        raise SystemExit("Skipped: RAM reserve.") from None
    except Exception:
        raise SystemExit("Probe failed; results not accepted.") from None
