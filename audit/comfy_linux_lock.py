"""Metadata-only Linux CPython 3.12 lock builder. Never requests a wheel."""
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version, InvalidVersion

from .comfy_pair import COMFY
from .comfy_lease import inventory


ROOT = f"https://raw.githubusercontent.com/Comfy-Org/ComfyUI/{COMFY}/requirements.txt"
REQUIREMENTS_SHA = "2501f827bb82705c85243b740508b92d53ad3a67cad989ab1b372c61218678e2"
PLATFORMS = [f"manylinux_2_{n}_x86_64" for n in range(28, 4, -1)] + [
    "manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
TARGET = dict(python_version="3.12", python_full_version="3.12.15", os_name="posix",
              sys_platform="linux", platform_machine="x86_64", platform_system="Linux",
              implementation_name="cpython", implementation_version="3.12.15",
              platform_python_implementation="CPython")
TAGS = list(cpython_tags((3, 12), ["cp312"], PLATFORMS))
TAGS.extend(compatible_tags((3, 12), "cp312", PLATFORMS))
RANK = {t: n for n, t in enumerate(TAGS)}
PINS = ["torch==2.10.0", "torchvision==0.25.0"]
CUTOFF = "2026-12-19"
LICENSES = {
    ("comfy-aimdo", "0.6.2"): ("comfy-aimdo", "5b9abb7380da626bc62056645b8cb205a3e3721926a05bf390b8c9c64d71b25f"),
    ("comfyui-frontend-package", "1.61.21"): ("ComfyUI_frontend", "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"),
}


def fetch(url, cache):
    if not url.endswith(("/json", ".metadata", "/requirements.txt", "/LICENSE")):
        raise ValueError(url)
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if not path.exists():
        with urlopen(url, timeout=30) as response:
            data = response.read(32_000_001)
        if len(data) > 32_000_000:
            raise ValueError("metadata too large")
        path.write_bytes(data)
    return path.read_bytes()


def candidates(rows):
    for row in rows:
        name = row["filename"]
        if (row["yanked"] or not name.endswith(".whl") or row["upload_time"][:10] > CUTOFF
                or not SpecifierSet(row.get("requires_python") or "").contains("3.12.15")):
            continue
        _, _, build, tags = parse_wheel_filename(name)
        ranks = [RANK[t] for t in tags if t in RANK]
        if ranks:
            yield (-min(ranks), build), row


def resolve(cache, frozen=None):
    data = fetch(ROOT, cache)
    if hashlib.sha256(data).hexdigest() != REQUIREMENTS_SHA:
        raise ValueError("ComfyUI requirements changed")
    roots = [s for s in data.decode().splitlines() if s and not s.startswith("#")] + PINS
    selected = {}
    if frozen:
        for r in frozen:
            name, ver, _, _ = parse_wheel_filename(r["name"])
            selected[name] = r

    @lru_cache(None)
    def choose(key):
        name, constraints = key
        rules = SpecifierSet(constraints)
        if frozen:
            if name not in selected:
                raise ValueError(f"unlocked dependency: {name}")
            ver = str(parse_wheel_filename(selected[name]["name"])[1])
            releases = {ver: json.loads(fetch(f"https://pypi.org/pypi/{name}/{ver}/json", cache))["urls"]}
        else:
            releases = json.loads(fetch(f"https://pypi.org/pypi/{name}/json", cache))["releases"]
        available = []
        for ver in releases:
            try:
                version = Version(ver)
            except InvalidVersion:
                continue
            if not version.is_prerelease and version in rules:
                available.append((version, ver))
        for _, ver in sorted(available, reverse=True):
            options = list(candidates(releases[ver]))
            if frozen:
                options = [opt for opt in options if opt[1]["filename"] == selected[name]["name"]]
            if not options:
                continue
            row = max(options, key=lambda x: x[0])[1]
            url = row["url"]
            if not url.startswith("https://files.pythonhosted.org/"):
                raise ValueError(url)
            meta = BytesParser().parsebytes(fetch(url+".metadata", cache))
            if canonicalize_name(meta["Name"]) != name or Version(meta["Version"]) != Version(ver):
                raise ValueError(name)
            license_text = (meta.get("License-Expression") or
                            " OR ".join(c.split(" :: ")[-1] for c in meta.get_all("Classifier", [])
                                        if c.startswith("License :: ") and c != "License :: OSI Approved")
                            or (meta.get("License") or "UNKNOWN").strip().splitlines()[0])
            if (name, ver) in LICENSES:
                repo, sha = LICENSES[name, ver]
                license_data = fetch(f"https://raw.githubusercontent.com/Comfy-Org/{repo}/v{ver}/LICENSE", cache)
                if hashlib.sha256(license_data).hexdigest() != sha:
                    raise ValueError(f"{name} license changed")
                license_text = "GPL-3.0"
            item = dict(name=row["filename"], size=row["size"], sha256=row["digests"]["sha256"],
                        url=url, license=license_text[:200])
            return item, meta.get_all("Requires-Dist", [])
        raise ValueError(f"no wheel: {name}{constraints}")

    resolved = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in range(24):
            todo = [(r, "") for r in roots]
            constraints, expanded = {}, set()
            while todo:
                text, extra = todo.pop()
                req = Requirement(text)
                if req.marker and not req.marker.evaluate(dict(TARGET, extra=extra)):
                    continue
                name = canonicalize_name(req.name)
                constraints.setdefault(name, set()).add(str(req.specifier))
                for flag in req.extras | {""}:
                    if (name, flag) not in expanded and name in resolved:
                        expanded.add((name, flag))
                        todo.extend((dep, flag) for dep in resolved[name][1])
            keys = [(n, ",".join(sorted(constraints[n]-{""}))) for n in sorted(constraints)]
            current = dict(zip(sorted(constraints), pool.map(choose, keys), strict=True))
            if current == resolved:
                return [item for item, _ in current.values()]
            resolved = current
    raise ValueError("unstable constraints")


if __name__ == "__main__":
    cache, output = map(Path, sys.argv[1:])
    cache.mkdir(exist_ok=True)
    frozen = json.loads(output.read_text("utf8")) if output.exists() else None
    wheels = resolve(cache, frozen)
    if frozen and frozen != wheels:
        raise ValueError("lock mismatch")
    inventory(wheels)
    if frozen is None:
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(json.dumps(wheels, indent=2)+"\n", encoding="utf8")
    print(len(wheels), sum(w["size"] for w in wheels))
