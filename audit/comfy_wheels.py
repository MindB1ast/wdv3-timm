"""Convert a Linux pip --report into a reviewable lock using only PyPI metadata."""
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen

from .comfy_lease import Blocked, inventory


def build(report, licenses, metadata):
    wheels = []
    for row in report["install"]:
        name, version = (row["metadata"][k] for k in ("name", "version"))
        if not all(re.fullmatch(r"[\w.+-]+", s) for s in (name, version)):
            raise Blocked("Unsupported distribution")
        info = row["download_info"]
        sha = info["archive_info"]["hashes"]["sha256"]
        release = metadata(name, version)
        item, = [f for f in release["urls"] if f["digests"]["sha256"] == sha
                 and not f["yanked"] and f["url"] == info["url"]]
        license_name = licenses.get(name) or release["info"].get("license_expression")
        if not license_name:
            raise Blocked(f"Review license for {name}=={version}")
        wheels.append(dict(name=item["filename"], size=item["size"], sha256=sha,
                           url=item["url"], license=license_name))
    inventory(wheels)
    return wheels


def pypi(name, version):
    with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=20) as response:
        return json.load(response)


if __name__ == "__main__":
    report, licenses = (json.loads(Path(p).read_text("utf8")) for p in sys.argv[1:])
    print(json.dumps(build(report, licenses, pypi), indent=2))
