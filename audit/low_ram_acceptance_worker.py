"""Real stage worker guard for the 4.1 acceptance YOLO-only branch.

The acceptance runner may not start Huge or SAM.  This module delegates to
the real ``Scripts.stage_worker`` and uses the real model loaders, but refuses
any request whose group loader is not the explicitly allowed ``yolo`` branch.
It is a test harness; production behavior is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from Scripts import stage_worker
from Scripts.artifact_store import canonical_bytes


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("Usage: python -m audit.low_ram_acceptance_worker request.json")
    request = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    loader = (request.get("group") or {}).get("loader")
    if loader != "yolo":
        message = f"acceptance guard refused group loader {loader!r}"
        sys.stderr.write(message + "\n")
        return 2
    report = stage_worker.run_request(request, hooks=None)
    sys.stdout.write(canonical_bytes(report).decode("utf-8") + "\n")
    sys.stdout.flush()
    if report.get("complete") and report.get("ok", True) and not report.get("failure"):
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
