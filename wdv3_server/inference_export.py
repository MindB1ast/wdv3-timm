"""Operator reads on the same authenticated single-plan FastAPI application."""
import hashlib
import json
import os
from pathlib import Path
import struct
import zlib

from .contract import require

BLOCK = 64 * 1024
FRAME = struct.Struct(">QII32s")
MEDIA = "application/vnd.wdv3.archive-v1"


def blocks(path, size, offset):
    with path.open("rb") as stream:
        require(os.fstat(stream.fileno()).st_size == size)
        stream.seek(offset)
        while offset < size:
            length = min(BLOCK, size - offset)
            raw = stream.read(length)
            require(len(raw) == length)
            encoded = zlib.compress(raw, 1)
            yield FRAME.pack(offset, length, len(encoded), hashlib.sha256(raw).digest()) + encoded
            offset += length


class Export:
    def __init__(self, spec, directory, journal, notify):
        self.spec = spec
        self.path = Path(directory) / (spec.plan.sha256 + ".jsonl")
        self.journal = journal
        self.notify = notify
        self.first = None

    def event(self, row):
        if self.first is None:
            require(row["ref"] == self.spec.entries[0].ref)
            self.first = dict(row)
        if self.notify:
            self.notify(row)

    def install(self, app):
        from fastapi import HTTPException, Request
        from fastapi.responses import StreamingResponse

        # Reuse the journal-backed handlers, including their conflict and
        # missing-journal checks. No second SQLite connection to the pod.
        endpoints = {r.path: r.endpoint for r in app.routes}
        status = endpoints["/v1/jobs/{job}"]
        result = endpoints["/v1/jobs/{job}/result"]
        plan = self.spec.plan.sha256

        if self.spec.plan.role == "tag":
            @app.get("/v1/jobs/{job}/first-caption")
            def first_caption(job: str):
                current = status(job)
                if current["state"] not in ("running", "completed") or self.first is None:
                    raise HTTPException(409)
                return dict(job_id=job, journal_id=self.journal, plan_sha256=plan, **self.first)

        @app.get("/v1/jobs/{job}/archive")
        def archive(job: str, request: Request):
            envelope = json.loads(result(job).body)
            link = envelope["result"]
            require(envelope["job_id"] == job and envelope["plan_sha256"] == plan == link["archive"])
            for name, value in (("x-plan-sha256", plan), ("x-journal-id", self.journal),
                                ("x-archive-sha256", link["sha256"])):
                require(request.headers.getlist(name) == [value])
            offsets = request.headers.getlist("x-archive-offset")
            require(len(offsets) == 1 and offsets[0].isascii() and offsets[0].isdecimal())
            offset = int(offsets[0])
            require(0 <= offset < link["size"] and offset % BLOCK == 0)
            require(not self.path.is_symlink() and self.path.is_file())
            return StreamingResponse(blocks(self.path, link["size"], offset), media_type=MEDIA,
                                     headers={"Cache-Control": "no-store"})
