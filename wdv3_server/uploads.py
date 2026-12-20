"""Authenticated, single-stream original upload for an approved prepare plan."""
import asyncio
import hashlib
import os
import stat
import tempfile
import threading

from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response

from .contract import require
from .journal import Conflict, InputsMissing
from .manifest import MIB, Memory
from .runtime import check_file, check_space, private_directory, same_storage


class Uploads:
    def __init__(self, path, spec, available, timeout=60):
        self.plan = spec.plan.sha256
        self.entries = {e.ref: e for e in spec.entries if e.cdn_md5 is None}
        self.path = path
        self.available = available
        self.timeout = timeout
        self.lock = threading.Lock()
        self.closed = False
        private_directory(path)
        self.identity = same_storage(path.parent, path)

    def check_directory(self):
        require(same_storage(self.path.parent, self.path) == self.identity)

    def open(self, ref):
        require(self.closed and ref in self.entries)
        self.check_directory()
        path = self.path / ref
        require(not path.is_symlink() and path.is_file())
        stream = path.open("rb")
        try:
            check_file(self.path, stream, path)
            return stream
        except Exception:
            stream.close()
            raise

    def freeze(self):
        self.check_inputs(freeze=True)

    def check_inputs(self, *, freeze=False):
        # Called under Journal's submission lock. Never block the ASGI loop
        # waiting for a slow PUT whose next chunk needs that same loop.
        if not self.lock.acquire(blocking=False):
            raise Conflict
        try:
            self.check_directory()
            missing = False
            for ref, entry in self.entries.items():
                target = self.path / ref
                try:
                    info = target.lstat()
                except FileNotFoundError:
                    missing = True
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_size != entry.size:
                    raise Conflict
            if missing:
                raise InputsMissing
            if freeze:
                self.closed = True
        finally:
            self.lock.release()

    def recover(self, state):
        # Exclusive journal lock; no uploads accepted before lifespan startup.
        self.check_directory()
        for partial in self.path.glob("*.partial"):
            partial.unlink()
        if state == "queued":
            self.freeze()
        elif state is not None:
            self.cleanup()
        else:
            self.closed = False

    def cleanup(self):
        with self.lock:
            self.closed = True
            self.check_directory()
            for ref in self.entries:
                (self.path / ref).unlink(missing_ok=True)

    def install(self, app):
        app.add_api_route("/v1/inputs/{ref}", self.put, methods=["PUT"], status_code=204,
                          response_class=Response)

    async def put(self, ref: str, request: Request):
        if ref not in self.entries or request.headers.getlist("x-plan-sha256") != [self.plan]:
            raise HTTPException(403)
        entry = self.entries[ref]
        if request.headers.getlist("content-length") != [str(entry.size)]:
            raise HTTPException(413)
        if "transfer-encoding" in request.headers or "content-encoding" in request.headers:
            raise HTTPException(400)
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409)
        partial = None
        try:
            if self.closed:
                raise HTTPException(409)
            self.check_directory()
            self.available().admit(Memory(2 * MIB, 0))
            check_space(self.path, entry.size)
            size = 0
            sha = hashlib.sha256()
            async with asyncio.timeout(self.timeout):
                with tempfile.NamedTemporaryFile(dir=self.path, suffix=".partial", delete=False) as out:
                    partial = out.name
                    identity = check_file(self.path, out, partial)
                    async for block in request.stream():
                        size += len(block)
                        if size > entry.size:
                            raise HTTPException(413)
                        sha.update(block)
                        require(out.write(block) == len(block))
                    require(size == entry.size and sha.hexdigest() == entry.image_sha256)
                    out.flush()
                    os.fsync(out.fileno())
                self.check_directory()
                require(os.path.samestat(identity, os.stat(partial, follow_symlinks=False)))
                os.replace(partial, self.path / ref)
                partial = None
            return Response(status_code=204)
        except (TimeoutError, ClientDisconnect):
            raise HTTPException(408) from None
        except (MemoryError, OSError):
            raise HTTPException(503) from None
        finally:
            try:
                if partial:
                    self.check_directory()
                    os.unlink(partial)
            finally:
                self.lock.release()
