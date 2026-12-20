import json
import re
import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from .contract import PROTOCOL, Acceptance, Executor, Plan, digest, is_hex, require, validate_request
from .journal import Conflict, Forbidden, InputsMissing, Journal, Missing


def unique_fields(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs))
    return data


def create_app(*, path: Path, token: str, journal_id: str, plans: tuple[Plan, ...],
               grants: dict, executor: Executor, acceptance: Acceptance, staging=None, environment_probe=None) -> FastAPI:
    require(bool(re.fullmatch(r"[A-Za-z0-9._~+/-]{32,256}={0,2}", token)))
    queue = Journal(path, journal_id, plans, grants, executor, acceptance, staging=staging)
    first = plans[0]

    @asynccontextmanager
    async def lifespan(app):
        with queue.serve():
            yield

    async def authenticate(request: Request):
        values = request.headers.getlist("authorization")
        if len(values) != 1 or not secrets.compare_digest(values[0].encode(), b"Bearer " + token.encode()):
            raise HTTPException(401)
        if request.scope["query_string"]:
            raise HTTPException(400)
        if "job" in request.path_params and not is_hex(request.path_params["job"]):
            raise HTTPException(404)

    app = FastAPI(lifespan=lifespan, dependencies=[Depends(authenticate)], redirect_slashes=False,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.journal = queue  # local lifecycle only, never an HTTP capability

    async def error(request, exc):
        code = {Conflict: 409, Forbidden: 403, Missing: 404, RuntimeError: 503}.get(type(exc), 400)
        return JSONResponse({"error": "request rejected"}, status_code=code)

    for kind in (Conflict, Forbidden, Missing, RuntimeError, ValueError, RecursionError):
        app.add_exception_handler(kind, error)

    @app.get("/v1/health")
    def health():
        with queue.transaction():
            return dict(protocol=PROTOCOL, session_id=first.session_id, generation=first.generation,
                        journal_id=journal_id, ready=True)

    def pin(request, name, size=32):
        values = request.headers.getlist(name)
        require(len(values) == 1 and is_hex(values[0], size))
        return values[0]

    def absent(key, plan, nonce):
        return JSONResponse({"not_submitted": digest([journal_id, plan, key, nonce])},
                            status_code=412, headers={"Cache-Control": "no-store"})

    @app.get("/v1/inputs/health")
    def input_health(request: Request):
        key = pin(request, "idempotency-key")
        nonce = pin(request, "x-input-probe")
        plan = pin(request, "x-plan-sha256", 64)
        try:
            queue.check_inputs(key, plan, pin(request, "x-journal-id"))
        except InputsMissing:
            return absent(key, plan, nonce)
        return JSONResponse(dict(protocol=PROTOCOL, session_id=first.session_id, generation=first.generation,
                                 journal_id=journal_id, ready=True), headers={"Cache-Control": "no-store"})

    async def read_json(request):
        require(request.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json")
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > 1024:
                raise HTTPException(413)
            body.extend(part)
        return json.loads(body.decode("utf-8"), object_pairs_hook=unique_fields)

    if environment_probe is not None:
        require(first.role == "search")

        @app.post("/v1/environment")
        async def environment(request: Request):
            data = await read_json(request)
            require(type(data) is dict and is_hex(data.get("nonce")) and type(data.get("generation")) is int)
            identity = dict(session_id=first.session_id, generation=first.generation,
                            journal_id=journal_id, nonce=data["nonce"])
            require(data == identity)
            with queue.transaction():
                return dict(identity, environment=asdict(environment_probe()))

    @app.post("/v1/jobs")
    async def submit(request: Request):
        key = pin(request, "idempotency-key")
        nonce = pin(request, "x-input-probe") if "x-input-probe" in request.headers else None
        data = await read_json(request)
        validate_request(data)
        try:
            return queue.submit(key, data)
        except InputsMissing:
            if nonce is None:
                raise Conflict from None
            return absent(key, data["plan_sha256"], nonce)

    @app.get("/v1/jobs/{job}")
    def status(job: str):
        return queue.read(job)

    async def empty_body(request: Request):
        if request.headers.getlist("content-length") not in ([], ["0"]):
            raise HTTPException(400)
        async for chunk in request.stream():
            if chunk:
                raise HTTPException(400)

    @app.get("/v1/jobs/{job}/diagnostic", dependencies=[Depends(empty_body)])
    def diagnostic(job: str):
        return JSONResponse(queue.diagnostic(job), headers={"Cache-Control": "no-store"})

    @app.post("/v1/jobs/{job}/cancel")
    def cancel(job: str):
        return queue.read(job, cancel=True)

    @app.get("/v1/jobs/{job}/result")
    def result(job: str):
        return Response(queue.read(job, result=True), media_type="application/json")

    return app
