import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .authoring import authoring
from .catalog import Catalog
from .changes import changes
from .comparative import comparative
from .direct import direct
from .gallery import gallery
from .generation import generation
from .history import history
from .horde import Horde
from .impact import Assessment, configure
from .journal import journal
from .library import library
from .lineage import provenance
from .migrations import preflight
from .dot_research_api import dot_research_routes
from .dot_research_visual_api import dot_research_visual_routes
from .optimizer_activation import optimizer_activation_routes
from .optimizer_api import OptimizerAccess
from .optimizer_data import AccessDenied
from .optimizer_review import optimizer_review
from .primary import primary
from .region_jobs import RegionJobs
from .tag_jobs import TagJobs


def create_app(data: Path, models=None, instance=None):
    preflight(Path(data).resolve())
    cat = Catalog(data)
    horde = Horde(cat.data, cat)
    tags = TagJobs(cat)

    @asynccontextmanager
    async def lifespan(app):
        async with horde.lifespan(app), tags.lifespan(app):
            yield

    app = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    app.state.horde = horde
    horde.routes(app)
    app.state.tag_jobs = tags
    library(app, cat, models)
    configure(app, cat, app.state.kb)
    gallery(app, cat)
    history(app, cat)
    authoring(app, cat)
    primary(app, cat)
    RegionJobs(cat).routes(app)
    changes(app, cat)
    journal(app, cat)
    direct(app, cat)
    generation(app, cat, horde)
    comparative(app, cat)
    optimizer = OptimizerAccess(cat)
    tags.routes(app, optimizer=optimizer)
    optimizer.routes(app)
    dot_research_routes(app, cat, optimizer)
    dot_research_visual_routes(app, cat, optimizer)
    optimizer_activation_routes(app, cat, optimizer)
    optimizer_review(app, cat)

    @app.get("/api/provenance/{image}")
    def origin(image: int, version: int = 0, scope: str | None = None):
        with cat.open() as db, app.state.kb.open() as kdb:
            db.execute("BEGIN")
            assessment = Assessment(db, kdb)
            report = provenance(db, image, version, assessment.methods, scope)
            return report | assessment.report(report["bindings"], report["version"])

    @app.exception_handler(ValueError)
    @app.exception_handler(OSError)
    async def invalid(request, error):
        if request.url.path.startswith("/api/tag-jobs"):
            return JSONResponse({"detail": "Не удалось сверить журнал заданий"}, 503)
        if getattr(request.state, "optimizer_role", None) == "agent":
            return JSONResponse({"detail": "Операция недоступна с текущими входами"}, 409)
        return JSONResponse({"detail": str(error)}, 409)

    @app.exception_handler(AccessDenied)
    async def denied(request, error):
        return JSONResponse({"detail": "Доступ к операции или запуску недоступен"}, 403)

    @app.exception_handler(RequestValidationError)
    async def malformed(request, error):
        from fastapi.exception_handlers import request_validation_exception_handler
        if (request.url.path.startswith("/api/tag-jobs")
                or getattr(request.state, "optimizer_role", None) == "agent"):
            return JSONResponse({"detail": "Недопустимый формат запроса"}, 422)
        return await request_validation_exception_handler(request, error)

    @app.get("/api/roots")
    def roots():
        with cat.open() as db:
            return {
                "progress": cat.progress,
                "roots": [
                    dict(dict(r), issues=json.loads(r["issues"]))
                    for r in db.execute("""SELECT roots.*,(SELECT count(*) FROM images
                    WHERE root=roots.id AND present) AS count FROM roots""")
                ],
            }

    @app.post("/api/roots")
    def register(path: str, ro: bool = True):
        return cat.register(path, ro)

    @app.post("/api/scan")
    def scan(root: int):
        cat.scan(root)
        return roots()

    @app.middleware("http")
    async def local(request: Request, call_next):
        if not optimizer.protect(request):
            return JSONResponse({"detail": "Доступ к операции недоступен"}, 403)
        if (
            request.method not in ("GET", "HEAD")
            and request.headers.get("origin") != f"http://{request.headers['host']}"
        ):
            return JSONResponse({"detail": "Недопустимый источник"}, 403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
        )
        response.headers["Content-Security-Policy"] += "; img-src 'self' data:"
        if optimizer.config is not None or request.url.path.startswith("/api/tag-"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/api/health")
    def health():
        return {"ok": True, **({"instance": instance} if instance else {})}

    dist = Path(__file__).with_name("dist")
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
