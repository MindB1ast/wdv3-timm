import json
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .catalog import Catalog
from .changes import changes
from .gallery import gallery
from .history import history
from .library import library
from .migrations import preflight


def create_app(data: Path, models=None, instance=None):
    preflight(Path(data).resolve())
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    cat = Catalog(data)
    library(app, cat, models)
    gallery(app, cat)
    history(app, cat)
    changes(app, cat)

    @app.exception_handler(ValueError)
    @app.exception_handler(OSError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, 409)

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
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/api/health")
    def health():
        return {"ok": True, **({"instance": instance} if instance else {})}

    dist = Path(__file__).with_name("dist")
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
