"""
demo/app.py
ZebraID Biometric Platform — Web Application Gateway & API Server.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from zebraid.api.deps import engine
from zebraid.api.router import api_router
from zebraid.api.routes.health import health_check
from zebraid.api.routes.identification import identify_zebra
from zebraid.config import settings

# ── Logging ───────────────────────────────────────────────────────────────────
logger = logging.getLogger("zebraid.coordinator")


# ── Application Factory & Lifespan ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes models and resources on startup with instant non-blocking port binding."""
    import asyncio
    logger.info(f"ZebraID Coordinator ready on {settings.host}:{settings.port}")
    asyncio.create_task(asyncio.to_thread(engine.initialize))
    yield
    logger.info("ZebraID Coordinator shutting down.")


def create_app() -> FastAPI:
    """Creates and configures the FastAPI web application."""
    application = FastAPI(
        title="ZebraID Biometric Platform",
        description="Zero-Knowledge Stripe Biometric Re-Identification and Federated Conservation Registry",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS Middleware
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Static & Template Mounting
    base_path = Path(__file__).resolve().parent
    templates_dir = base_path / "templates"
    static_dir = base_path / "static"
    static_dir.mkdir(exist_ok=True)

    templates = Jinja2Templates(directory=str(templates_dir))
    application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    demo_data_dir = base_path.parent / "demo_data"
    if demo_data_dir.exists():
        application.mount("/demo_data", StaticFiles(directory=str(demo_data_dir)), name="demo_data")

    # Web Dashboard View
    @application.get("/", response_class=HTMLResponse, summary="Coordinator Dashboard", include_in_schema=False)
    async def index(request: Request):
        return templates.TemplateResponse(request=request, name="index.html")

    @application.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        fav = static_dir / "favicon.png"
        if fav.exists():
            return FileResponse(str(fav), media_type="image/png")
        return JSONResponse({"error": "not found"}, status_code=404)

    # Mount Master API Router
    application.include_router(api_router)

    return application


app = create_app()


# ── Compatibility Aliases for Test Suite ──────────────────────────────────────
async def health():
    return (await health_check(engine=engine)).model_dump()


async def identify(file: UploadFile, query_org_b: bool = False):
    return await identify_zebra(file=file, query_org_b=query_org_b, engine=engine)


# ── Standalone CLI Runner ────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="ZebraID Coordinator Server")
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    uvicorn.run(
        "demo.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
