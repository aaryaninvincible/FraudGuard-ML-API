"""
FraudGuard AI — Main FastAPI Application Entry Point.
Initializes lifespan events, CORS policies, static assets mounting, and API v1 routes.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.core.config import settings
from app.api.v1.endpoints import router as api_v1_router
from app.services.predictor import predictor_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup validation
    print(f"[*] Starting {settings.PROJECT_NAME} v{settings.VERSION}")
    if predictor_service.is_loaded:
        print(f"[*] Model successfully loaded from: {settings.MODEL_PATH}")
    else:
        print("[!] Warning: Model failed to load.")
    yield
    print(f"[*] Shutting down {settings.PROJECT_NAME}")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=settings.DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/api/v1/openapi.json",
    lifespan=lifespan
)

# CORS configuration for cross-origin integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API Routers
app.include_router(api_v1_router, prefix=settings.API_V1_STR, tags=["Fraud Risk & Inference"])

# Static Files Mounting
static_dir = os.path.join(settings.BASE_DIR, "app", "static")
assets_dir = os.path.join(settings.BASE_DIR, "docs", "assets")

if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

if os.path.exists(assets_dir):
    app.mount("/docs/assets", StaticFiles(directory=assets_dir), name="assets")


@app.get("/", include_in_schema=False)
def serve_dashboard():
    """Serves the interactive live inference and risk analytics showcase."""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": f"{settings.PROJECT_NAME} API Online", "docs": "/docs"}


@app.get("/demo", include_in_schema=False)
def serve_demo_alias():
    return serve_dashboard()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
