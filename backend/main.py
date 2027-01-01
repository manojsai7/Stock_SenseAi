import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from backend.core.config import settings
from backend.api.health_routes import router as health_router
from backend.api.stock_routes import router as stock_router
from backend.api.prediction_routes import router as prediction_router
from backend.api.research_routes import router as research_router

from contextlib import asynccontextmanager
import logging
from backend.services.model_registry import model_registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("stocksense")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[STARTUP] Initializing StockSense AI Production Backend...")
    logger.info(f"[STARTUP] Supported Stocks: {settings.SUPPORTED_STOCKS}")
    logger.info(f"[STARTUP] Prediction Pipeline Version: {settings.PREDICTION_PIPELINE_VERSION}")
    lazy_load = os.getenv("LAZY_LOAD_MODELS", "true").strip().lower() in {"1", "true", "yes"}
    if lazy_load:
        logger.info("[STARTUP] LAZY_LOAD_MODELS=true: skipping eager startup warming to minimize RAM.")
    else:
        try:
            warmed = model_registry.warm_all()
            logger.info(f"[STARTUP] Pre-warmed legacy model artifacts: {warmed}")
            if settings.PREDICTION_PIPELINE_VERSION == settings.PIPELINE_STATIONARY_V1:
                warmed_stationary = model_registry.warm_stationary()
                logger.info(f"[STARTUP] Pre-warmed stationary model artifacts: {warmed_stationary}")
        except Exception as e:
            logger.warning(f"[STARTUP] Model warming notice: {e}")

    # Launch non-blocking background shadow evaluation worker
    import asyncio
    shadow_task = (asyncio.create_task(_background_daily_shadow_task())
                   if os.getenv("RUN_SHADOW_WORKER") == "1" else None)

    try:
        yield
    finally:
        if shadow_task:
            shadow_task.cancel()
            try:
                await shadow_task
            except asyncio.CancelledError:
                pass
        logger.info("[SHUTDOWN] Shutting down StockSense AI Backend...")


async def _background_daily_shadow_task():
    """
    Background worker that runs daily prospective shadow evaluation inside the container.
    Periodically checks if the market session has closed and evaluations are needed.
    """
    import asyncio
    from scripts.run_daily_shadow_evaluation import run_daily_shadow_evaluation
    # Wait 45 seconds after server startup to allow full initialisation
    await asyncio.sleep(45)
    while True:
        try:
            exit_code = await asyncio.to_thread(run_daily_shadow_evaluation, "RELIANCE.NS", False)
            logger.info(f"[DAILY-SHADOW-BACKGROUND] Evaluation check completed with code: {exit_code}")
        except asyncio.CancelledError:
            break
        except Exception as err:
            logger.warning(f"[DAILY-SHADOW-BACKGROUND] Check notice: {err}")
        try:
            await asyncio.sleep(1800)  # Check every 30 minutes
        except asyncio.CancelledError:
            break


app = FastAPI(
    title=settings.PROJECT_NAME,
    description="StockSense AI: Deep Learning-Based Stock Price Prediction Using CNN-LSTM Architecture",
    version="1.0.0",
    lifespan=lifespan
)

@app.middleware("http")
async def request_time(request, call_next):
    import time
    start = time.monotonic()
    response = await call_next(request)
    ms = (time.monotonic()-start)*1000
    response.headers["Server-Timing"] = f"api;dur={ms:.1f}"
    logger.info("path=%s status=%d duration_ms=%.1f", request.url.path, response.status_code, ms)
    return response

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Routers
app.include_router(health_router, prefix=settings.API_V1_PREFIX)
app.include_router(health_router, prefix="/api/system")
app.include_router(stock_router, prefix=settings.API_V1_PREFIX)
app.include_router(prediction_router, prefix=settings.API_V1_PREFIX)
app.include_router(research_router, prefix=settings.API_V1_PREFIX)
from backend.api.market_routes import router as market_router
app.include_router(market_router, prefix=settings.API_V1_PREFIX)


# Serve Frontend static build if it exists
PROJECT_ROOT = Path(__file__).resolve().parent.parent
frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if not frontend_dist.exists():
    frontend_dist = Path("frontend/dist")

if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
else:
    @app.get("/")
    def index():
        return {
            "project": "StockSense AI",
            "message": "Backend API is active. Access docs at /docs or run frontend dev server.",
            "endpoints": {
                "health": "/api/system/health",
                "ready": "/api/system/ready",
                "stocks_search": "/api/stocks/search",
                "stock_info": "/api/stocks/{symbol}/info",
                "stock_quote": "/api/stocks/{symbol}/quote",
                "stock_history": "/api/stocks/{symbol}/history",
                "prediction": "/api/predict/{symbol}",
                "benchmark": "/api/benchmark/experiments"
            }
        }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", settings.PORT))
    host = os.getenv("HOST", "0.0.0.0")
    logger.info(f"Starting StockSense AI server on {host}:{port}")
    uvicorn.run("backend.main:app", host=host, port=port, reload=(settings.ENVIRONMENT == "development"))

