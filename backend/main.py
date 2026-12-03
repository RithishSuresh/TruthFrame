"""FastAPI application entrypoint for TruthFrame AI."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Support running either `uvicorn backend.main:app` from repo root or `uvicorn main:app` from backend/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.core.config import (
    APP_DESCRIPTION,
    APP_TITLE,
    APP_VERSION,
    CORS_ORIGINS,
    DB_PATH,
    EVALUATION_METRICS_PATH,
    MODEL_PATH,
)
from backend.core.logging_config import logger
from backend.db.database import init_db
from backend.routers import analysis, evaluation, health, history, reports
from backend.services.model_service import TruthFrameModelService


def create_app(
    model_service: TruthFrameModelService | None = None,
    db_path: Path = DB_PATH,
    evaluation_path: Path = EVALUATION_METRICS_PATH,
    load_model_on_startup: bool = True,
) -> FastAPI:
    """Construct and configure the TruthFrame AI FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        init_db(application.state.db_path)
        if load_model_on_startup and not application.state.model_service.is_loaded:
            application.state.model_service.load()
        yield

    application = FastAPI(
        title=APP_TITLE,
        description=APP_DESCRIPTION,
        version=APP_VERSION,
        lifespan=lifespan,
    )

    application.state.model_service = model_service or TruthFrameModelService(MODEL_PATH)
    application.state.db_path = Path(db_path)
    application.state.evaluation_path = Path(evaluation_path)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred."},
        )

    application.include_router(health.router)
    application.include_router(analysis.router)
    application.include_router(history.router)
    application.include_router(reports.router)
    application.include_router(evaluation.router)

    return application


app = create_app()
