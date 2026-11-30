"""FastAPI service: GET /health, GET /ready, GET /model-info, POST /predict."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.predictor import ChurnModel
from app.schemas import HealthResponse, PredictionRequest, PredictionResponse, ReadyResponse

API_VERSION = "1.0.0"
logging.basicConfig(
    level=get_settings().log_level,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("churn-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        app.state.model = ChurnModel.load(settings.model_path, settings.metadata_path)
    except Exception:  # keep the process alive so /health works and /ready reports the problem
        logger.exception("Model failed to load; /ready and /predict will return 503")
        app.state.model = None
    yield


app = FastAPI(
    title="Churn Prediction API",
    version=API_VERSION,
    description=(
        "Deployment capstone. Serves a demo churn model trained on synthetic data - "
        "not a validated production model."
    ),
    lifespan=lifespan,
)


def get_model(request: Request) -> ChurnModel:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return model


# ---------------------------------------------------------------- middleware
@app.middleware("http")
async def guard_and_log(request: Request, call_next):
    """Enforce a request-size limit and log one line per request (never the payload)."""
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()

    if request.method in {"POST", "PUT", "PATCH"}:
        raw_length = request.headers.get("content-length")
        if raw_length is None:
            return JSONResponse({"detail": "Content-Length header required"}, status_code=411)
        try:
            length = int(raw_length)
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length header"}, status_code=400)
        if length > get_settings().max_body_bytes:
            logger.warning("rid=%s rejected oversize body (%d bytes)", request_id, length)
            return JSONResponse({"detail": "Request body too large"}, status_code=413)

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("rid=%s %s %s unhandled error", request_id, request.method, request.url.path)
        raise
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info("rid=%s %s %s -> %d (%.1f ms)", request_id, request.method, request.url.path,
                response.status_code, elapsed_ms)
    return response


# ---------------------------------------------------------- error handling
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Return field-level errors without echoing the submitted values back."""
    errors = [
        {
            "field": ".".join(str(p) for p in err["loc"] if p != "body") or "body",
            "message": err["msg"],
            "type": err["type"],
        }
        for err in exc.errors()
    ]
    return JSONResponse({"detail": "Invalid request payload", "errors": errors}, status_code=422)


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    return JSONResponse({"detail": "Internal server error"}, status_code=500)


# ------------------------------------------------------------------ routes
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    """Liveness: the process is up. Used by the cloud platform's health check."""
    return {"status": "ok"}


@app.get("/ready", response_model=ReadyResponse, tags=["ops"])
def ready(model: ChurnModel = Depends(get_model)):
    """Readiness: the model is loaded and can serve predictions."""
    return {"status": "ready", "model_version": model.version}


@app.get("/model-info", tags=["ops"])
def model_info(model: ChurnModel = Depends(get_model)):
    """Model provenance: version, training date, features, metrics, artifact checksum."""
    return model.info()


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(body: PredictionRequest, model: ChurnModel = Depends(get_model)):
    try:
        return model.predict(body.tenure_months, body.monthly_charges_usd)
    except ValueError as exc:  # should be unreachable after schema validation
        raise HTTPException(status_code=422, detail=str(exc)) from exc
