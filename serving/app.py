"""FastAPI online scoring service.   Run: uvicorn serving.app:app --port 8000"""
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.inference import load_bundle, score_frame
from serving.schemas import ChurnPredictionRequest, ChurnPredictionResponse, HealthResponse
from src.heuristic import HEURISTIC_NAME, HEURISTIC_THRESHOLD

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("churn.api")


def create_app(force_degraded: bool | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        forced = force_degraded if force_degraded is not None else os.getenv("CHURN_FORCE_DEGRADED") == "1"
        app.state.forced = forced
        app.state.bundle = None if forced else load_bundle()
        app.state.stats = {"requests": 0, "errors_422": 0, "errors_5xx": 0, "fallbacks": 0}
        app.state.lat = deque(maxlen=5000)
        log.info("startup: model=%s forced_degraded=%s",
                 app.state.bundle["model_name"] if app.state.bundle else HEURISTIC_NAME, forced)
        yield

    app = FastAPI(title="ChurnGuard ML", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(request: Request, exc: RequestValidationError):
        request.app.state.stats["errors_422"] += 1
        errs = [{"field": ".".join(str(x) for x in e["loc"][1:]), "problem": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": "invalid payload", "errors": errs})

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        b = request.app.state.bundle
        if b is None:
            return HealthResponse(status="degraded", model=HEURISTIC_NAME, threshold=HEURISTIC_THRESHOLD,
                                  fallback_active=True,
                                  detail="forced" if request.app.state.forced else "model artifact unavailable")
        return HealthResponse(status="healthy", model=b["model_name"], threshold=float(b["threshold"]),
                              fallback_active=False)

    @app.post("/predict", response_model=ChurnPredictionResponse)
    def predict(req: ChurnPredictionRequest, request: Request):
        t0 = time.perf_counter()
        st = request.app.state
        st.stats["requests"] += 1
        try:
            r = score_frame(st.bundle, pd.DataFrame([req.model_dump()]), force_fallback=st.bundle is None)
        except Exception:  # noqa: BLE001 - last-resort guard
            st.stats["errors_5xx"] += 1
            log.exception("unrecoverable scoring failure")
            return JSONResponse(status_code=503, content={"detail": "scoring unavailable, retry later"})
        if r["used_fallback"]:
            st.stats["fallbacks"] += 1
        ms = (time.perf_counter() - t0) * 1000
        st.lat.append(ms)
        return ChurnPredictionResponse(
            subscriber_id=req.subscriber_id, churn_probability=round(float(r["proba"][0]), 6),
            predicted_churn=bool(r["predicted"][0]), risk_tier=str(r["tier"][0]), model_used=r["model_used"],
            used_fallback=r["used_fallback"], fallback_reason=r["reason"], latency_ms=round(ms, 3))

    @app.get("/metrics")
    def metrics(request: Request):
        s, lat = request.app.state.stats, list(request.app.state.lat)
        pct = {f"p{q}": round(float(np.percentile(lat, q)), 3) for q in (50, 95, 99)} if lat else {}
        n = max(s["requests"], 1)
        return {**s, "fallback_rate": s["fallbacks"] / n, "error_rate_5xx": s["errors_5xx"] / n,
                "server_side_latency_ms": pct}

    return app


app = create_app()
