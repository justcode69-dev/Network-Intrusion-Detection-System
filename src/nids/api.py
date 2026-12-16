"""Prediction API. Run with: uvicorn nids.api:app"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from nids.schema import FEATURES, Health, Prediction, PredictRequest, PredictResponse
from nids.serving import load_model, model_path

BENIGN = "BENIGN"
MAX_ERRORS = 20


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = model_path()
    app.state.model = load_model(path)
    app.state.model_name = path.stem
    yield


app = FastAPI(title="Network Intrusion Detection API", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    """Like FastAPI's own answer, but without echoing the input.

    The echo would crash on NaN and Infinity, which JSON cannot encode.
    """
    errors = [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]
    return JSONResponse({"detail": errors[:MAX_ERRORS], "error_count": len(errors)}, 422)


@app.get("/health")
def health(request: Request) -> Health:
    state = request.app.state
    return Health(status="ok", model=state.model_name, classes=list(state.model.classes_))


@app.post("/predict")
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    state = request.app.state
    x = pd.DataFrame([f.model_dump(by_alias=True) for f in body.flows], columns=FEATURES)
    probabilities = state.model.predict_proba(x)
    labels = state.model.classes_[probabilities.argmax(axis=1)]
    return PredictResponse(
        model=state.model_name,
        predictions=[
            Prediction(label=label, is_attack=label != BENIGN, confidence=float(confidence))
            for label, confidence in zip(labels, probabilities.max(axis=1), strict=True)
        ],
    )
