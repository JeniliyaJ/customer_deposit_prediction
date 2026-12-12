"""
FastAPI backend.

Run:  python -m uvicorn api:app --reload --port 8000
Docs: http://127.0.0.1:8000/docs
"""
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predictor import MODEL_PATH, Customer, Predictor

app = FastAPI(
    title="Bank Term Deposit Prediction API",
    version="1.0.0",
    description="Predicts how likely a bank customer is to subscribe to a term deposit "
                "(Portuguese bank marketing data). 'duration' is intentionally NOT used (data leakage).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = None
load_error = None
try:
    predictor = Predictor(MODEL_PATH)
except FileNotFoundError:
    load_error = "Model file not found. Run `python train_model.py` first."
except Exception as exc:  # pragma: no cover
    load_error = f"Could not load the model: {exc}"


def get_predictor() -> Predictor:
    if predictor is None:
        raise HTTPException(status_code=503, detail=load_error)
    return predictor


class BatchRequest(BaseModel):
    customers: List[Customer] = Field(min_length=1, max_length=5000)


@app.get("/")
def root():
    return {"service": "Bank Term Deposit Prediction API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    p = get_predictor()
    return {"status": "ok", "model": p.meta["model_name"], "threshold": p.threshold}


@app.get("/meta")
def meta():
    """Dropdown options, numeric ranges, test metrics, feature importance (UI idhai use pannum)."""
    return get_predictor().meta


@app.post("/predict")
def predict(customer: Customer):
    p = get_predictor()
    try:
        return p.predict([customer])[0]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/predict_batch")
def predict_batch(batch: BatchRequest):
    p = get_predictor()
    try:
        results = p.predict(batch.customers)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"count": len(results), "results": results}