"""
FastAPI Prediction Service for Fraud Detection
"""

import os
import joblib
import numpy as np
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from datetime import datetime

# -------------------------------------------------
# Load model at startup
# -------------------------------------------------
MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_model.joblib")

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring service",
    version="1.0.0",
)

model_bundle = None

@app.on_event("startup")
def load_model():
    global model_bundle
    if not os.path.exists(MODEL_PATH):
        print(
            f"Model not found at {MODEL_PATH}. "
            "Run `python training/train_model.py` first."
        )
        return
    model_bundle = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    print(f"Features: {model_bundle['features']}")

# -------------------------------------------------
# Schemas
# -------------------------------------------------
class Transaction(BaseModel):
    transaction_id: str
    amount: float = Field(..., gt=0)
    merchant_category: str = "other"
    hour_of_day: int = Field(..., ge=0, le=23)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)
    is_weekend: Optional[int] = Field(None, ge=0, le=1)
    distance_from_home: float = 0.0
    previous_fraud_count: int = 0

class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    model_threshold: float
    scored_at: str

class BatchRequest(BaseModel):
    transactions: List[Transaction]

# -------------------------------------------------
# Feature builder (must match training)
# -------------------------------------------------
MERCHANT_RISK = {
    "electronics": 0.15, "travel": 0.25, "gambling": 0.45,
    "crypto": 0.50, "grocery": 0.05, "restaurant": 0.08,
    "fuel": 0.07, "online_shopping": 0.18, "other": 0.12,
}

def build_features(txn: Transaction) -> np.ndarray:
    is_weekend = txn.is_weekend if txn.is_weekend is not None else (1 if (txn.day_of_week or 0) >= 5 else 0)
    is_night = 1 if txn.hour_of_day >= 22 or txn.hour_of_day <= 5 else 0
    merchant_risk = MERCHANT_RISK.get(txn.merchant_category.lower(), 0.12)
    high_distance = 1 if txn.distance_from_home > 100 else 0
    log_amount = np.log1p(txn.amount)

    # Order must match training feature_cols
    features = [
        txn.amount,
        log_amount,
        txn.hour_of_day,
        txn.day_of_week if txn.day_of_week is not None else 0,
        is_weekend,
        is_night,
        merchant_risk,
        txn.distance_from_home,
        high_distance,
        txn.previous_fraud_count,
    ]
    return np.array(features).reshape(1, -1)

def risk_level(prob: float) -> str:
    if prob >= 0.8:
        return "CRITICAL"
    if prob >= 0.5:
        return "HIGH"
    if prob >= 0.3:
        return "MEDIUM"
    return "LOW"

# -------------------------------------------------
# Endpoints
# -------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model_bundle is not None,
        "timestamp": datetime.utcnow().isoformat(),
    }

@app.get("/model/info")
def model_info():
    if model_bundle is None:
        raise HTTPException(500, "Model not loaded")
    return {
        "features": model_bundle["features"],
        "threshold": model_bundle["threshold"],
        "model_type": type(model_bundle["model"]).__name__,
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    if model_bundle is None:
        raise HTTPException(500, "Model not loaded")

    X = build_features(txn)
    # Align columns if needed (simple version assumes order match)
    prob = float(model_bundle["model"].predict_proba(X)[0, 1])
    threshold = model_bundle["threshold"]
    is_fraud = prob >= threshold

    return PredictionResponse(
        transaction_id=txn.transaction_id,
        fraud_probability=round(prob, 4),
        is_fraud=is_fraud,
        risk_level=risk_level(prob),
        model_threshold=threshold,
        scored_at=datetime.utcnow().isoformat(),
    )

@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    results = [predict(t) for t in req.transactions]
    return {"predictions": results, "count": len(results)}
