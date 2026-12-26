"""
Feature Engineering for Fraud Detection
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

MERCHANT_RISK = {
    "electronics": 0.15,
    "travel": 0.25,
    "gambling": 0.45,
    "crypto": 0.50,
    "grocery": 0.05,
    "restaurant": 0.08,
    "fuel": 0.07,
    "online_shopping": 0.18,
    "other": 0.12,
}

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features from raw transaction data."""
    df = df.copy()

    # Time features
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["hour_of_day"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_night"] = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 5)).astype(int)

    # Amount features
    df["log_amount"] = np.log1p(df["amount"])
    df["amount_bin"] = pd.qcut(df["amount"], q=5, labels=False, duplicates="drop")

    # Merchant risk
    df["merchant_risk"] = df["merchant_category"].map(MERCHANT_RISK).fillna(0.12)

    # Distance features
    if "distance_from_home" in df.columns:
        df["high_distance"] = (df["distance_from_home"] > 100).astype(int)

    # Velocity feature (counts transactions in the preceding hour).
    if "customer_id" in df.columns and "timestamp" in df.columns:
        df["txn_count_1h"] = 1.0
        window = pd.Timedelta(hours=1)
        for _, group in df.groupby("customer_id", sort=False):
            times = group["timestamp"].sort_values()
            counts = []
            for timestamp in times:
                counts.append(((times >= timestamp - window) & (times <= timestamp)).sum())
            df.loc[times.index, "txn_count_1h"] = counts

    # Historical fraud (mock)
    if "previous_fraud_count" not in df.columns:
        df["previous_fraud_count"] = 0

    # Final feature list
    feature_cols = [
        "amount", "log_amount", "hour_of_day", "day_of_week", "is_weekend",
        "is_night", "merchant_risk", "distance_from_home", "high_distance",
        "previous_fraud_count"
    ]

    # Keep only existing columns
    available = [c for c in feature_cols if c in df.columns]
    return df, available
