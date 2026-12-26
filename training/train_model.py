"""
Train Fraud Detection Model + Log to MLflow
"""

import os
import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    average_precision_score, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from feature_engineering import engineer_features

# -------------------------------------------------
# Config
# -------------------------------------------------
DATA_PATH = "data/sample_transactions.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fraud_detection")

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print("Sample data not found. Generating...")
        from data.generate_transactions import generate
        generate()
    return pd.read_csv(path)

def train():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Shape: {df.shape} | Fraud rate: {df['is_fraud'].mean()*100:.2f}%")

    # Feature engineering
    df_feat, feature_cols = engineer_features(df)
    X = df_feat[feature_cols].fillna(0)
    y = df_feat["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Handle class imbalance
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE: {X_train_res.shape}")

    with mlflow.start_run(run_name="xgb_fraud_v1"):
        # --------------- XGBoost ---------------
        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight= (y_train == 0).sum() / (y_train == 1).sum(),
            random_state=42,
            eval_metric="aucpr",
            use_label_encoder=False,
        )

        model.fit(
            X_train_res, y_train_res,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        # Predictions
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.4).astype(int)   # tuned threshold

        # Metrics
        auc = roc_auc_score(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        report = classification_report(y_test, y_pred, output_dict=True)

        print("\n=== Classification Report ===")
        print(classification_report(y_test, y_pred))
        print(f"ROC-AUC : {auc:.4f}")
        print(f"PR-AUC  : {ap:.4f}")
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

        # Log to MLflow
        mlflow.log_params({
            "model_type": "XGBoost",
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.08,
            "threshold": 0.4,
            "features": feature_cols,
        })
        mlflow.log_metrics({
            "roc_auc": auc,
            "pr_auc": ap,
            "precision_fraud": report["1"]["precision"],
            "recall_fraud": report["1"]["recall"],
            "f1_fraud": report["1"]["f1-score"],
        })

        mlflow.xgboost.log_model(model, "model")
        mlflow.log_dict({"feature_columns": feature_cols}, "features.json")

        # Save locally for FastAPI
        joblib.dump({
            "model": model,
            "features": feature_cols,
            "threshold": 0.4,
        }, f"{MODEL_DIR}/fraud_model.joblib")

        print(f"\nModel saved → {MODEL_DIR}/fraud_model.joblib")
        print(f"MLflow run ID: {mlflow.active_run().info.run_id}")

if __name__ == "__main__":
    train()
