# Real-Time Fraud Detection & ML Platform

Streaming + batch ML platform that processes financial transactions in real time, engineers features, detects potentially fraudulent activity using XGBoost / Scikit-learn, tracks experiments with MLflow, and serves predictions via FastAPI.

## Architecture

```
Transactions (Kafka)
       ↓
PySpark Structured Streaming (feature engineering)
       ↓
Feature Store / Online features
       ↓
XGBoost / Sklearn Model (batch trained + online scoring)
       ↓
MLflow (experiment tracking + model registry)
       ↓
FastAPI (prediction service)
       ↓
Alerting / Dashboard
```

## Tech Stack
- **Python**, **Kafka**, **PySpark Streaming**
- **Scikit-learn**, **XGBoost**
- **MLflow**
- **FastAPI** + **Uvicorn**
- **Docker**
- **AWS** (S3 / optional)

## Project Structure
```
fraud_detection_platform/
├── streaming/
│   └── spark_streaming_job.py
├── training/
│   ├── train_model.py
│   └── feature_engineering.py
├── api/
│   └── main.py
├── mlflow/
├── data/
│   └── sample_transactions.csv
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate sample data
python data/generate_transactions.py

# 3. Train model + log to MLflow
python training/train_model.py

# 4. Start FastAPI
uvicorn api.main:app --reload --port 8000

# 5. (Optional) Start Kafka + Spark streaming
docker-compose up -d
spark-submit streaming/spark_streaming_job.py
```

## API Endpoints

| Method | Endpoint              | Description                  |
|--------|-----------------------|------------------------------|
| GET    | `/health`             | Health check                 |
| POST   | `/predict`            | Single transaction score     |
| POST   | `/predict/batch`      | Batch scoring                |
| GET    | `/model/info`         | Current model metadata       |

## Example Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN123",
    "amount": 45000,
    "merchant_category": "electronics",
    "hour_of_day": 2,
    "is_weekend": 0,
    "distance_from_home": 120.5,
    "previous_fraud_count": 0
  }'
```

## Model Features
- Amount, hour of day, day of week
- Merchant category risk score
- Distance from home / last transaction
- Velocity features (transactions in last 1h / 24h)
- Historical fraud rate of customer

---
**Author**: Pradyumna Balaji Akkaldevi  
**Target Roles**: ML Engineer / Data Engineer
