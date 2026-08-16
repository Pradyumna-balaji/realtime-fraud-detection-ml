"""
Generate realistic synthetic transaction data with fraud labels.
"""

import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker

fake = Faker()
random.seed(42)
np.random.seed(42)

OUTPUT = "data/sample_transactions.csv"
os.makedirs("data", exist_ok=True)

N_TRANSACTIONS = 10000
FRAUD_RATE = 0.03

MERCHANTS = [
    "electronics", "travel", "gambling", "crypto",
    "grocery", "restaurant", "fuel", "online_shopping", "other"
]

def generate():
    rows = []
    start = datetime(2024, 1, 1)

    for i in range(N_TRANSACTIONS):
        is_fraud = 1 if random.random() < FRAUD_RATE else 0
        amount = round(np.random.lognormal(mean=6.5, sigma=1.2), 2)
        if is_fraud:
            amount = round(amount * random.uniform(2.5, 8), 2)  # larger amounts

        hour = random.randint(0, 23)
        if is_fraud and random.random() > 0.4:
            hour = random.choice([0, 1, 2, 3, 4, 23])  # night

        merchant = random.choice(MERCHANTS)
        if is_fraud and random.random() > 0.5:
            merchant = random.choice(["gambling", "crypto", "travel"])

        distance = round(abs(np.random.normal(15, 40)), 1)
        if is_fraud and random.random() > 0.6:
            distance = round(random.uniform(150, 800), 1)

        rows.append({
            "transaction_id": f"TXN{i+1:08d}",
            "customer_id": f"CUST{random.randint(1, 800):05d}",
            "timestamp": (start + timedelta(minutes=random.randint(0, 525600))).isoformat(),
            "amount": amount,
            "merchant_category": merchant,
            "distance_from_home": distance,
            "previous_fraud_count": random.randint(0, 3) if is_fraud else random.randint(0, 1),
            "is_fraud": is_fraud,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT, index=False)
    print(f"Generated {len(df)} transactions → {OUTPUT}")
    print(f"Fraud rate: {df['is_fraud'].mean()*100:.2f}%")
    return df

if __name__ == "__main__":
    generate()
