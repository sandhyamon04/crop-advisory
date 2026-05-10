# -*- coding: utf-8 -*-
"""
train_model.py
==============
Generates a synthetic crop dataset from CROPS_PARAMS ranges and trains
a Random Forest classifier.

Usage:
    python src/train_model.py

Output:
    models/crop_model.pkl
    models/label_encoder.pkl
    models/scaler.pkl
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from knowledge_base import CROPS_PARAMS

FEATURES  = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
SAMPLES_PER_CROP = 500   # 500 × 22 crops = 11,000 rows


def generate_dataset(samples_per_crop: int = SAMPLES_PER_CROP) -> pd.DataFrame:
    """Build a synthetic tabular dataset from crop parameter ranges."""
    np.random.seed(42)
    rows = []
    for crop, r in CROPS_PARAMS.items():
        for _ in range(samples_per_crop):
            rows.append({
                "N":           np.random.uniform(*r["N"]),
                "P":           np.random.uniform(*r["P"]),
                "K":           np.random.uniform(*r["K"]),
                "temperature": np.random.uniform(*r["temp"]),
                "humidity":    np.random.uniform(*r["hum"]),
                "ph":          np.random.uniform(*r["ph"]),
                "rainfall":    np.random.uniform(*r["rain"]),
                "label":       crop,
            })
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)


def train(samples_per_crop: int = SAMPLES_PER_CROP):
    """Train model and save artefacts to models/."""
    print(f"🌱 Generating dataset ({samples_per_crop} samples/crop)…")
    df = generate_dataset(samples_per_crop)

    X = df[FEATURES]
    y = df["label"]

    le     = LabelEncoder()
    y_enc  = le.fit_transform(y)
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    print("🤖 Training Random Forest (500 trees)…")
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"✅ Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, model.predict(X_test), target_names=le.classes_))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model,  os.path.join(MODELS_DIR, "crop_model.pkl"))
    joblib.dump(le,     os.path.join(MODELS_DIR, "label_encoder.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    print(f"✅ Models saved to {MODELS_DIR}/")
    return model, le, scaler


if __name__ == "__main__":
    train()
