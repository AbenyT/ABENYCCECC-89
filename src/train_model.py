"""
train_model.py
--------------
End-to-end credit score classification pipeline.

Steps:
  1. Load the data
  2. Quick exploration (prints summary)
  3. Preprocess (split features/target, train/test split, scale)
  4. Train a Random Forest classifier
  5. Evaluate (accuracy, classification report, confusion matrix)
  6. Save the trained model and a confusion-matrix plot

Run from the project root:
    python src/train_model.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # so it works without a screen / GUI
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

DATA_PATH = "data/credit_data.csv"
MODEL_PATH = "models/credit_model.joblib"
PLOT_PATH = "models/confusion_matrix.png"


def load_data():
    """Step 1: Load the dataset."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python src/generate_data.py` first."
        )
    return pd.read_csv(DATA_PATH)


def explore(df):
    """Step 2: A quick look at the data."""
    print("=" * 60)
    print("DATA OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    print("First few rows:")
    print(df.head(), "\n")
    print("Missing values per column:")
    print(df.isna().sum(), "\n")
    print("Target distribution (credit_score):")
    print(df["credit_score"].value_counts(), "\n")


def preprocess(df):
    """Step 3: Split into features (X) and target (y), then train/test, then scale."""
    X = df.drop(columns=["credit_score"])
    y = df["credit_score"]

    # 80% train, 20% test. stratify keeps class balance in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Scale features so they're on a comparable range.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns


def train(X_train, y_train):
    """Step 4: Train a Random Forest."""
    model = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test, feature_names):
    """Step 5: Evaluate and print results."""
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Accuracy: {acc:.3f}\n")
    print("Classification report:")
    print(classification_report(y_test, preds))

    # Which features mattered most?
    importances = pd.Series(
        model.feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    print("Feature importances (most → least important):")
    print(importances, "\n")

    # Step 6a: Save a confusion-matrix plot.
    cm = confusion_matrix(y_test, preds, labels=model.classes_)
    disp = ConfusionMatrixDisplay(cm, display_labels=model.classes_)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Credit Score — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=120)
    print(f"Saved confusion matrix plot to {PLOT_PATH}")

    return acc


def main():
    df = load_data()
    explore(df)
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)
    model = train(X_train, y_train)
    evaluate(model, X_test, y_test, feature_names)

    # Step 6b: Save the model + scaler together so it can be reused later.
    joblib.dump({"model": model, "scaler": scaler, "features": list(feature_names)},
                MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
