"""
predict.py
----------
Load the saved model and predict the credit score for a single customer.

Run from the project root after training:
    python src/predict.py
"""

import joblib
import pandas as pd

MODEL_PATH = "models/credit_model.joblib"


def predict_one(customer: dict) -> str:
    bundle = joblib.load(MODEL_PATH)
    model, scaler, features = bundle["model"], bundle["scaler"], bundle["features"]

    # Put the customer's values in the exact column order the model expects.
    row = pd.DataFrame([customer])[features]
    scaled = scaler.transform(row)
    return model.predict(scaled)[0]


if __name__ == "__main__":
    example = {
        "age": 35,
        "monthly_income": 4200,
        "num_credit_lines": 3,
        "late_payments": 0,
        "credit_utilization": 0.2,
        "credit_history_years": 10,
        "outstanding_debt": 3000,
    }
    result = predict_one(example)
    print("Customer profile:", example)
    print("Predicted credit score:", result)
