"""
generate_data.py
-----------------
Creates a realistic synthetic credit dataset and saves it to data/credit_data.csv.

In a real project you would replace this with a real dataset (for example the
"Give Me Some Credit" dataset from Kaggle). We generate one here so the whole
project runs end to end with no downloads.
"""

import numpy as np
import pandas as pd

# Make results reproducible: the same "random" numbers every run.
RNG = np.random.default_rng(42)

N = 5000  # number of customers


def generate():
    age = RNG.integers(21, 70, size=N)
    # Monthly income, roughly tied to age, with noise. Floored at a minimum.
    monthly_income = np.clip(RNG.normal(3000 + age * 40, 1500, size=N), 500, None)
    # Number of existing loans/credit lines.
    num_credit_lines = RNG.integers(0, 12, size=N)
    # Number of late payments in the last year.
    late_payments = RNG.poisson(1.2, size=N)
    # Credit utilisation ratio: how much of available credit is used (0-1+).
    credit_utilization = np.clip(RNG.normal(0.4, 0.25, size=N), 0, 1.5)
    # Length of credit history in years.
    credit_history_years = np.clip((age - 18) * RNG.uniform(0.3, 0.9, size=N), 0, None)
    # Total outstanding debt.
    outstanding_debt = np.clip(RNG.normal(8000, 6000, size=N), 0, None)

    # Build a hidden "risk score". Higher = riskier.
    # This is the underlying logic the model will try to learn.
    risk = (
        0.9 * late_payments
        + 2.5 * credit_utilization
        + 0.00004 * outstanding_debt
        - 0.00015 * monthly_income
        - 0.04 * credit_history_years
        + 0.15 * num_credit_lines
        + RNG.normal(0, 0.5, size=N)  # randomness
    )

    # Turn the continuous risk into 3 credit-score classes by cutting at percentiles.
    cuts = np.quantile(risk, [0.40, 0.75])
    credit_score = np.where(
        risk <= cuts[0], "Good",
        np.where(risk <= cuts[1], "Standard", "Poor"),
    )

    df = pd.DataFrame({
        "age": age,
        "monthly_income": monthly_income.round(2),
        "num_credit_lines": num_credit_lines,
        "late_payments": late_payments,
        "credit_utilization": credit_utilization.round(3),
        "credit_history_years": credit_history_years.round(1),
        "outstanding_debt": outstanding_debt.round(2),
        "credit_score": credit_score,
    })
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/credit_data.csv", index=False)
    print(f"Saved data/credit_data.csv with {len(df)} rows.")
    print(df["credit_score"].value_counts())
