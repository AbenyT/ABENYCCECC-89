# Credit Score Classification

An end-to-end machine learning project that predicts a customer's credit score
category — **Good**, **Standard**, or **Poor** — from their financial profile.

This is a complete, runnable example: it generates its own sample data, trains a
model, evaluates it, and can make predictions on new customers.

## Project Structure

```
.
├── data/                       # Dataset lives here (credit_data.csv)
├── notebooks/
│   └── credit_score_analysis.ipynb   # Step-by-step analysis in Jupyter
├── src/
│   ├── generate_data.py        # Creates a synthetic sample dataset
│   ├── train_model.py          # Full training + evaluation pipeline
│   └── predict.py              # Predict the score for one customer
├── models/                     # Trained model + plots get saved here
├── requirements.txt
└── README.md
```

## The Features

The model uses these inputs about each customer:

| Feature | Meaning |
|---|---|
| `age` | Customer's age in years |
| `monthly_income` | Monthly income |
| `num_credit_lines` | Number of open credit lines / loans |
| `late_payments` | Late payments in the last year |
| `credit_utilization` | Fraction of available credit used (0–1+) |
| `credit_history_years` | Length of credit history in years |
| `outstanding_debt` | Total outstanding debt |

The target is `credit_score` (Good / Standard / Poor).

## Getting Started

### 1. Install the requirements

```
pip install -r requirements.txt
```

### 2. Generate the sample dataset

```
python src/generate_data.py
```

This creates `data/credit_data.csv`. In a real project you would replace this
with a real dataset — for example Kaggle's *Give Me Some Credit*.

### 3. Train and evaluate the model

```
python src/train_model.py
```

This prints a data overview, accuracy, and a full classification report, then
saves the trained model to `models/credit_model.joblib` and a confusion-matrix
plot to `models/confusion_matrix.png`.

### 4. Make a prediction

```
python src/predict.py
```

### Or explore interactively

Open the notebook to walk through the whole process cell by cell:

```
jupyter notebook notebooks/credit_score_analysis.ipynb
```

## Model

The baseline model is a **Random Forest classifier** from scikit-learn. On the
sample data it reaches roughly **77% accuracy** across the three classes. The
most important features turn out to be late payments and credit utilization,
which matches real-world intuition about credit risk.

## Next Steps

- Replace the synthetic data with a real credit dataset.
- Compare other models: Logistic Regression, Gradient Boosting, XGBoost.
- Tune hyperparameters with `GridSearchCV`.
- Address class imbalance with class weights or resampling.

## License

MIT
