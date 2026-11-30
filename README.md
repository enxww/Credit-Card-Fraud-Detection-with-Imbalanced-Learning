# Credit Card Fraud Detection with Imbalanced Learning

An applied machine-learning project for detecting fraudulent card transactions in a severely imbalanced dataset. The notebook compares linear, tree-based, and boosting models while keeping model selection, resampling, and threshold tuning separate from the held-out test set.

## Project highlights

- Stratified 70/15/15 train, validation, and test split.
- Logistic Regression, Random Forest, and XGBoost baselines and tuning.
- Class weighting compared with random undersampling and SMOTE.
- Decision thresholds selected on validation data using fraud-class F1 and a cost model.
- ROC-AUC, PR-AUC, F1, precision, recall, and confusion-matrix evaluation.
- Repeated splits, bootstrap confidence intervals, and a time-ordered evaluation.
- Reproducible seed and an optional fast smoke-test mode.

## Repository contents

- [`Credit_Catd_Fraud_Detection.ipynb`](Credit_Catd_Fraud_Detection.ipynb) — complete analysis and experiment pipeline.
- `creditcard.csv.zip` — compressed copy of the dataset used by the notebook.
- [`requirements.txt`](requirements.txt) — Python dependencies.

## Dataset

The notebook uses the ULB Machine Learning Group / Worldline credit-card fraud dataset distributed through [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). It contains 284,807 transactions, including 492 fraud cases. The features are anonymized; `Class` is the binary target.

Extract `creditcard.csv.zip` so that `creditcard.csv` is next to the notebook, or place the CSV in a `data/` directory. When the local CSV is unavailable, the notebook can fall back to OpenML dataset 1597, although the time-ordered experiment is then skipped because the mirror does not include `Time`.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Open the notebook and run all cells from a fresh kernel. A complete run takes roughly 30 minutes on two CPU cores according to the notebook. Set `FAST_MODE = True` in the configuration cell for a shorter smoke test.

## Generated artifacts

The notebook writes generated files to:

- `figures/` — charts used in the analysis;
- `results/` — tables and `final_results.json`;
- `models/` — serialized fitted models.

These generated directories are ignored by Git.

## Methodology note

Hyperparameters, sampling strategy, and thresholds are selected using training and validation data. The held-out test set is evaluated after those choices are fixed. This matters for an imbalanced problem where accuracy alone can be misleading.

## License and attribution

No software license has been selected for this repository. Dataset use remains subject to the terms published by its original distributor. Add a license only after confirming the intended reuse terms for both the code and data.
