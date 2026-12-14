# FraudDetection

[![CI](https://github.com/ghasemi-projects/FraudDetection/actions/workflows/ci.yml/badge.svg)](https://github.com/ghasemi-projects/FraudDetection/actions/workflows/ci.yml)

An end-to-end machine learning system for credit card fraud detection, covering data analysis, model development, explainability, experiment tracking, API serving, and containerization.

## Key Features

- Exploratory data analysis and feature engineering
- Imbalanced classification and stratified cross-validation
- Model comparison and hyperparameter optimization
- Feature ablation and ensemble evaluation
- Decision threshold optimization
- SHAP explainability and error analysis
- MLflow experiment tracking
- Modular training and inference pipelines
- FastAPI with single and batch predictions
- Docker containerization and operational monitoring
- Automated testing and continuous integration

## Dataset

[Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 original transactions
- 492 fraudulent transactions (0.17%)
- 30 input features
- 80/20 stratified train-test split after deduplication
- 5-fold stratified cross-validation

## Model Performance

**Final model:** XGBoost  
**Decision threshold:** 0.317119  
**Mean CV Average Precision:** 0.8557

### Held-Out Test Results

| Metric | Score |
|---|---:|
| Average Precision | 0.8276 |
| ROC-AUC | 0.9782 |
| Precision | 0.9375 |
| Recall | 0.7895 |
| F1-score | 0.8571 |
| F2-score | 0.8152 |

The model detected 75 of 95 fraudulent transactions with only five false positives.

## Tech Stack

**Data Science:** NumPy, Pandas, Matplotlib, Seaborn

**Machine Learning:** Scikit-learn, XGBoost, LightGBM, Imbalanced-learn, Optuna

**Explainability & Tracking:** SHAP, MLflow

**Model Serving:** FastAPI, Pydantic, Uvicorn, Joblib, Docker

**Testing & CI:** Pytest, Ruff, Git, GitHub Actions

## Project Structure

```text
FraudDetection/
├── .github/workflows/
├── artifacts/production/
├── notebooks/
├── src/fraud_detection/
│   ├── api/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   ├── imbalance/
│   ├── monitoring/
│   ├── pipeline/
│   └── tracking/
├── tests/
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Getting Started

Requires Python 3.12.

```bash
git clone https://github.com/ghasemi-projects/FraudDetection.git
cd FraudDetection
python -m pip install -e .
```

### Run the API

```bash
python -m uvicorn fraud_detection.api.main:app --host 127.0.0.1 --port 8000
```

Swagger UI: http://127.0.0.1:8000/docs

| Method | Endpoint |
|---|---|
| GET | `/health` |
| GET | `/model/info` |
| POST | `/predict` |
| POST | `/predict/batch` |
| GET | `/monitoring/metrics` |

The trained model is included in the repository. No dataset download is required for inference.

### Run with Docker

```bash
docker build -t fraud-detection .
docker run --rm -p 127.0.0.1:8000:8000 fraud-detection
```

## Testing & CI

```bash
python -m pip install -e ".[dev,analysis]"
python -m pytest -q
python -m ruff check .
```

- 266 automated tests passed
- Ruff checks passed
- GitHub Actions CI passed
- Docker build and API validation passed

## Reproducibility

Download the dataset to `data/raw/creditcard.csv` and run the 13 notebooks in numerical order using the analysis dependencies.

## Limitations

Evaluation uses a stratified random split rather than temporal validation. Monitoring is in-memory, and the API is intended for demonstration rather than live production deployment.

## Author

[ghasemi-projects](https://github.com/ghasemi-projects)
