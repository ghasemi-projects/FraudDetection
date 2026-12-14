# FraudDetection

An end-to-end machine learning system for detecting fraudulent credit card transactions, featuring reproducible experimentation, imbalanced classification, model explainability, REST API serving, containerization, automated testing, and operational monitoring.

## 1. Project Overview

FraudDetection addresses highly imbalanced binary classification using classical machine learning techniques and a modular Python architecture.

The project covers the complete machine learning workflow, from exploratory data analysis and model development to production-oriented inference and API serving.

### Key Features

- Exploratory data analysis and data preprocessing
- Data leakage prevention and stratified cross-validation
- Feature engineering and ablation studies
- Class imbalance handling and cost-sensitive learning
- Baseline and advanced machine learning models
- Hyperparameter optimization using Optuna
- Ensemble evaluation and model selection
- Probability calibration assessment and threshold optimization
- Model explainability using SHAP
- Experiment tracking using MLflow
- Reusable training and inference pipelines
- Model serialization and metadata management
- REST API using FastAPI
- Docker containerization
- Automated testing and code quality checks
- GitHub Actions CI configuration
- Thread-safe operational monitoring

## 2. Dataset

The project uses the [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

| Property | Value |
|---|---:|
| Original transactions | 284,807 |
| Normal transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud prevalence | 0.1727% |
| Input features | 30 |
| Missing values | 0 |
| Duplicate rows removed | 1,081 |
| Cleaned dataset size | 283,726 |

The dataset contains anonymized PCA-transformed features, transaction amounts, elapsed time, and binary class labels.

## 3. Machine Learning Methodology

The dataset was deduplicated before splitting to prevent exact duplicate overlap between training and test sets.

- Training set: 226,980 transactions
- Held-out test set: 56,746 transactions
- Validation strategy: 5-fold stratified cross-validation
- Random seed: 42
- Primary evaluation metric: Average Precision
- Threshold optimization metric: F2-score

Model selection, hyperparameter optimization, feature evaluation, and threshold selection were performed using training data and cross-validation predictions.

The held-out test set was reserved for final evaluation and subsequent error analysis.

## 4. Model Comparison

| Model | Mean CV Average Precision |
|---|---:|
| Majority Class Baseline | 0.001665 |
| Logistic Regression | 0.755010 |
| Weighted Logistic Regression | 0.760282 |
| Decision Tree | 0.769853 |
| Random Forest | 0.829231 |
| LightGBM | 0.853389 |
| XGBoost | 0.855709 |
| XGBoost + LightGBM Ensemble | 0.855897 |

XGBoost was selected as the final model because of its strong predictive performance and lower deployment complexity compared with the ensemble.

Feature ablation experiments supported retaining the original 30 input features for the final XGBoost model.

## 5. Final Model Performance

**Selected model:** XGBoost

**Decision threshold:** 0.317119

### Held-Out Test Results

| Metric | Score |
|---|---:|
| Average Precision | 0.8276 |
| ROC-AUC | 0.9782 |
| Precision | 0.9375 |
| Recall | 0.7895 |
| F1-score | 0.8571 |
| F2-score | 0.8152 |
| Balanced Accuracy | 0.8947 |
| Matthews Correlation Coefficient | 0.8601 |
| Specificity | 0.9999 |
| Accuracy | 0.9996 |

### Confusion Matrix

| Actual / Predicted | Normal | Fraud |
|---|---:|---:|
| Normal | 56,646 | 5 |
| Fraud | 20 | 75 |

The final model detected 75 of 95 fraudulent transactions while producing only five false positives on the held-out test set.

Average Precision, Precision, Recall, and F2-score are emphasized over accuracy because of the extreme class imbalance.

## 6. Model Explainability

SHAP is used to analyze model behavior at both global and individual prediction levels.

The explainability workflow includes:

- Global feature importance
- Individual prediction explanations
- False-positive analysis
- False-negative analysis

Among the most influential features were V14, V4, V12, and V10.

## 7. Project Architecture

```text
FraudDetection/
├── .github/
│   └── workflows/
│       └── ci.yml
├── artifacts/
│   └── production/
│       ├── model.joblib
│       └── metadata.json
├── notebooks/
├── src/
│   └── fraud_detection/
│       ├── api/
│       ├── data/
│       ├── evaluation/
│       ├── features/
│       ├── imbalance/
│       ├── monitoring/
│       ├── pipeline/
│       └── tracking/
├── tests/
│   ├── integration/
│   └── unit/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pyproject.toml
└── README.md
```

### Application Components

| Module | Responsibility |
|---|---|
| `data` | Dataset loading |
| `features` | Feature engineering |
| `imbalance` | Class imbalance utilities |
| `evaluation` | Cross-validation, metrics, and experiment artifacts |
| `pipeline` | Preprocessing, training, inference, and serialization |
| `tracking` | MLflow experiment tracking |
| `api` | REST API and request validation |
| `monitoring` | Operational metrics collection |

## 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Imbalanced Learning | Imbalanced-learn |
| Optimization | Optuna |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Model Serialization | Joblib |
| API Development | FastAPI, Pydantic, Uvicorn |
| Containerization | Docker |
| Testing | Pytest, Pytest-cov, HTTPX |
| Code Quality | Ruff |
| Version Control | Git, GitHub |
| Continuous Integration | GitHub Actions |

## 9. Installation

Clone the repository:

```bash
git clone https://github.com/ghasemi-projects/FraudDetection.git
cd FraudDetection
```

Create a virtual environment on Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the project and optional development and analysis dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,analysis]"
```

## 10. Run the API

The repository includes the trained model and its metadata. Downloading the original dataset is not required for API inference.

Start the application:

```bash
python -m uvicorn fraud_detection.api.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Model availability |
| GET | `/model/info` | Model metadata and evaluation metrics |
| POST | `/predict` | Single transaction prediction |
| POST | `/predict/batch` | Batch transaction prediction |
| GET | `/monitoring/metrics` | Operational monitoring metrics |

### Prediction Example

```python
import httpx

transaction = {
    f"V{i}": 0.0
    for i in range(1, 29)
}

transaction["Time"] = 100.0
transaction["Amount"] = 50.0

response = httpx.post(
    "http://127.0.0.1:8000/predict",
    json=transaction,
    timeout=10.0,
)

response.raise_for_status()
print(response.json())
```

The API returns a fraud probability score, predicted class, fraud indicator, and classification threshold.

## 11. Docker

Build the Docker image:

```bash
docker build -t fraud-detection .
```

Run the container:

```bash
docker run --rm -p 127.0.0.1:8000:8000 fraud-detection
```

The Docker configuration includes a non-root application user and an API health check.

## 12. Experiment Tracking

MLflow is used to track:

- Model hyperparameters
- Evaluation metrics
- Training duration
- Dataset fingerprints
- Model metadata
- Experiment artifacts
- Trained models

After generating the final evaluation artifacts through the notebooks, log the final model:

```bash
python -m fraud_detection.tracking.mlflow_tracker
```

Launch the MLflow dashboard:

```bash
mlflow ui --backend-store-uri "sqlite:///artifacts/mlflow/tracking.db" --port 5000
```

Dashboard: http://127.0.0.1:5000

## 13. Operational Monitoring

The monitoring module collects thread-safe, in-memory operational metrics.

Available metrics include:

- Total, successful, and failed requests
- Request success rate
- Total predictions
- Fraud and normal prediction counts
- Predicted fraud rate
- Average and maximum request latency
- Application uptime

Metrics are available through:

```text
GET /monitoring/metrics
```

Monitoring is process-local and resets when the application restarts.

## 14. Automated Testing

The project includes 266 automated tests covering:

- Feature engineering
- Class imbalance utilities
- Evaluation metrics
- Cross-validation
- Data preprocessing
- Model training
- Model inference
- Model serialization
- API integration
- Operational monitoring

Run the test suite:

```bash
python -m pytest -q
```

Run code quality checks:

```bash
python -m ruff check .
```

Generate a coverage report:

```bash
python -m pytest --cov=fraud_detection --cov-report=term-missing
```

### Local Validation Results

- Automated tests: 266 passed
- Failed tests: 0
- Ruff: All checks passed
- One dependency deprecation warning remains

## 15. Continuous Integration

The GitHub Actions workflow is configured to automate:

- Python environment setup
- Dependency installation
- Dependency consistency checks
- Ruff linting
- Automated testing
- Docker image building
- Container startup
- API health and prediction smoke tests

Remote CI and Docker execution remain to be verified.

## 16. Reproducing the Experiments

Download the dataset from Kaggle and place it at:

```text
data/raw/creditcard.csv
```

The raw dataset and generated experimental artifacts are excluded from version control.

Run the notebooks in the following order:

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Exploratory data analysis |
| `02_data_preprocessing.ipynb` | Data cleaning and preprocessing |
| `03_feature_engineering.ipynb` | Feature transformation |
| `04_class_imbalance.ipynb` | Imbalanced learning strategies |
| `05_baseline_models.ipynb` | Baseline model evaluation |
| `06_advanced_models.ipynb` | Advanced machine learning models |
| `07_model_comparison.ipynb` | Comparative model evaluation |
| `08_hyperparameter_optimization.ipynb` | Optuna optimization |
| `09_feature_ablation.ipynb` | Feature ablation experiments |
| `10_ensemble_evaluation.ipynb` | Ensemble evaluation and model selection |
| `11_calibration_threshold.ipynb` | Calibration assessment and threshold selection |
| `12_final_evaluation.ipynb` | Held-out test evaluation |
| `13_model_explainability.ipynb` | SHAP and error analysis |

## 17. Limitations

- The dataset represents a limited transaction collection period.
- Anonymized features restrict domain-level interpretation.
- Evaluation uses a stratified random split rather than temporal validation.
- The held-out test set contains only 95 fraudulent transactions.
- Model probability scores are not explicitly recalibrated.
- Operational monitoring does not provide data drift or model performance monitoring.
- The API is intended for demonstration and does not include production authentication.
- Serialized Joblib artifacts should only be loaded from trusted sources.

## 18. Author

GitHub: [ghasemi-projects](https://github.com/ghasemi-projects)

This project demonstrates practical machine learning, software engineering, experiment management, API development, and MLOps fundamentals.