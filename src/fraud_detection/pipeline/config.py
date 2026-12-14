"""Configuration for the production fraud detection pipeline."""

from pathlib import Path
from typing import Final

# Project directories.
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]

ARTIFACTS_DIR: Final[Path] = PROJECT_ROOT / "artifacts"

PRODUCTION_DIR: Final[Path] = ARTIFACTS_DIR / "production"

MODEL_PATH: Final[Path] = PRODUCTION_DIR / "model.joblib"

METADATA_PATH: Final[Path] = PRODUCTION_DIR / "metadata.json"

THRESHOLD_CONFIG_PATH: Final[Path] = (
    ARTIFACTS_DIR
    / "experiments"
    / "threshold_optimization"
    / "threshold_config.json"
)

# Dataset configuration.
TARGET_COLUMN: Final[str] = "Class"

FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
)

N_FEATURES: Final[int] = len(FEATURE_COLUMNS)

RANDOM_STATE: Final[int] = 42

TEST_SIZE: Final[float] = 0.2

# Model configuration.
MODEL_NAME: Final[str] = "XGBoost"

PRIMARY_METRIC: Final[str] = "average_precision"

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": None,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 10.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "verbosity": 0,
}

DEFAULT_THRESHOLD: Final[float] = 0.5

DECISION_THRESHOLD: Final[float] = 0.31711915135383606