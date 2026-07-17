"""Classical model factories + random hyperparameter spaces."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None  # type: ignore

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None  # type: ignore


# notebook_id -> human name
MODEL_SPECS: dict[str, dict[str, str]] = {
    "lr": {"name": "Logistic Regression", "short": "LR"},
    "svm": {"name": "Support Vector Machine", "short": "SVM"},
    "et": {"name": "Extra Trees", "short": "ET"},
    "rf": {"name": "Random Forest", "short": "RF"},
    "xgb": {"name": "XGBoost", "short": "XGB"},
    "knn": {"name": "K-Nearest Neighbors", "short": "KNN"},
    "lgbm": {"name": "LightGBM", "short": "LGBM"},
}

MODEL_NOTEBOOK_ORDER = ["lr", "svm", "et", "rf", "xgb", "knn", "lgbm"]


def _rng_choice(rng: np.random.Generator, options: list[Any]) -> Any:
    """Pick from a Python list (may include None) without numpy type coercion."""
    return options[int(rng.integers(0, len(options)))]


def sample_model_params(model_id: str, rng: np.random.Generator) -> dict[str, Any]:
    if model_id == "lr":
        return {
            "C": float(10 ** rng.uniform(-2.0, 2.0)),
            "penalty": "l2",
            "solver": "lbfgs",
            "max_iter": 2000,
            "class_weight": "balanced",
            "multi_class": "auto",
        }
    if model_id == "svm":
        kernel = str(_rng_choice(rng, ["rbf", "linear"]))
        params: dict[str, Any] = {
            "C": float(10 ** rng.uniform(-2.0, 2.0)),
            "kernel": kernel,
            "class_weight": "balanced",
            "probability": False,  # faster; we use decision_function / labels
        }
        if kernel == "rbf":
            params["gamma"] = str(_rng_choice(rng, ["scale", "auto"]))
        return params
    if model_id == "et":
        # IMPORTANT: do not int(None) — unlimited depth is a valid ExtraTrees setting
        depth = _rng_choice(rng, [None, 10, 20, 30, 40])
        return {
            "n_estimators": int(rng.integers(100, 401)),
            "max_depth": None if depth is None else int(depth),
            "min_samples_split": int(rng.integers(2, 11)),
            "min_samples_leaf": int(rng.integers(1, 5)),
            "max_features": _rng_choice(rng, ["sqrt", "log2", None]),
            "class_weight": "balanced",
        }
    if model_id == "rf":
        depth = _rng_choice(rng, [None, 10, 20, 30, 40])
        return {
            "n_estimators": int(rng.integers(100, 401)),
            "max_depth": None if depth is None else int(depth),
            "min_samples_split": int(rng.integers(2, 11)),
            "min_samples_leaf": int(rng.integers(1, 5)),
            "max_features": _rng_choice(rng, ["sqrt", "log2", None]),
            "class_weight": "balanced",
        }
    if model_id == "xgb":
        return {
            "n_estimators": int(rng.integers(100, 401)),
            "max_depth": int(rng.integers(3, 11)),
            "learning_rate": float(10 ** rng.uniform(-2.0, -0.5)),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.6, 1.0)),
            "reg_lambda": float(10 ** rng.uniform(-1.0, 1.0)),
            "min_child_weight": int(rng.integers(1, 8)),
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "tree_method": "hist",
        }
    if model_id == "knn":
        return {
            "n_neighbors": int(rng.integers(3, 51)),
            "weights": str(rng.choice(["uniform", "distance"])),
            "metric": str(rng.choice(["euclidean", "manhattan", "minkowski"])),
            "p": 2,
        }
    if model_id == "lgbm":
        return {
            "n_estimators": int(rng.integers(100, 401)),
            "num_leaves": int(rng.integers(16, 97)),
            "max_depth": int(rng.choice([-1, 6, 10, 15, 20])),
            "learning_rate": float(10 ** rng.uniform(-2.0, -0.5)),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.6, 1.0)),
            "reg_lambda": float(10 ** rng.uniform(-1.0, 1.0)),
            "class_weight": "balanced",
            "verbosity": -1,
        }
    raise KeyError(f"Unknown model_id: {model_id}")


def build_model(model_id: str, params: dict[str, Any], seed: int, n_jobs: int = -1):
    """Instantiate sklearn-compatible classifier."""
    p = dict(params)
    if model_id == "lr":
        return LogisticRegression(random_state=seed, n_jobs=n_jobs, **p)
    if model_id == "svm":
        # SVC ignores n_jobs
        return SVC(random_state=seed, **p)
    if model_id == "et":
        # None max_features / max_depth may come as string "None"
        for k in ("max_depth", "max_features"):
            if p.get(k) in ("None", "null"):
                p[k] = None
        return ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs, **p)
    if model_id == "rf":
        for k in ("max_depth", "max_features"):
            if p.get(k) in ("None", "null"):
                p[k] = None
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **p)
    if model_id == "xgb":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed. pip install xgboost")
        return XGBClassifier(
            random_state=seed,
            n_jobs=n_jobs,
            num_class=4,
            **p,
        )
    if model_id == "knn":
        return KNeighborsClassifier(n_jobs=n_jobs, **p)
    if model_id == "lgbm":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed. pip install lightgbm")
        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, **p)
    raise KeyError(model_id)


def jsonable_params(params: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in params.items():
        if v is None:
            out[k] = None
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        else:
            out[k] = v
    return out
