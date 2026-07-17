"""Random search over feature dim (80–240) + model hyperparameters."""

from __future__ import annotations

import time
import traceback
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import compute_metrics
from .models import build_model, jsonable_params, sample_model_params
from .protocol import MLConfig


def make_pipeline(model_id: str, n_dims: int, model_params: dict, cfg: MLConfig) -> Pipeline:
    clf = build_model(model_id, model_params, seed=cfg.seed, n_jobs=cfg.n_jobs)
    # PCA reduces raw features to searched dimensionality (clamped later by raw_dim)
    steps = [
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_dims, random_state=cfg.seed, svd_solver="randomized")),
        ("clf", clf),
    ]
    return Pipeline(steps)


def clamp_n_dims(n_dims: int, n_samples: int, raw_dim: int, cfg: MLConfig) -> int:
    """PCA n_components must be <= min(n_samples, raw_dim)."""
    hi = min(cfg.n_dims_max, raw_dim, max(1, n_samples - 1))
    lo = min(cfg.n_dims_min, hi)
    n = int(np.clip(n_dims, lo, hi))
    return max(1, n)


def random_search(
    model_id: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: MLConfig,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return search history + best trial (by val multiclass F1)."""
    if rng is None:
        rng = np.random.default_rng(cfg.seed)

    raw_dim = int(X_train.shape[1])
    n_train = int(X_train.shape[0])
    history: list[dict[str, Any]] = []

    n_iter = cfg.n_search_iter
    print(
        f"[search] model={model_id} n_iter={n_iter} "
        f"n_dims∈[{cfg.n_dims_min},{cfg.n_dims_max}] raw_dim={raw_dim} n_train={n_train}"
    )

    for trial in range(n_iter):
        t0 = time.time()
        n_dims_req = int(rng.integers(cfg.n_dims_min, cfg.n_dims_max + 1))
        n_dims = clamp_n_dims(n_dims_req, n_train, raw_dim, cfg)
        row: dict[str, Any] = {
            "trial": trial,
            "n_dims_requested": n_dims_req,
            "n_dims": n_dims,
            "raw_dim": raw_dim,
            "status": "ok",
            "error": "",
            "seconds": 0.0,
        }

        try:
            # sample inside try: params may include optional None (e.g. max_depth)
            params = sample_model_params(model_id, rng)
            row.update({f"param_{k}": v for k, v in jsonable_params(params).items()})
            pipe = make_pipeline(model_id, n_dims, params, cfg)
            pipe.fit(X_train, y_train)
            pred_tr = pipe.predict(X_train)
            pred_va = pipe.predict(X_val)
            m_tr = compute_metrics(y_train, pred_tr)
            m_va = compute_metrics(y_val, pred_va)
            row.update(
                {
                    "train_multiclass_f1": m_tr["multiclass_f1"],
                    "train_binary_f1": m_tr["binary_f1"],
                    "train_multiclass_accuracy": m_tr["multiclass_accuracy"],
                    "val_multiclass_f1": m_va["multiclass_f1"],
                    "val_binary_f1": m_va["binary_f1"],
                    "val_multiclass_accuracy": m_va["multiclass_accuracy"],
                    "val_multiclass_precision": m_va["multiclass_precision_macro"],
                    "val_multiclass_recall": m_va["multiclass_recall_macro"],
                }
            )
        except Exception as e:
            row["status"] = "fail"
            row["error"] = f"{type(e).__name__}: {e}"
            row["val_multiclass_f1"] = -1.0
            if cfg.verbose:
                print(f"  trial {trial} FAIL: {row['error']}")
                if cfg.verbose > 1:
                    traceback.print_exc()
        row["seconds"] = time.time() - t0
        history.append(row)
        if cfg.verbose:
            bin_f1 = row.get("val_binary_f1", float("nan"))
            if row["status"] != "ok" or bin_f1 is None:
                bin_f1 = float("nan")
            print(
                f"  trial {trial:02d} n_dims={n_dims:3d} "
                f"val_F1={row.get('val_multiclass_f1', float('nan')):.4f} "
                f"bin_F1={bin_f1:.4f} "
                f"t={row['seconds']:.1f}s status={row['status']}"
            )

    hist_df = pd.DataFrame(history)
    ok = hist_df[hist_df["status"] == "ok"]
    if ok.empty:
        raise RuntimeError(f"All {n_iter} random-search trials failed for model={model_id}")

    best_idx = int(ok["val_multiclass_f1"].idxmax())
    best_row = hist_df.loc[best_idx].to_dict()

    # rebuild best params from columns
    best_params = {
        k[len("param_") :]: best_row[k]
        for k in best_row
        if k.startswith("param_") and not (isinstance(best_row[k], float) and np.isnan(best_row[k]))
    }
    # fix types for None encoded as nan and optional int fields (max_depth may be None)
    _int_keys = {
        "n_estimators",
        "min_samples_split",
        "min_samples_leaf",
        "n_neighbors",
        "num_leaves",
        "min_child_weight",
        "p",
        "max_iter",
        "max_depth",  # only cast when not None
    }
    for k, v in list(best_params.items()):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            best_params[k] = None
            continue
        if k in ("max_depth", "max_features") and v in ("None", "null", "nan"):
            best_params[k] = None
            continue
        if k in _int_keys:
            # skip non-numeric leftovers
            if isinstance(v, str) and not v.lstrip("-").isdigit():
                if k == "max_depth":
                    best_params[k] = None
                continue
            best_params[k] = int(v)
        elif k in ("C", "learning_rate", "subsample", "colsample_bytree", "reg_lambda"):
            if isinstance(v, (int, float, np.floating, np.integer)):
                best_params[k] = float(v)
        elif k == "gamma" and isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            # numeric gamma only; leave "scale"/"auto" as str
            best_params[k] = float(v)

    best = {
        "trial": int(best_row["trial"]),
        "n_dims": int(best_row["n_dims"]),
        "n_dims_requested": int(best_row["n_dims_requested"]),
        "params": best_params,
        "val_multiclass_f1": float(best_row["val_multiclass_f1"]),
        "val_binary_f1": float(best_row.get("val_binary_f1", float("nan"))),
        "train_multiclass_f1": float(best_row.get("train_multiclass_f1", float("nan"))),
    }
    print(
        f"[search] BEST trial={best['trial']} n_dims={best['n_dims']} "
        f"val_F1={best['val_multiclass_f1']:.4f} params={best['params']}"
    )
    return hist_df, best
