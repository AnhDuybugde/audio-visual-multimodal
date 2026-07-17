"""Train one classical model across all feature types with random search."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .features import FEATURE_TYPES, features_ready, load_feature_split
from .metrics import save_eval_bundle
from .models import MODEL_SPECS, jsonable_params
from .protocol import MLConfig, MLPaths
from .search import make_pipeline, random_search


def run_dir(paths: MLPaths, model_id: str, feat: str) -> Path:
    d = paths.runs_dir / model_id / feat
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_done(paths: MLPaths, model_id: str, feat: str) -> bool:
    d = run_dir(paths, model_id, feat)
    return (d / "DONE.json").is_file() and (d / "summary.json").is_file()


def _meta_frame(pack: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "audio_path": pack["audio_paths"],
            "segment_key": pack["segment_keys"],
            "class": pack["classes"],
        }
    )


def train_one_feature(
    model_id: str,
    feat: str,
    paths: MLPaths,
    cfg: MLConfig,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out = run_dir(paths, model_id, feat)
    if is_done(paths, model_id, feat) and not cfg.force_rerun:
        print(f"[skip] {model_id}/{feat} already DONE (set ML_FORCE_RERUN=1 to redo)")
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))

    if not features_ready(paths, feat):
        from .features import features_missing_hint

        raise FileNotFoundError(
            f"Features missing for {feat}.\n{features_missing_hint(paths)}"
        )

    train = load_feature_split(paths, feat, "train")
    val = load_feature_split(paths, feat, "val")
    test = load_feature_split(paths, feat, "test")

    X_tr, y_tr = train["X"], train["y"]
    X_va, y_va = val["X"], val["y"]
    X_te, y_te = test["X"], test["y"]

    t0 = time.time()
    hist_df, best = random_search(model_id, X_tr, y_tr, X_va, y_va, cfg, rng=rng)
    hist_df.to_csv(out / "search_history.csv", index=False)

    # refit best on train only (protocol: val for selection, test held out)
    pipe = make_pipeline(model_id, best["n_dims"], best["params"], cfg)
    pipe.fit(X_tr, y_tr)
    joblib.dump(pipe, out / "model.joblib")

    with (out / "best_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": model_id,
                "model_name": MODEL_SPECS[model_id]["name"],
                "feature_type": feat,
                "n_dims": best["n_dims"],
                "n_dims_requested": best["n_dims_requested"],
                "params": jsonable_params(best["params"]),
                "search_trial": best["trial"],
                "val_multiclass_f1_search": best["val_multiclass_f1"],
            },
            f,
            indent=2,
        )

    flat: dict[str, Any] = {
        "model_id": model_id,
        "model_name": MODEL_SPECS[model_id]["name"],
        "feature_type": feat,
        "n_dims": best["n_dims"],
        "search_trial": best["trial"],
        "n_search_iter": cfg.n_search_iter,
        "raw_dim": int(X_tr.shape[1]),
        "n_train": int(X_tr.shape[0]),
        "n_val": int(X_va.shape[0]),
        "n_test": int(X_te.shape[0]),
    }

    for split_name, X, y, pack in (
        ("train", X_tr, y_tr, train),
        ("val", X_va, y_va, val),
        ("test", X_te, y_te, test),
    ):
        pred = pipe.predict(X)
        bundle = save_eval_bundle(
            out,
            split_name,
            y,
            pred,
            meta_df=_meta_frame(pack),
        )
        flat.update(bundle["flat"])
        # also print short
        m = bundle["metrics"]
        print(
            f"  [{split_name}] multi-F1={m['multiclass_f1']:.4f} "
            f"bin-F1={m['binary_f1']:.4f} acc={m['multiclass_accuracy']:.4f}"
        )
        print(m["classification_report"])

    # optional: refit on train+val for a secondary test report (debug)
    X_tv = np.concatenate([X_tr, X_va], axis=0)
    y_tv = np.concatenate([y_tr, y_va], axis=0)
    pipe_tv = make_pipeline(model_id, best["n_dims"], best["params"], cfg)
    pipe_tv.fit(X_tv, y_tv)
    pred_te2 = pipe_tv.predict(X_te)
    bundle2 = save_eval_bundle(
        out,
        "test_refit_trainval",
        y_te,
        pred_te2,
        meta_df=_meta_frame(test),
        prefix="",
    )
    flat["test_refit_trainval_multiclass_f1"] = bundle2["flat"]["test_refit_trainval_multiclass_f1"]
    flat["test_refit_trainval_binary_f1"] = bundle2["flat"]["test_refit_trainval_binary_f1"]
    joblib.dump(pipe_tv, out / "model_refit_trainval.joblib")

    elapsed = time.time() - t0
    flat["seconds_total"] = elapsed
    flat["status"] = "OK"

    summary = {
        "model_id": model_id,
        "feature_type": feat,
        "best": best,
        "flat": flat,
        "seconds_total": elapsed,
        "out_dir": str(out),
    }
    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    with (out / "DONE.json").open("w", encoding="utf-8") as f:
        json.dump({"ok": True, "seconds": elapsed}, f, indent=2)

    # convenience row CSV
    pd.DataFrame([flat]).to_csv(out / "metrics_row.csv", index=False)
    print(f"[done] {model_id}/{feat} in {elapsed:.1f}s -> {out}")
    return summary


def run_model_notebook(
    model_id: str,
    paths: MLPaths,
    cfg: MLConfig,
    feature_types: tuple[str, ...] = FEATURE_TYPES,
) -> list[dict[str, Any]]:
    if model_id not in MODEL_SPECS:
        raise KeyError(f"Unknown model_id={model_id}. Choose from {list(MODEL_SPECS)}")

    paths.ensure()
    cfg.save(paths.output_dir / "shared_ml_config.json")
    rng = np.random.default_rng(cfg.seed + sum(ord(c) for c in model_id))

    print("=" * 72)
    print(f"MODEL: {MODEL_SPECS[model_id]['name']} ({model_id})")
    print(f"Features: {feature_types}")
    print(f"Random search iters: {cfg.n_search_iter} | n_dims [{cfg.n_dims_min},{cfg.n_dims_max}]")
    print(f"force_rerun={cfg.force_rerun} smoke={cfg.smoke}")
    print("=" * 72)

    results = []
    for feat in feature_types:
        print(f"\n{'#' * 72}\n# {model_id} × {feat}\n{'#' * 72}")
        # independent RNG stream per feature for reproducibility
        feat_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        try:
            summary = train_one_feature(model_id, feat, paths, cfg, feat_rng)
            results.append(summary)
        except Exception as e:
            print(f"[ERROR] {model_id}/{feat}: {type(e).__name__}: {e}")
            err = {
                "model_id": model_id,
                "feature_type": feat,
                "status": "ERROR",
                "error": f"{type(e).__name__}: {e}",
            }
            out = run_dir(paths, model_id, feat)
            with (out / "error.json").open("w", encoding="utf-8") as f:
                json.dump(err, f, indent=2)
            results.append(err)

    # model-level summary table
    rows = []
    for r in results:
        if "flat" in r:
            rows.append(r["flat"])
        else:
            rows.append(
                {
                    "model_id": r.get("model_id"),
                    "feature_type": r.get("feature_type"),
                    "status": r.get("status", "ERROR"),
                    "error": r.get("error"),
                }
            )
    df = pd.DataFrame(rows)
    model_out = paths.runs_dir / model_id
    model_out.mkdir(parents=True, exist_ok=True)
    df.to_csv(model_out / "all_features_summary.csv", index=False)
    print("\n=== Model summary ===")
    cols = [
        c
        for c in (
            "feature_type",
            "n_dims",
            "val_multiclass_f1",
            "test_multiclass_f1",
            "test_binary_f1",
            "status",
        )
        if c in df.columns
    ]
    if cols:
        print(df[cols].to_string(index=False))
    print("Saved", model_out / "all_features_summary.csv")
    return results
