"""Aggregate classical ML results into report tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .features import FEATURE_TYPES
from .models import MODEL_NOTEBOOK_ORDER, MODEL_SPECS
from .protocol import MLPaths


def _load_row(paths: MLPaths, model_id: str, feat: str) -> dict[str, Any]:
    d = paths.runs_dir / model_id / feat
    row_csv = d / "metrics_row.csv"
    summary = d / "summary.json"
    if row_csv.is_file():
        return pd.read_csv(row_csv).iloc[0].to_dict()
    if summary.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        return data.get("flat", data)
    err = d / "error.json"
    if err.is_file():
        return json.loads(err.read_text(encoding="utf-8"))
    return {
        "model_id": model_id,
        "feature_type": feat,
        "status": "MISSING",
    }


def collect_all(paths: MLPaths) -> pd.DataFrame:
    rows = []
    for mid in MODEL_NOTEBOOK_ORDER:
        for feat in FEATURE_TYPES:
            rows.append(_load_row(paths, mid, feat))
    df = pd.DataFrame(rows)
    if "model_name" not in df.columns and "model_id" in df.columns:
        df["model_name"] = df["model_id"].map(
            lambda x: MODEL_SPECS.get(str(x), {}).get("name", x)
        )
    return df


def build_tables(paths: MLPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths.ensure()
    df = collect_all(paths)
    out = paths.tables_dir
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_runs_raw.csv", index=False)

    # pivot: model × feature for multiclass / binary test F1
    def pivot(metric: str) -> pd.DataFrame:
        if metric not in df.columns:
            return pd.DataFrame()
        p = df.pivot_table(
            index="model_id",
            columns="feature_type",
            values=metric,
            aggfunc="first",
        )
        p.columns.name = None
        p.index.name = "model_id"
        # stable order
        p = p.reindex(index=MODEL_NOTEBOOK_ORDER)
        cols = [c for c in FEATURE_TYPES if c in p.columns]
        p = p.loc[:, cols]
        p = p.reset_index()
        p["model_name"] = p["model_id"].map(
            lambda x: MODEL_SPECS.get(str(x), {}).get("name", x)
        )
        return p[["model_id", "model_name", *cols]]

    t_multi = pivot("test_multiclass_f1")
    t_bin = pivot("test_binary_f1")
    t_multi.to_csv(out / "table_multiclass_f1.csv", index=False)
    t_bin.to_csv(out / "table_binary_f1.csv", index=False)

    # best feature per model (by val F1 if available else test)
    best_rows = []
    for mid in MODEL_NOTEBOOK_ORDER:
        sub = df[df["model_id"] == mid]
        if sub.empty:
            continue
        score_col = (
            "val_multiclass_f1"
            if "val_multiclass_f1" in sub.columns
            else "test_multiclass_f1"
        )
        if score_col not in sub.columns:
            continue
        sub2 = sub.dropna(subset=[score_col])
        if sub2.empty:
            continue
        best = sub2.loc[sub2[score_col].idxmax()]
        best_rows.append(best.to_dict())
    best_df = pd.DataFrame(best_rows)
    if not best_df.empty:
        best_df.to_csv(out / "best_per_model.csv", index=False)

    def _md_table(frame: pd.DataFrame) -> str:
        if frame is None or frame.empty:
            return "_(empty)_"
        # avoid dependency on tabulate
        return "```\n" + frame.to_string(index=False) + "\n```"

    # markdown report
    lines = [
        "# Machine-learning audio results",
        "",
        "Segment-level splits (same as paper reimplement). Audio-only.",
        "Feature types: FFT, STFT, MFCC, MFCC+STFT.",
        "Feature dim chosen by random search in [80, 240] via PCA + model HPs.",
        "",
        "## Test multiclass macro-F1",
        "",
        _md_table(t_multi),
        "",
        "## Test binary F1 (ambient vs contact)",
        "",
        _md_table(t_bin),
        "",
        "## Best config per model (by val multiclass F1)",
        "",
    ]
    if not best_df.empty:
        show_cols = [
            c
            for c in (
                "model_id",
                "feature_type",
                "n_dims",
                "val_multiclass_f1",
                "test_multiclass_f1",
                "test_binary_f1",
            )
            if c in best_df.columns
        ]
        lines.append(_md_table(best_df[show_cols]))
    else:
        lines.append("_(no completed runs)_")

    miss = df[df.get("status", pd.Series(dtype=str)).isin(["MISSING", "ERROR"])]
    lines.extend(["", f"## Missing / error runs: {len(miss)}", ""])
    if len(miss):
        for _, r in miss.iterrows():
            lines.append(
                f"- `{r.get('model_id')}/{r.get('feature_type')}`: "
                f"{r.get('status')} {r.get('error', '')}"
            )

    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report, encoding="utf-8")
    print("Wrote tables under", out)
    return df, t_multi, t_bin
