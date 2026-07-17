"""Multiclass + binary (ambient vs contact) metrics for classical ML."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .protocol import CLASS_TO_IDX, CLASSES, IDX_TO_CLASS


def to_binary(y: np.ndarray) -> np.ndarray:
    return (np.asarray(y) != CLASS_TO_IDX["ambient"]).astype(np.int64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    p_m, r_m, f_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)

    yb = to_binary(y_true)
    pb = to_binary(y_pred)
    bp, br, bf, _ = precision_recall_fscore_support(
        yb, pb, average="binary", zero_division=0, pos_label=1
    )
    b_acc = accuracy_score(yb, pb)

    per_class = {
        CLASSES[i]: {
            "precision": float(p_c[i]),
            "recall": float(r_c[i]),
            "f1": float(f_c[i]),
            "support": int(s_c[i]),
        }
        for i in range(len(CLASSES))
    }

    return {
        "multiclass_accuracy": float(acc),
        "multiclass_precision_macro": float(p_m),
        "multiclass_recall_macro": float(r_m),
        "multiclass_f1": float(f_m),
        "multiclass_precision_weighted": float(p_w),
        "multiclass_recall_weighted": float(r_w),
        "multiclass_f1_weighted": float(f_w),
        "binary_accuracy": float(b_acc),
        "binary_precision": float(bp),
        "binary_recall": float(br),
        "binary_f1": float(bf),
        "per_class": per_class,
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=list(CLASSES),
            digits=4,
            zero_division=0,
        ),
        "cm_multiclass": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        "cm_binary": confusion_matrix(yb, pb, labels=[0, 1]).tolist(),
    }


def plot_confusion(
    cm: np.ndarray | list,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_eval_bundle(
    out_dir: Path,
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: pd.DataFrame | None = None,
    prefix: str = "",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(y_true, y_pred)
    tag = f"{prefix}{split_name}" if prefix else split_name

    with (out_dir / f"{tag}_metrics.json").open("w", encoding="utf-8") as f:
        # drop long report from json for cleanliness? keep it
        json.dump(
            {k: v for k, v in metrics.items() if k != "classification_report"},
            f,
            indent=2,
        )
    (out_dir / f"{tag}_classification_report.txt").write_text(
        metrics["classification_report"], encoding="utf-8"
    )

    plot_confusion(
        metrics["cm_multiclass"],
        list(CLASSES),
        f"{tag} multiclass",
        out_dir / f"{tag}_cm_multiclass.png",
    )
    plot_confusion(
        metrics["cm_binary"],
        ["ambient", "contact"],
        f"{tag} binary ambient-vs-contact",
        out_dir / f"{tag}_cm_binary.png",
    )

    pred_df = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "true_class": [IDX_TO_CLASS[int(i)] for i in y_true],
            "pred_class": [IDX_TO_CLASS[int(i)] for i in y_pred],
            "y_true_binary": to_binary(y_true),
            "y_pred_binary": to_binary(y_pred),
        }
    )
    if meta_df is not None:
        for col in meta_df.columns:
            pred_df[col] = meta_df[col].values
    pred_df.to_csv(out_dir / f"{tag}_predictions.csv", index=False)

    # flat row for tables
    flat = {
        f"{split_name}_multiclass_f1": metrics["multiclass_f1"],
        f"{split_name}_multiclass_precision": metrics["multiclass_precision_macro"],
        f"{split_name}_multiclass_recall": metrics["multiclass_recall_macro"],
        f"{split_name}_multiclass_accuracy": metrics["multiclass_accuracy"],
        f"{split_name}_binary_f1": metrics["binary_f1"],
        f"{split_name}_binary_precision": metrics["binary_precision"],
        f"{split_name}_binary_recall": metrics["binary_recall"],
        f"{split_name}_binary_accuracy": metrics["binary_accuracy"],
    }
    for c, d in metrics["per_class"].items():
        flat[f"{split_name}_f1_{c}"] = d["f1"]
    return {"metrics": metrics, "flat": flat}
