"""Evaluation metrics (4-class + binary contact)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def metrics_from_y_pred(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    n_classes = int(max(y.max(initial=0), pred.max(initial=0)) + 1)
    if class_names is None:
        class_names = [str(i) for i in range(n_classes)]
    labels = list(range(len(class_names)))
    binary_y = (y > 0).astype(np.int64)
    binary_p = (pred > 0).astype(np.int64)
    contact_mask = y > 0
    contact_labels = [i for i in labels if i > 0]
    if contact_mask.any() and contact_labels:
        contact_f1 = float(
            f1_score(
                y[contact_mask],
                pred[contact_mask],
                labels=contact_labels,
                average="macro",
                zero_division=0,
            )
        )
    else:
        contact_f1 = float("nan")
    return {
        "n": int(len(y)),
        "accuracy_4class": float(accuracy_score(y, pred)),
        "macro_f1_4class": float(f1_score(y, pred, average="macro", zero_division=0)),
        "binary_macro_f1": float(
            f1_score(binary_y, binary_p, average="macro", zero_division=0)
        ),
        "contact_macro_f1": contact_f1,
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "per_class": classification_report(
            y,
            pred,
            labels=labels,
            target_names=list(class_names),
            output_dict=True,
            zero_division=0,
        ),
    }
