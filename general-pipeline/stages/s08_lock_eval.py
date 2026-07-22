"""Stage 08 — lock evaluation on target (single open) + write reports."""
from __future__ import annotations

from typing import Any

import pandas as pd

from core.artifacts import ArtifactStore
from core.metrics import metrics_from_y_pred
from core.schema import Recipe


def run(
    store: ArtifactStore,
    recipe: Recipe,
    *,
    pred_rows,
    y_rows,
    variant_name: str = "full",
    expected_macro_f1: float | None = None,
    tol: float = 1e-4,
) -> dict[str, Any]:
    names = recipe.schema.class_names
    metrics = metrics_from_y_pred(y_rows, pred_rows, class_names=names)

    d = store.stage_dir("08_eval")
    sub = d / variant_name
    sub.mkdir(parents=True, exist_ok=True)

    # predictions table
    d2 = store.stage_dir("02_split")
    manifest = pd.read_csv(d2 / "target_manifest.csv")
    out = manifest.copy()
    out["y"] = y_rows
    out["pred_y"] = pred_rows
    out["pred_label"] = [names[i] if 0 <= i < len(names) else str(i) for i in pred_rows]
    out.to_csv(sub / "predictions.csv", index=False)

    payload = {
        "stage": "08_eval",
        "variant": variant_name,
        "role": "Single locked open of target/test. No HP re-tune. "
        "Compare to sealed target if provided.",
        "why_not_other": "Multiple peeks at test → selection bias; sealed claim requires one shot.",
        "protocol": recipe.protocol.to_dict(),
        "metrics": metrics,
    }
    if expected_macro_f1 is not None:
        got = metrics["macro_f1_4class"]
        payload["expected_macro_f1"] = expected_macro_f1
        payload["abs_diff"] = abs(got - expected_macro_f1)
        payload["match"] = bool(abs(got - expected_macro_f1) <= tol)

    store.write_json(sub / "metrics.json", payload)
    if variant_name == "full":
        store.write_stage_meta("08_eval", payload)
        store.write_json(store.run_dir / "final_metrics.json", payload)

    return payload
