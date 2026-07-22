"""Stage 07 — execute declarative class-interaction cascade + material decode.

No hard-coded class indices. Steps read as:
  when pred ∈ when_pred_in AND gates(scores, thresholds) → set_pred_to
Material:
  when pred ∈ apply_when AND not protect → argmax(log soft[decode] + bias)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.artifacts import ArtifactStore
from core.cascade_engine import CascadeRuntimeFlags, apply_fusion_program
from core.fusion_spec import FusionSpec
from core.pool import expand_to_rows
from core.schema import Recipe
from stages.s06_detectors import load_target_scores


# Back-compat alias for older imports
class CascadeFlags(CascadeRuntimeFlags):
    """Legacy flag object: use_amb_lift / use_secondary map to step ids."""

    def __init__(
        self,
        use_base: bool = True,
        use_amb_lift: bool = True,
        use_secondary: bool = True,
        use_material: bool = True,
        **kwargs,
    ):
        step_enabled = {
            "amb_lift": use_amb_lift,
            "secondary": use_secondary,
        }
        step_enabled.update(kwargs.get("step_enabled", {}))
        super().__init__(
            use_base=use_base,
            step_enabled=step_enabled,
            use_material=use_material,
        )


def apply_cascade(
    pred_base: np.ndarray,
    soft: np.ndarray,
    ts: np.ndarray | None = None,
    cs: np.ndarray | None = None,
    bins: np.ndarray | None = None,
    tr: np.ndarray | None = None,
    *,
    scores: dict[str, np.ndarray] | None = None,
    spec: FusionSpec | None = None,
    flags: CascadeRuntimeFlags | None = None,
    # legacy unused kwargs accepted for signature compatibility
    ts_th: float | None = None,
    cs_th: float | None = None,
    img_th: float | None = None,
    img_cs: float | None = None,
    b_leaf: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Prefer (scores, spec). Legacy score arrays mapped if provided."""
    if spec is None:
        raise ValueError("apply_cascade requires FusionSpec")
    if scores is None:
        if ts is None or cs is None or bins is None or tr is None:
            raise ValueError("Need scores dict or legacy ts/cs/bins/tr arrays")
        scores = {
            "trunk_score_mm": ts,
            "contact_score_mm": cs,
            "contact_score_image": bins,
            "trunk_score_image": tr,
        }
    pred, snaps, _log = apply_fusion_program(
        pred_base, soft, scores, spec, flags=flags
    )
    return pred, snaps


def run(
    store: ArtifactStore,
    recipe: Recipe,
    *,
    flags: CascadeRuntimeFlags | None = None,
    variant_name: str = "full",
    scores_override: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    spec = FusionSpec.from_recipe(recipe)
    flags = flags or CascadeRuntimeFlags()

    d5 = store.stage_dir("05_base_probs")
    d2 = store.stage_dir("02_split")
    d4 = store.stage_dir("04_pooled")

    pred_base = store.read_npy(d5 / "target_pred_base.npy")
    soft = store.read_npy(d5 / "target_p_meta.npy")
    scores = scores_override or load_target_scores(store, spec)

    pred_seg, snaps, log = apply_fusion_program(
        pred_base, soft, scores, spec, flags=flags
    )

    inv = store.read_npy(d4 / "target_inverse.npy")
    pred_rows = expand_to_rows(pred_seg, inv)
    y_rows = store.read_npy(d2 / "target_y.npy")
    y_seg = store.read_npy(d4 / "target_y_pooled.npy")

    d = store.stage_dir("07_fusion")
    sub = d / variant_name
    sub.mkdir(parents=True, exist_ok=True)
    store.write_npy(sub / "pred_segment.npy", pred_seg)
    store.write_npy(sub / "pred_rows.npy", pred_rows)
    store.write_npy(sub / "y_rows.npy", y_rows)
    store.write_npy(sub / "y_segment.npy", y_seg)
    for name, arr in snaps.items():
        store.write_npy(sub / f"snap_{name}.npy", arr)
    for det_id, arr in scores.items():
        store.write_npy(sub / f"score_{det_id}.npy", np.asarray(arr, dtype=np.float64))
    store.write_npy(sub / "soft_meta.npy", soft)
    store.write_json(sub / "interaction_log.json", log)
    store.write_json(sub / "fusion_spec.json", spec.to_public_dict())

    meta = {
        "stage": "07_fusion",
        "variant": variant_name,
        "flags": {
            "use_base": flags.use_base,
            "use_material": flags.use_material,
            "step_enabled": flags.step_enabled,
        },
        "role": "Ordered class-interaction program from recipe (declarative).",
        "locked": spec.locked,
        "lock_note": spec.lock_note,
        "cascade_step_ids": [s.id for s in spec.cascade_steps],
        "interaction_log": log,
        "parameter_catalog": spec.parameter_catalog(),
        "n_segment": int(len(pred_seg)),
        "n_rows": int(len(pred_rows)),
    }
    store.write_json(sub / "fusion_meta.json", meta)
    if variant_name == "full":
        store.write_stage_meta("07_fusion", meta)
    return {
        "pred_seg": pred_seg,
        "pred_rows": pred_rows,
        "y_rows": y_rows,
        "y_seg": y_seg,
        "meta": meta,
        "spec": spec,
        "scores": scores,
    }
