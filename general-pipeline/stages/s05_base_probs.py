"""Stage 05 — base segment soft probabilities + hard preds.

Base multi-head tensors are external; *decode* of heads is declarative via
fusion.base_decode (class names, not hard-coded indices).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.artifacts import ArtifactStore
from core.fusion_spec import FusionSpec
from core.paths import resolve_path
from core.schema import Recipe


def run(store: ArtifactStore, recipe: Recipe) -> dict[str, Any]:
    base_cfg = recipe.base
    path = resolve_path(base_cfg["segment_outputs"])
    z = np.load(path, allow_pickle=True)
    ids = z["segment_ids"].astype(str)

    heads = {
        "pred_h": z["pred_h"].astype(np.int64),
        "pred_m": z["pred_m"].astype(np.int64),
    }
    soft_key = "p_meta"
    p_meta = z["p_meta"].astype(np.float64)

    spec = FusionSpec.from_recipe(recipe)
    pred = spec.base_decode.decode_hard(heads, spec.classes, soft=p_meta)

    d = store.stage_dir("05_base_probs")
    store.write_npy(d / "segment_ids.npy", ids.astype(object))
    store.write_npy(d / "pred_base.npy", pred)
    store.write_npy(d / "pred_h.npy", heads["pred_h"])
    store.write_npy(d / "pred_m.npy", heads["pred_m"])
    store.write_npy(d / "p_meta.npy", p_meta)
    if "p_h" in z.files:
        store.write_npy(d / "p_h.npy", z["p_h"].astype(np.float64))

    d4 = store.stage_dir("04_pooled")
    tgt_ids = np.load(d4 / "target_segment_ids.npy", allow_pickle=True).astype(str)
    order = {k: i for i, k in enumerate(ids)}
    missing = [k for k in tgt_ids if k not in order]
    if missing:
        raise KeyError(
            f"Base artifact missing {len(missing)} target segments, e.g. {missing[:3]}"
        )

    pred_t = np.array([pred[order[k]] for k in tgt_ids], dtype=np.int64)
    soft_t = np.array([p_meta[order[k]] for k in tgt_ids], dtype=np.float64)
    store.write_npy(d / "target_pred_base.npy", pred_t)
    store.write_npy(d / "target_p_meta.npy", soft_t)
    store.write_npy(d / "target_segment_ids_aligned.npy", tgt_ids.astype(object))

    meta = {
        "stage": "05_base_probs",
        "role": "Provide backbone multi-class soft/hard predictions at segment level.",
        "base_decode": {
            "type": spec.base_decode.type,
            "meaning": spec.base_decode.meaning,
            "preferred_class": spec.base_decode.preferred_class,
        },
        "source_path": str(path),
        "n_base_segments": int(len(ids)),
        "n_target_aligned": int(len(tgt_ids)),
        "soft_key": soft_key,
        "p_meta_shape": list(p_meta.shape),
        "class_names": list(spec.classes.names),
    }
    store.write_stage_meta("05_base_probs", meta)
    store.write_json(d / "base_summary.json", meta)
    return meta
