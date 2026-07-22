"""Stage 06 — fit source-only residual detectors from declarative FusionSpec.

Each detector has:
  - named positive_classes (class interaction semantics)
  - feature packs (source/target)
  - fit knobs with meanings (C, seed, …)
Scores are stored under the detector id for cascade gates to reference.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.artifacts import ArtifactStore
from core.cascade_engine import fit_binary_detector, hstack_features, positive_proba
from core.fusion_spec import FusionSpec, SpecError
from core.schema import Recipe


def _load_mod(store: ArtifactStore, name: str, split: str) -> np.ndarray:
    d4 = store.stage_dir("04_pooled")
    if name.startswith("view:"):
        if split != "source":
            raise SpecError(f"view feature {name} is source-only; cannot load for {split}")
        view = name.split(":", 1)[1]
        return store.read_npy(d4 / f"view_{view}_source_X_pooled.npy")
    return store.read_npy(d4 / f"{name}_{split}_X_pooled.npy")


def run(store: ArtifactStore, recipe: Recipe) -> dict[str, Any]:
    spec = FusionSpec.from_recipe(recipe)
    d4 = store.stage_dir("04_pooled")
    ys = store.read_npy(d4 / "source_y_pooled.npy")
    d = store.stage_dir("06_detectors")

    score_index: dict[str, Any] = {}
    for det_id, det in spec.detectors.items():
        X_s = hstack_features(
            lambda n, sp: _load_mod(store, n, sp),
            det.feature_pack_source,
            "source",
        )
        X_t = hstack_features(
            lambda n, sp: _load_mod(store, n, sp),
            det.feature_pack_target,
            "target",
        )
        y_bin = det.positive_mask(ys, spec.classes)
        model = fit_binary_detector(X_s, y_bin, det.fit)
        store.write_pickle(d / f"detector_{det_id}.pkl", model)

        s_src = positive_proba(model, X_s).astype(np.float64)
        s_tgt = positive_proba(model, X_t).astype(np.float64)
        store.write_npy(d / f"source_{det_id}.npy", s_src)
        store.write_npy(d / f"target_{det_id}.npy", s_tgt)
        # also pack features for audit
        store.write_npy(d / f"X_{det_id}_source.npy", X_s)
        store.write_npy(d / f"X_{det_id}_target.npy", X_t)

        score_index[det_id] = {
            "meaning": det.meaning,
            "positive_classes": list(det.positive_classes),
            "group": det.group,
            "feature_pack_source": list(det.feature_pack_source),
            "feature_pack_target": list(det.feature_pack_target),
            "fit": det.fit.to_dict(),
            "X_source_shape": list(X_s.shape),
            "X_target_shape": list(X_t.shape),
            "positive_rate_source": float(y_bin.mean()),
        }

    # freeze full fusion public graph + parameter catalog
    store.write_json(d / "fusion_spec.json", spec.to_public_dict())
    store.write_json(d / "parameter_catalog.json", spec.parameter_catalog())

    meta = {
        "stage": "06_detectors",
        "role": "Source-only residual binary heads. Positive classes and feature packs "
        "are declared in the recipe so class interactions stay explicit.",
        "fit_on": "source_only",
        "detectors": score_index,
        "locked": spec.locked,
        "lock_note": spec.lock_note,
    }
    store.write_stage_meta("06_detectors", meta)
    store.write_json(d / "detectors_summary.json", meta)
    return meta


def load_target_scores(store: ArtifactStore, spec: FusionSpec) -> dict[str, np.ndarray]:
    d = store.stage_dir("06_detectors")
    return {
        det_id: store.read_npy(d / f"target_{det_id}.npy")
        for det_id in spec.detectors
    }
