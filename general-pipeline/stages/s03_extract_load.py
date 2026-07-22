"""Stage 03 — load (or register) modality feature matrices.

Why this stage exists
---------------------
Features are expensive and reusable. We cache X matrices per modality/split
so fusion / ablation can recombine without re-extracting.

This stage prefers precomputed caches listed in the recipe. Optional extractors
can be plugged later; for sealed tree data we only load.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from core.artifacts import ArtifactStore
from core.paths import resolve_path
from core.schema import Recipe


def _load_feature(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Feature missing: {path}")
    return np.load(path).astype(np.float32)


def run(store: ArtifactStore, recipe: Recipe, *, n_source: int, n_target: int) -> dict[str, Any]:
    feat_cfg = recipe.features
    modalities = feat_cfg.get("modalities", {})
    d = store.stage_dir("03_features")
    loaded: dict[str, dict[str, Any]] = {}

    for name, spec in modalities.items():
        src_path = resolve_path(spec["source"])
        tgt_path = resolve_path(spec["target"])
        xs = _load_feature(src_path)
        xt = _load_feature(tgt_path)
        if xs.shape[0] != n_source:
            raise ValueError(
                f"{name} source rows {xs.shape[0]} != manifest {n_source}"
            )
        if xt.shape[0] != n_target:
            raise ValueError(
                f"{name} target rows {xt.shape[0]} != manifest {n_target}"
            )
        store.write_npy(d / f"{name}_source_X.npy", xs)
        store.write_npy(d / f"{name}_target_X.npy", xt)
        loaded[name] = {
            "source_shape": list(xs.shape),
            "target_shape": list(xt.shape),
            "source_path": str(src_path),
            "target_path": str(tgt_path),
            "dim": int(xs.shape[1]),
            "role": spec.get("role", "embedding"),
        }

    # Optional stress/view feature only on source (for detectors fit)
    views = feat_cfg.get("source_views", {})
    for name, path_str in views.items():
        p = resolve_path(path_str)
        x = _load_feature(p)
        if x.shape[0] != n_source:
            raise ValueError(f"view {name} rows {x.shape[0]} != source {n_source}")
        store.write_npy(d / f"view_{name}_source_X.npy", x)
        loaded[f"view:{name}"] = {
            "source_shape": list(x.shape),
            "source_path": str(p),
            "dim": int(x.shape[1]),
            "role": "source_only_view",
        }

    meta = {
        "stage": "03_features",
        "role": "Cache modality embeddings (audio handcrafted, SSL audio, image). "
        "Separation of extract vs train lets ablation swap modalities without re-decode.",
        "why_not_skip": "Raw waveforms/images are too heavy to re-read every fusion trial; "
        "shared caches also guarantee identical inputs across ablations.",
        "modalities": loaded,
    }
    store.write_stage_meta("03_features", meta)
    store.write_json(d / "feature_index.json", meta)
    return {"modalities": loaded, "meta": meta}
