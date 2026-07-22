"""Stage 04 — segment-mean pool (why: fuse at decision unit, not every window)."""
from __future__ import annotations

from typing import Any

import numpy as np

from core.artifacts import ArtifactStore
from core.pool import pool_mean
from core.schema import Recipe


def run(store: ArtifactStore, recipe: Recipe) -> dict[str, Any]:
    d3 = store.stage_dir("03_features")
    d2 = store.stage_dir("02_split")
    d4 = store.stage_dir("04_pooled")

    src_keys = np.load(d2 / "source_segment_keys.npy", allow_pickle=True)
    tgt_keys = np.load(d2 / "target_segment_keys.npy", allow_pickle=True)
    ys = np.load(d2 / "source_y.npy")
    yt = np.load(d2 / "target_y.npy")

    index = store.read_json(d3 / "feature_index.json")
    pooled_meta: dict[str, Any] = {}

    for name, info in index["modalities"].items():
        if name.startswith("view:"):
            view = name.split(":", 1)[1]
            x = store.read_npy(d3 / f"view_{view}_source_X.npy")
            u, inv, px, py = pool_mean(src_keys, x, ys)
            store.write_npy(d4 / f"view_{view}_source_X_pooled.npy", px)
            store.write_npy(d4 / "source_segment_ids.npy", u.astype(object))
            store.write_npy(d4 / "source_inverse.npy", inv.astype(np.int64))
            store.write_npy(d4 / "source_y_pooled.npy", py)
            pooled_meta[name] = {"pooled_shape": list(px.shape), "n_segments": len(u)}
            continue

        xs = store.read_npy(d3 / f"{name}_source_X.npy")
        xt = store.read_npy(d3 / f"{name}_target_X.npy")
        us, invs, pxs, pys = pool_mean(src_keys, xs, ys)
        ut, invt, pxt, pyt = pool_mean(tgt_keys, xt, yt)
        store.write_npy(d4 / f"{name}_source_X_pooled.npy", pxs)
        store.write_npy(d4 / f"{name}_target_X_pooled.npy", pxt)
        store.write_npy(d4 / "source_segment_ids.npy", us.astype(object))
        store.write_npy(d4 / "target_segment_ids.npy", ut.astype(object))
        store.write_npy(d4 / "source_inverse.npy", invs.astype(np.int64))
        store.write_npy(d4 / "target_inverse.npy", invt.astype(np.int64))
        store.write_npy(d4 / "source_y_pooled.npy", pys)
        store.write_npy(d4 / "target_y_pooled.npy", pyt)
        pooled_meta[name] = {
            "source_pooled": list(pxs.shape),
            "target_pooled": list(pxt.shape),
        }

    meta = {
        "stage": "04_pooled",
        "role": "Aggregate window-level embeddings to segment (decision) level. "
        "Detectors and base logits align on the same group key.",
        "why_not_other": "Window-level fusion overfits short bursts and misaligns "
        "with base segment soft scores; max-pool is more brittle to noise.",
        "pooled": pooled_meta,
        "n_source_segments": int(len(np.unique(src_keys))),
        "n_target_segments": int(len(np.unique(tgt_keys))),
    }
    store.write_stage_meta("04_pooled", meta)
    store.write_json(d4 / "pool_summary.json", meta)
    return meta
