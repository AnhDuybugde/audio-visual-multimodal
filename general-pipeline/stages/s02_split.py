"""Stage 02 — load source/target manifests (why: lock selection vs test rows)."""
from __future__ import annotations

from typing import Any

import numpy as np

from core.artifacts import ArtifactStore
from core.manifest import load_manifest
from core.paths import resolve_path
from core.pool import group_keys
from core.schema import Recipe


def run(store: ArtifactStore, recipe: Recipe) -> dict[str, Any]:
    src_csv = resolve_path(recipe.source_csv)
    tgt_csv = resolve_path(recipe.target_csv)
    src_dir = resolve_path(recipe.source_media_dir)
    tgt_dir = resolve_path(recipe.target_media_dir)

    source = load_manifest(
        src_csv, src_dir, source=recipe.protocol.source_name, schema=recipe.schema
    )
    target = load_manifest(
        tgt_csv, tgt_dir, source=recipe.protocol.target_name, schema=recipe.schema
    )

    src_seg = group_keys(source.audio_file, recipe.schema.group_strip_regex)
    tgt_seg = group_keys(target.audio_file, recipe.schema.group_strip_regex)

    d = store.stage_dir("02_split")
    source.to_csv(d / "source_manifest.csv", index=False)
    target.to_csv(d / "target_manifest.csv", index=False)
    store.write_npy(d / "source_y.npy", source.y.to_numpy(np.int64))
    store.write_npy(d / "target_y.npy", target.y.to_numpy(np.int64))
    store.write_npy(d / "source_segment_keys.npy", src_seg.astype(object))
    store.write_npy(d / "target_segment_keys.npy", tgt_seg.astype(object))

    meta = {
        "stage": "02_split",
        "role": "Materialize selection (source) vs locked test (target) tables. "
        "In domain_shift mode, target must never enter HP search.",
        "why_not_skip": "Mixing splits = data leakage; metrics become untrustworthy.",
        "protocol_mode": recipe.protocol.mode,
        "source_n": int(len(source)),
        "target_n": int(len(target)),
        "source_n_segments": int(len(np.unique(src_seg))),
        "target_n_segments": int(len(np.unique(tgt_seg))),
        "source_class_counts": source.label.value_counts().to_dict(),
        "target_class_counts": target.label.value_counts().to_dict(),
        "forbid_target_in_selection": recipe.protocol.forbid_target_in_selection,
        "paths": {
            "source_csv": str(src_csv),
            "target_csv": str(tgt_csv),
        },
    }
    store.write_stage_meta("02_split", meta)
    store.write_json(d / "split_summary.json", meta)
    return {"source": source, "target": target, "meta": meta}
