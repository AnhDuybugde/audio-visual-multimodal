"""Ablation: toggle cascade step ids / material; drop modalities & refit detectors."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.artifacts import ArtifactStore
from core.cascade_engine import (
    CascadeRuntimeFlags,
    fit_binary_detector,
    flags_from_ablation_variant,
    hstack_features,
    positive_proba,
)
from core.fusion_spec import DetectorSpec, FusionSpec, SpecError
from core.metrics import metrics_from_y_pred
from core.pool import expand_to_rows
from core.schema import Recipe
from stages import s07_fusion_cascade, s08_lock_eval
from stages.s06_detectors import load_target_scores


def _load_mod(store: ArtifactStore, name: str, split: str) -> np.ndarray:
    d4 = store.stage_dir("04_pooled")
    if name.startswith("view:"):
        if split != "source":
            raise SpecError(f"view {name} source-only")
        view = name.split(":", 1)[1]
        return store.read_npy(d4 / f"view_{view}_source_X_pooled.npy")
    return store.read_npy(d4 / f"{name}_{split}_X_pooled.npy")


def _filter_pack(names: tuple[str, ...], drop: set[str]) -> list[str]:
    out = []
    for n in names:
        if n in drop:
            continue
        if n.startswith("view:"):
            # dropping audio_handcrafted also drops robot_mix views in tree recipe
            if "audio_handcrafted" in drop or n in drop:
                if n in drop or any(
                    d.startswith("view:") and d == n for d in drop
                ):
                    continue
            # if any view drop token matches
            if n in drop:
                continue
        out.append(n)
    # second pass: if drop contains view:x or audio_handcrafted
    filtered = []
    for n in out:
        skip = False
        for d in drop:
            if n == d:
                skip = True
            if d.startswith("view:") and n == d:
                skip = True
            if d == "audio_handcrafted" and (
                n == "audio_handcrafted" or n.startswith("view:")
            ):
                skip = True
            if n.startswith("view:") and d == n.split(":", 1)[1]:
                skip = True
        if not skip:
            filtered.append(n)
    return filtered


def refit_scores_with_modality_drop(
    store: ArtifactStore,
    spec: FusionSpec,
    drop_modalities: list[str],
) -> dict[str, np.ndarray]:
    drop = set(drop_modalities)
    d4 = store.stage_dir("04_pooled")
    ys = store.read_npy(d4 / "source_y_pooled.npy")
    scores: dict[str, np.ndarray] = {}

    for det_id, det in spec.detectors.items():
        src_pack = _filter_pack(det.feature_pack_source, drop)
        tgt_pack = _filter_pack(det.feature_pack_target, drop)
        if not src_pack or not tgt_pack:
            # inert score (always 0) — gates with thr>0 will not fire
            n_tgt = len(store.read_npy(d4 / "target_y_pooled.npy"))
            scores[det_id] = np.zeros(n_tgt, dtype=np.float64)
            continue
        X_s = hstack_features(lambda n, sp: _load_mod(store, n, sp), src_pack, "source")
        X_t = hstack_features(lambda n, sp: _load_mod(store, n, sp), tgt_pack, "target")
        y_bin = det.positive_mask(ys, spec.classes)
        model = fit_binary_detector(X_s, y_bin, det.fit)
        scores[det_id] = positive_proba(model, X_t).astype(np.float64)
    return scores


def run_ablations(store: ArtifactStore, recipe: Recipe) -> dict[str, Any]:
    spec = FusionSpec.from_recipe(recipe)
    ab_cfg = recipe.ablation or recipe.raw.get("ablation", {})
    variants = ab_cfg.get("variants", [])
    mod_drops = ab_cfg.get("modality_drop", [])

    d5 = store.stage_dir("05_base_probs")
    d4 = store.stage_dir("04_pooled")
    d2 = store.stage_dir("02_split")

    pred_base = store.read_npy(d5 / "target_pred_base.npy")
    soft = store.read_npy(d5 / "target_p_meta.npy")
    scores0 = load_target_scores(store, spec)
    inv = store.read_npy(d4 / "target_inverse.npy")
    y_rows = store.read_npy(d2 / "target_y.npy")

    rows: list[dict[str, Any]] = []
    full_f1 = None

    def _one(
        name: str,
        flags: CascadeRuntimeFlags,
        scores: dict[str, np.ndarray],
        kind: str,
    ) -> dict[str, Any]:
        out = s07_fusion_cascade.run(
            store,
            recipe,
            flags=flags,
            variant_name=name,
            scores_override=scores,
        )
        metrics = metrics_from_y_pred(
            y_rows, out["pred_rows"], class_names=recipe.schema.class_names
        )
        s08_lock_eval.run(
            store,
            recipe,
            pred_rows=out["pred_rows"],
            y_rows=y_rows,
            variant_name=name,
            expected_macro_f1=None,
        )
        return {
            "name": name,
            "kind": kind,
            "use_base": flags.use_base,
            "use_material": flags.use_material,
            "step_enabled": flags.step_enabled,
            "macro_f1_4class": metrics["macro_f1_4class"],
            "accuracy_4class": metrics["accuracy_4class"],
            "binary_macro_f1": metrics["binary_macro_f1"],
            "contact_macro_f1": metrics["contact_macro_f1"],
            "n": metrics["n"],
        }

    for v in variants:
        flags = flags_from_ablation_variant(v, spec)
        row = _one(v["name"], flags, scores0, kind="cascade_step")
        if v["name"] == "full":
            full_f1 = row["macro_f1_4class"]
        rows.append(row)
        print(f"[ablation] {row['name']:28s}  macro_f1={row['macro_f1_4class']:.4f}")

    for md in mod_drops:
        drop = list(md.get("drop_modalities") or md.get("drop_from_amb") or [])
        scores = refit_scores_with_modality_drop(store, spec, drop)
        flags = CascadeRuntimeFlags()  # full cascade
        # default enable all steps
        for s in spec.cascade_steps:
            flags.step_enabled[s.id] = True
        row = _one(md["name"], flags, scores, kind="modality")
        row["drop_modalities"] = drop
        row["drop_meaning"] = md.get("meaning", "")
        rows.append(row)
        print(f"[ablation] {row['name']:28s}  macro_f1={row['macro_f1_4class']:.4f}")

    if full_f1 is None and rows:
        full_f1 = next(
            (r["macro_f1_4class"] for r in rows if r["name"] == "full"),
            rows[0]["macro_f1_4class"],
        )

    for r in rows:
        r["delta_vs_full"] = float(r["macro_f1_4class"] - (full_f1 or 0.0))
        r["drop_vs_full"] = float((full_f1 or 0.0) - r["macro_f1_4class"])

    rows_sorted = sorted(rows, key=lambda x: -x["macro_f1_4class"])
    summary = {
        "recipe_id": recipe.recipe_id,
        "full_macro_f1": full_f1,
        "n_variants": len(rows),
        "class_interaction_graph": {
            "cascade_steps": [
                {
                    "id": s.id,
                    "when_pred_in": list(s.when_pred_in),
                    "set_pred_to": s.set_pred_to,
                    "meaning": s.meaning,
                }
                for s in spec.cascade_steps
            ],
            "material": None
            if not spec.material
            else {
                "apply_when_pred_in": list(spec.material.apply_when_pred_in),
                "protect_classes": list(spec.material.protect_classes),
                "logit_bias": spec.material.logit_bias,
            },
        },
        "parameter_catalog": spec.parameter_catalog(),
        "variants": rows_sorted,
        "interpretation": (
            "drop_vs_full > 0 means that interaction step/modality helps the locked claim."
        ),
    }
    store.write_json(store.ablations / "summary.json", summary)

    csv_path = store.ablations / "summary.csv"
    if rows:
        fields = [
            "name",
            "kind",
            "macro_f1_4class",
            "drop_vs_full",
            "delta_vs_full",
            "accuracy_4class",
            "binary_macro_f1",
            "contact_macro_f1",
            "n",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows_sorted:
                w.writerow(r)

    # also dump human-readable parameter catalog at run root
    store.write_json(store.run_dir / "parameter_catalog.json", spec.parameter_catalog())
    store.write_json(store.run_dir / "class_interaction_graph.json", summary["class_interaction_graph"])

    return summary
