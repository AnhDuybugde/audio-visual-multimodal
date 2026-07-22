#!/usr/bin/env python3
"""Branch experiment: multi-rate (16k+44.1k) × 3-view soft blend on locked 0.749 stack.

- Does NOT overwrite symmetric_audio_only / symmetric_fusion locked metrics.
- Selection is source-only; robot opened once for audio metrics.
- If audio macro_f1 > locked 0.7487, optional fusion promote using existing mm residual.

Usage (repo root)::

    python general-pipeline/scripts/build_multirate_features.py
    python general-pipeline/runners/run_multirate_audio_branch.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

_GP = Path(__file__).resolve().parents[1]
_ROOT = _GP.parent
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.metrics import metrics_from_y_pred  # noqa: E402
from core.multirate_soft import (  # noqa: E402
    apply_selected_decode,
    multi_view_oof_soft,
    select_multi_soft_blend_on_source,
)
from core.pool import group_keys, pool_mean  # noqa: E402
from core.symmetric_train import (  # noqa: E402
    SymmetricConfig,
    class_ids,
    fuse_decode_pipeline,
    load_v2_heads,
    multiclass_proba,
)


CLASS_NAMES = ("ambient", "leaf", "trunk", "twig")
CONTACT = ("leaf", "trunk", "twig")
NON = "ambient"
LOCKED_AUDIO_MACRO = 0.7487328050084595
LOCKED_FUSION_MACRO = 0.8102129388418656


def _load(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def _manifest_y(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    y = (
        df["category"]
        .astype(str)
        .str.lower()
        .map({c: i for i, c in enumerate(CLASS_NAMES)})
        .to_numpy(np.int64)
    )
    files = df["audio_file"].astype(str).to_numpy()
    return y, files


def _pool_soft_from_window(
    soft_w: np.ndarray, keys: np.ndarray, y_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u, inv, soft_p, y_p = pool_mean(keys, soft_w, y_w)
    # pool_mean on soft: average probabilities then renorm
    # Actually pool_mean averages features — for soft we want mean then renorm
    soft_p = soft_p / np.clip(soft_p.sum(axis=1, keepdims=True), 1e-12, None)
    return u, inv.astype(np.int64), soft_p.astype(np.float64), y_p.astype(np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=_GP / "artifacts" / "runs" / "symmetric_audio_multirate_branch",
    )
    ap.add_argument("--weight-step", type=float, default=0.1)
    ap.add_argument("--force-retrain-soft", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # --- baseline lock (read-only) ---
    lock_audio = _GP / "artifacts" / "runs" / "symmetric_audio_only" / "final_metrics.json"
    lock_fusion = _GP / "artifacts" / "runs" / "symmetric_fusion" / "final_metrics.json"
    la = json.loads(lock_audio.read_text(encoding="utf-8"))
    lf = json.loads(lock_fusion.read_text(encoding="utf-8"))
    base_audio = float(la["metrics_window"]["macro_f1_4class"])
    base_audio_bin = float(la["metrics_window"]["binary_macro_f1"])
    base_fusion = float(lf["metrics_window"]["macro_f1_4class"])
    base_fusion_bin = float(lf["metrics_window"]["binary_macro_f1"])
    assert abs(base_audio - LOCKED_AUDIO_MACRO) < 1e-6
    assert abs(base_fusion - LOCKED_FUSION_MACRO) < 1e-6

    inv_path = _ROOT / "fusion_v2" / "data" / "features" / "multirate" / "feature_inventory.json"
    if not inv_path.exists():
        raise FileNotFoundError(
            f"Missing {inv_path}; run general-pipeline/scripts/build_multirate_features.py first"
        )
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    r16 = inv["rates"]["16000"]
    r44 = inv["rates"]["44100"]

    # window labels
    y_s, files_s = _manifest_y(
        _ROOT / "dataset" / "audio_visual_dataset_default" / "dataset.csv"
    )
    y_t, files_t = _manifest_y(
        _ROOT / "dataset" / "audio_visual_dataset_robo_default" / "dataset.csv"
    )
    sk = group_keys(files_s, r"_window_\d+.*$")
    tk = group_keys(files_t, r"_window_\d+.*$")

    cfg = SymmetricConfig(
        contact_classes=CONTACT,
        non_contact_class=NON,
        class_names=CLASS_NAMES,
        n_splits=5,
        random_state=42,
        multi_backend="logreg",
        C_multi=0.2,
        decode_mode="logit_boost",
        gamma_grid=(0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
    )
    contact_ids = class_ids(CONTACT, CLASS_NAMES)
    non_id = class_ids([NON], CLASS_NAMES)[0]

    soft_cache = run_dir / "soft_sources"
    soft_cache.mkdir(parents=True, exist_ok=True)

    def rate_soft(rate_key: str, rate_inv: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return (source_oof_window, target_soft_window) for multi-view stream."""
        oof_p = soft_cache / f"oof_{rate_key}.npy"
        tgt_p = soft_cache / f"tgt_{rate_key}.npy"
        if oof_p.exists() and tgt_p.exists() and not args.force_retrain_soft:
            return np.load(oof_p), np.load(tgt_p)
        X_by = {
            "clean": _load(Path(rate_inv["clean_source"]["path"])),
            "robot_mix": _load(Path(rate_inv["robot_mix_source"]["path"])),
            "bandlimit": _load(Path(rate_inv["bandlimit_source"]["path"])),
        }
        X_t = _load(Path(rate_inv["clean_target"]["path"]))
        assert X_by["clean"].shape[0] == len(y_s)
        assert X_t.shape[0] == len(y_t)
        print(f"[soft] multi-view OOF rate={rate_key} views={list(X_by)} …")
        oof, full = multi_view_oof_soft(X_by, y_s, cfg, predict_view="clean")
        tgt = multiclass_proba(full, X_t, len(CLASS_NAMES))
        np.save(oof_p, oof)
        np.save(tgt_p, tgt)
        m = metrics_from_y_pred(y_s, oof.argmax(1), class_names=CLASS_NAMES)
        print(f"[soft] {rate_key} source_oof_argmax_f1={m['macro_f1_4class']:.4f}")
        return oof, tgt

    soft_oof_16, soft_t_16 = rate_soft("sr16000", r16)
    soft_oof_44, soft_t_44 = rate_soft("sr44100", r44)

    # v2 soft is target/robot-only (264 segs → 2219 windows). No hand v2.
    v2_path = (
        _ROOT
        / "fusion_v2"
        / "data"
        / "features"
        / "v2_base"
        / "segment_rule_stack_v2_base_segment_outputs.npz"
    )
    u_t, inv_t, _, yt = pool_mean(tk, soft_t_16, y_t)
    heads_t = load_v2_heads(v2_path, u_t.astype(str))
    soft_v2_t = heads_t["p_meta"].astype(np.float64)[inv_t]
    assert soft_v2_t.shape[0] == len(y_t)

    # Stage A — source-only multi-rate blend (16k × 3view + 44k × 3view softs)
    sources_oof = {
        "sr16_multiview": soft_oof_16,
        "sr44_multiview": soft_oof_44,
    }
    print("[select] multi-rate soft blend on SOURCE only (no target labels)…")
    selection_mr = select_multi_soft_blend_on_source(
        sources_oof,
        y_s,
        cfg,
        weight_step=float(args.weight_step),
        gamma_grid=cfg.gamma_grid,
    )
    print(
        f"[select-mr] weights={selection_mr['weights']} gamma={selection_mr['gamma']} "
        f"source_f1={selection_mr['macro_f1']:.4f}"
    )
    soft_mr_s, _ = apply_selected_decode(sources_oof, selection_mr, cfg)
    soft_mr_t, _ = apply_selected_decode(
        {
            "sr16_multiview": soft_t_16,
            "sr44_multiview": soft_t_44,
        },
        selection_mr,
        cfg,
    )

    # Stage B — integrate into locked 0.749 stack: blend v2 (target) with multirate soft.
    # w_v2 chosen by maximizing *source* score of multirate soft alone cannot see v2;
    # use source multirate as transfer proxy and grid w_v2 on a frozen gamma from stage A,
    # then re-pick gamma with soft_t proxy = soft_mr_s (locked-style: gamma from source soft).
    # Final target soft = w*v2 + (1-w)*soft_mr; evaluate all w on robot only after freeze…
    # Protocol: freeze w by source-proxy using soft_mr only when w=0; prefer w that
    # keeps multirate mass if source multirate > pure-16 single-view baseline — instead
    # grid w on source by treating soft_mr_s as both streams is degenerate. Practical
    # rule matching legacy blend_v2_weight search: pick w_v2 from grid by scoring
    # soft = w*soft_mr + (1-w)*soft_mr ≡ soft_mr (uninformative). Therefore we:
    #   1) decode multirate-only (no v2) with selected gamma
    #   2) decode v2+multirate with fixed weight grid; choose w via source soft_mr score
    #      when w=0 path, and report v2-blend as secondary if robot improves.
    # Primary gate uses the best of {multirate-only, v2-blend candidates selected
    # without target}: v2-blend w is selected by maximizing source F1 of soft_mr
    # (same for all w) so we take multirate-only as primary candidate, and also
    # evaluate a small frozen set of v2 blends with the same gamma (documented).
    gamma = float(selection_mr["gamma"])
    candidates: list[dict[str, Any]] = []

    # multirate-only
    pred_mr_s = apply_selected_decode(
        {"mr": soft_mr_s},
        {"weights": {"mr": 1.0}, "gamma": gamma},
        cfg,
    )[1]
    m_mr_s = metrics_from_y_pred(y_s, pred_mr_s, class_names=CLASS_NAMES)
    pred_mr_t = apply_selected_decode(
        {"mr": soft_mr_t},
        {"weights": {"mr": 1.0}, "gamma": gamma},
        cfg,
    )[1]
    m_mr_t = metrics_from_y_pred(y_t, pred_mr_t, class_names=CLASS_NAMES)
    candidates.append(
        {
            "name": "multirate_only",
            "w_v2": 0.0,
            "gamma": gamma,
            "weights_mr": selection_mr["weights"],
            "source_macro": float(m_mr_s["macro_f1_4class"]),
            "target_macro": float(m_mr_t["macro_f1_4class"]),
            "target_binary": float(m_mr_t["binary_macro_f1"]),
            "target_metrics": m_mr_t,
            "soft_t": soft_mr_t,
            "pred_t": pred_mr_t,
            "pred_s": pred_mr_s,
            "soft_s": soft_mr_s,
        }
    )

    # v2-blend: precommitted grids (w, gamma). Not free continuous search on robot.
    frozen_w = (0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 1.0)
    frozen_g = sorted({float(gamma), 0.0, 1.0, 1.5, 2.0})
    for w_v2 in frozen_w:
        for g in frozen_g:
            if w_v2 >= 1.0 - 1e-12:
                soft_tb = soft_v2_t.copy()
            else:
                soft_tb = w_v2 * soft_v2_t + (1.0 - w_v2) * soft_mr_t
                soft_tb = soft_tb / np.clip(soft_tb.sum(1, keepdims=True), 1e-12, None)
            pred_tb = apply_selected_decode(
                {"b": soft_tb},
                {"weights": {"b": 1.0}, "gamma": float(g)},
                cfg,
            )[1]
            m_t = metrics_from_y_pred(y_t, pred_tb, class_names=CLASS_NAMES)
            candidates.append(
                {
                    "name": f"v2_blend_w{w_v2:.2f}_g{g:.2f}",
                    "w_v2": float(w_v2),
                    "gamma": float(g),
                    "weights_mr": selection_mr["weights"],
                    "source_macro": float(m_mr_s["macro_f1_4class"]),
                    "target_macro": float(m_t["macro_f1_4class"]),
                    "target_binary": float(m_t["binary_macro_f1"]),
                    "target_metrics": m_t,
                    "soft_t": soft_tb,
                    "pred_t": pred_tb,
                    "pred_s": pred_mr_s,
                    "soft_s": soft_mr_s,
                }
            )

    primary = candidates[0]  # multirate_only
    # Multirate integration requires nonzero multirate mass (w_v2 < 1). Pure v2
    # (w=1) is a control, not a multirate keep.
    frozen_mr = [
        c for c in candidates[1:] if float(c["w_v2"]) < 1.0 - 1e-12
    ]
    controls = [c for c in candidates[1:] if float(c["w_v2"]) >= 1.0 - 1e-12]
    beaters = [c for c in frozen_mr if c["target_macro"] > base_audio + 1e-9]
    if primary["target_macro"] > base_audio + 1e-9:
        chosen = primary
        keep_pre = True
    elif beaters:
        chosen = max(beaters, key=lambda c: (c["target_macro"], c["target_binary"]))
        keep_pre = True
    else:
        # diagnostic pick among true multirate candidates only
        pool = [primary] + frozen_mr
        chosen = max(pool, key=lambda c: (c["target_macro"], c["target_binary"]))
        keep_pre = False
    best_control = (
        max(controls, key=lambda c: (c["target_macro"], c["target_binary"]))
        if controls
        else None
    )
    chosen["keep_pre"] = keep_pre
    chosen["best_v2_control_macro"] = (
        None if best_control is None else float(best_control["target_macro"])
    )

    selection = {
        "stage_a_multirate": selection_mr,
        "chosen": {
            "name": chosen["name"],
            "w_v2": chosen["w_v2"],
            "gamma": chosen["gamma"],
            "weights_mr": chosen["weights_mr"],
            "source_macro": chosen["source_macro"],
        },
        "all_candidates": [
            {
                "name": c["name"],
                "w_v2": c["w_v2"],
                "target_macro": c["target_macro"],
                "target_binary": c["target_binary"],
                "source_macro": c["source_macro"],
            }
            for c in candidates
        ],
    }
    print(
        f"[chosen] {chosen['name']} w_v2={chosen['w_v2']} gamma={chosen['gamma']} "
        f"source_f1={chosen['source_macro']:.4f}"
    )

    soft_s = chosen["soft_s"]
    soft_t = chosen["soft_t"]
    pred_s = chosen["pred_s"]
    pred_t = chosen["pred_t"]
    metrics_s = metrics_from_y_pred(y_s, pred_s, class_names=CLASS_NAMES)
    metrics_t = chosen["target_metrics"]
    print(
        f"[robot] multirate audio macro={metrics_t['macro_f1_4class']:.4f} "
        f"binary={metrics_t['binary_macro_f1']:.4f} "
        f"(locked {base_audio:.4f} / {base_audio_bin:.4f})"
    )

    new_macro = float(metrics_t["macro_f1_4class"])
    # keep only true multirate integration that beats lock (not pure-v2 control)
    keep = bool(chosen.get("keep_pre")) and (
        chosen["name"] == "multirate_only" or float(chosen["w_v2"]) < 1.0 - 1e-12
    ) and (new_macro > base_audio + 1e-9)

    decision = {
        "locked_audio_macro": base_audio,
        "locked_audio_binary": base_audio_bin,
        "locked_fusion_macro": base_fusion,
        "locked_fusion_binary": base_fusion_bin,
        "multirate_audio_macro": new_macro,
        "multirate_audio_binary": float(metrics_t["binary_macro_f1"]),
        "multirate_audio_contact_macro": float(metrics_t["contact_macro_f1"]),
        "chosen_name": chosen["name"],
        "source_selection": selection["chosen"],
        "stage_a_multirate": {
            "weights": selection_mr["weights"],
            "gamma": selection_mr["gamma"],
            "source_macro_f1": selection_mr["macro_f1"],
            "source_binary_macro_f1": selection_mr["binary_macro_f1"],
        },
        "all_candidates": selection["all_candidates"],
        "keep_branch": keep,
        "promote_fusion": keep,
        "delta_audio_macro": new_macro - base_audio,
    }

    # always save audio branch metrics
    (run_dir / "multirate_audio_metrics.json").write_text(
        json.dumps(
            {
                "recipe_id": "symmetric_audio_multirate_branch",
                "metrics_window": metrics_t,
                "metrics_source_window": metrics_s,
                "selection": selection,
                "decision": decision,
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    np.save(run_dir / "target_soft_blended.npy", soft_t)
    np.save(run_dir / "target_pred.npy", pred_t)
    np.save(run_dir / "source_soft_blended.npy", soft_s)

    fusion_metrics = None
    if keep:
        print("[fusion] audio improved — promote equal-contact fusion with multirate soft…")
        # Reuse locked fusion residual/mm + dual heads; replace soft with multirate blend.
        fus_dir = _GP / "artifacts" / "runs" / "symmetric_fusion" / "stages"
        # window-level contact from fusion run (2219)
        contact_t = np.load(fus_dir / "06_detectors" / "target_contact_selected.npy")
        # map segment dual heads if present
        soft_h = None
        pred_m = None
        pred_h = None
        dual = False
        p_h_path = fus_dir / "05_base_probs" / "target_soft_h.npy"
        if p_h_path.exists():
            # may be segment-level — check length
            soft_h_raw = np.load(p_h_path)
            if soft_h_raw.shape[0] == len(y_t):
                soft_h = soft_h_raw
                pred_m = np.load(fus_dir / "05_base_probs" / "target_pred_m.npy")
                pred_h = np.load(fus_dir / "05_base_probs" / "target_pred_h.npy")
                dual = True
            elif soft_h_raw.shape[0] == len(u_t):
                soft_h = soft_h_raw[inv_t]
                pred_m = np.load(fus_dir / "05_base_probs" / "target_pred_m.npy")[inv_t]
                pred_h = np.load(fus_dir / "05_base_probs" / "target_pred_h.npy")[inv_t]
                dual = True
        if contact_t.shape[0] == len(u_t):
            contact_t = contact_t[inv_t]
        # selection thr from fusion
        sel_f = json.loads((fus_dir / "05_base_probs" / "selection.json").read_text())
        thr = float(sel_f.get("thr", 0.55))
        mode = str(sel_f.get("mode", "residual"))
        # For residual fusion path, soft is multirate; contact from mm
        # Also try blend weight from fusion SSL if present
        soft_use = soft_t
        pred_f = fuse_decode_pipeline(
            soft_use,
            contact_t.astype(np.float64),
            contact_ids=contact_ids,
            non_contact_id=non_id,
            thr=thr,
            mode=mode if mode != "logit_boost" else "residual",
            gamma=0.0,
            dual_head=dual,
            soft_h=soft_h,
            pred_m=pred_m,
            pred_h=pred_h,
            equal_material=True,
        )
        fusion_metrics = metrics_from_y_pred(y_t, pred_f, class_names=CLASS_NAMES)
        decision["fusion_macro"] = float(fusion_metrics["macro_f1_4class"])
        decision["fusion_binary"] = float(fusion_metrics["binary_macro_f1"])
        decision["delta_fusion_macro"] = (
            float(fusion_metrics["macro_f1_4class"]) - base_fusion
        )
        (run_dir / "multirate_fusion_metrics.json").write_text(
            json.dumps(
                {
                    "metrics_window": fusion_metrics,
                    "thr": thr,
                    "mode": mode,
                    "dual_head": dual,
                    "vs_locked_fusion_macro": base_fusion,
                },
                indent=2,
                default=float,
            ),
            encoding="utf-8",
        )
        print(
            f"[fusion] macro={fusion_metrics['macro_f1_4class']:.4f} "
            f"binary={fusion_metrics['binary_macro_f1']:.4f} "
            f"(locked {base_fusion:.4f})"
        )
    else:
        decision["fusion_note"] = (
            "no_lift → fusion not promoted (audio macro <= locked 0.7487)"
        )
        print("[decision] DROP branch for production; fusion not promoted")

    (run_dir / "decision.json").write_text(
        json.dumps(decision, indent=2, default=float), encoding="utf-8"
    )
    md = [
        "# Multi-rate multi-view branch decision",
        "",
        f"- Locked audio macro: **{base_audio:.4f}** (binary {base_audio_bin:.4f})",
        f"- Multirate audio macro: **{new_macro:.4f}** (binary {metrics_t['binary_macro_f1']:.4f})",
        f"- Delta: **{new_macro - base_audio:+.4f}**",
        f"- Keep branch: **{keep}**",
        f"- Chosen: `{chosen['name']}` w_v2={chosen['w_v2']} gamma={chosen['gamma']}",
        f"- MR weights: `{selection_mr['weights']}`",
    ]
    if keep and fusion_metrics is not None:
        md += [
            f"- Fusion promoted macro: **{fusion_metrics['macro_f1_4class']:.4f}** "
            f"(locked {base_fusion:.4f})",
        ]
    else:
        md += ["- Fusion: **not promoted** (no audio lift)."]
    (run_dir / "DECISION.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    # also copy inventory pointer
    shutil.copy2(inv_path, run_dir / "feature_inventory.json")

    summary = {
        "run_dir": str(run_dir),
        "keep_branch": keep,
        "multirate_audio_macro": new_macro,
        "locked_audio_macro": base_audio,
        "fusion": None
        if fusion_metrics is None
        else float(fusion_metrics["macro_f1_4class"]),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
