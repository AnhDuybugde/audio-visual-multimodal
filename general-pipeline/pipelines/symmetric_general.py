"""E2E symmetric general pipelines: audio-only + fusion.

Prefer contact over non-contact; leaf/trunk/twig always equal.
Caches features, OOF soft, detectors, preds under run artifacts.

Fusion upgrades (v2):
- Multimodal contact residual (not just logit-boost on max(mm,image))
- Optional dual-head ambient→contact group lift (symmetric, no trunk prefer)
- Contact score mode (mm|max|min|image) selected on source OOF
- Image used for contact evidence packs, not for weak multi-class soft mix
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.artifacts import ArtifactStore
from core.manifest import load_manifest
from core.metrics import metrics_from_y_pred
from core.paths import default_run_dir, resolve_path
from core.pool import group_keys, pool_mean
from core.schema import load_recipe
from core.symmetric_train import (
    SymmetricConfig,
    blend_soft,
    class_ids,
    combine_contact_scores,
    decode,
    equal_material_remap,
    fair_hierarchical_heads,
    fit_contact_binary,
    fuse_decode_pipeline,
    load_v2_heads,
    multiclass_proba,
    oof_fair_hier_soft,
    oof_fair_meta_soft,
    oof_multiclass_and_contact,
    predict_fair_hier_soft,
    predict_fair_meta_soft,
    predict_proba_pos,
    select_hparams_on_source,
    select_soft_blend_hparams,
)


def _load_X(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path).astype(np.float32)


def _stack_modalities(
    store: ArtifactStore,
    modality_paths: dict[str, dict[str, str]],
    split: str,
    n_expected: int,
) -> tuple[np.ndarray, list[str]]:
    d3 = store.stage_dir("03_features")
    parts, names = [], []
    for name, spec in modality_paths.items():
        p = resolve_path(spec[split])
        x = _load_X(p)
        if x.shape[0] != n_expected:
            raise ValueError(f"{name} {split}: {x.shape[0]} != {n_expected}")
        store.write_npy(d3 / f"{name}_{split}_X.npy", x)
        parts.append(x)
        names.append(name)
    X = np.hstack(parts).astype(np.float32)
    store.write_npy(d3 / f"stacked_{split}_X.npy", X)
    return X, names


def _pool_mod(
    store: ArtifactStore,
    name: str,
    split: str,
    keys: np.ndarray,
    y_row: np.ndarray,
) -> np.ndarray:
    d3 = store.stage_dir("03_features")
    d4 = store.stage_dir("04_pooled")
    cache = d4 / f"{name}_{split}_X_pooled.npy"
    if cache.exists():
        return store.read_npy(cache).astype(np.float32)
    x_row = store.read_npy(d3 / f"{name}_{split}_X.npy")
    _, _, x_p, _ = pool_mean(keys, x_row, y_row)
    store.write_npy(cache, x_p.astype(np.float32))
    return x_p.astype(np.float32)


def _oof_binary(
    X: np.ndarray,
    y: np.ndarray,
    y_bin: np.ndarray,
    cfg: SymmetricConfig,
) -> tuple[np.ndarray, Any]:
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(
        n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state
    )
    for tr, va in skf.split(X, y):
        m = fit_contact_binary(X[tr], y_bin[tr], cfg)
        oof[va] = predict_proba_pos(m, X[va])
    full = fit_contact_binary(X, y_bin, cfg)
    return oof, full


def run_symmetric_pipeline(
    recipe_path: str | Path,
    *,
    run_dir: Path | None = None,
    force_retrain: bool = False,
) -> dict[str, Any]:
    recipe = load_recipe(recipe_path)
    run_dir = Path(run_dir) if run_dir else default_run_dir(recipe.recipe_id)
    store = ArtifactStore(run_dir)
    store.freeze_recipe(recipe.to_dict())

    schema = recipe.schema
    class_names = tuple(schema.class_names)
    fg = recipe.fusion
    groups = fg.get("class_groups") or {}
    contact = tuple(str(x).lower() for x in groups.get("contact", ["leaf", "trunk", "twig"]))
    non_contact = str(groups.get("non_contact", ["ambient"])[0]).lower()
    train_cfg = fg.get("train", {})
    decode_mode = str(train_cfg.get("decode_mode", "residual"))
    # soft_source: learned|fair (equal-contact multi on source) | v2 | blend (legacy)
    soft_source = str(train_cfg.get("soft_source", "learned")).lower()
    if soft_source == "fair":
        soft_source = "learned"
    blend_w = float(train_cfg.get("blend_v2_weight", 0.65))
    use_dual_head = bool(train_cfg.get("use_dual_head", False))
    # dual_head_source: fair (built from soft+contact, equal material) | v2 (legacy npz)
    dual_head_source = str(train_cfg.get("dual_head_source", "fair")).lower()
    # soft_pack: which features train primary multi soft — audio | stack | mm
    soft_pack = str(train_cfg.get("soft_pack", "stack")).lower()
    fair_path = soft_source == "learned" and dual_head_source != "v2"
    # Optional equal-contact soft ensemble: blend primary with aux multi
    # soft (e.g. audio_ssl). Weight + thr selected on source only.
    blend_aux_modality = train_cfg.get("blend_aux_modality")  # e.g. "audio_ssl" | null
    blend_weight_grid = tuple(
        float(x)
        for x in train_cfg.get(
            "blend_weight_grid",
            [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
        )
    )
    C_blend_aux = float(train_cfg.get("C_blend_aux", 0.05))
    score_modes = tuple(
        train_cfg.get("contact_score_modes", ["mm", "max", "min", "image"])
    )
    default_score_mode = str(train_cfg.get("contact_score_mode", "mm"))
    dual_contact_thr = float(train_cfg.get("dual_contact_thr", 0.5))
    # residual thr=1.01 (disable lift) often wins on near-perfect source OOF but
    # fails under domain shift; fair path can force thr∈grid only.
    allow_disable_lift = bool(train_cfg.get("allow_disable_lift", True))

    print(f"[sym] recipe={recipe.recipe_id}")
    print(
        f"[sym] contact={contact} mode={decode_mode} soft_source={soft_source} "
        f"soft_pack={soft_pack} dual_head={use_dual_head}/{dual_head_source} "
        f"blend_aux={blend_aux_modality} fair_path={fair_path}"
    )

    d01 = store.stage_dir("01_schema")
    store.write_json(
        d01 / "schema.json",
        {
            "class_names": list(class_names),
            "contact": list(contact),
            "non_contact": non_contact,
            "symmetry_policy": "equal_contact",
            "prefer_contact_over_non_contact": True,
            "prefer_within_contact": False,
            "decode_mode": decode_mode,
            "soft_source": soft_source,
            "soft_pack": soft_pack,
            "use_dual_head": use_dual_head,
            "dual_head_source": dual_head_source,
            "fair_path": fair_path,
            "contact_score_modes": list(score_modes),
            "blend_aux_modality": blend_aux_modality,
            "blend_weight_grid": list(blend_weight_grid),
            "legacy_v2_soft_disabled": soft_source == "learned",
            "no_trunk_class_weight": True,
            "no_mat_w_asymmetric": True,
            "no_trunk_recall_selection": True,
        },
    )

    src = load_manifest(
        resolve_path(recipe.source_csv),
        resolve_path(recipe.source_media_dir),
        source="source",
        schema=schema,
    )
    tgt = load_manifest(
        resolve_path(recipe.target_csv),
        resolve_path(recipe.target_media_dir),
        source="target",
        schema=schema,
    )
    d02 = store.stage_dir("02_split")
    src.to_csv(d02 / "source_manifest.csv", index=False)
    tgt.to_csv(d02 / "target_manifest.csv", index=False)
    y_s_row = src.y.to_numpy(np.int64)
    y_t_row = tgt.y.to_numpy(np.int64)
    store.write_npy(d02 / "source_y.npy", y_s_row)
    store.write_npy(d02 / "target_y.npy", y_t_row)
    sk = group_keys(src.audio_file, schema.group_strip_regex)
    tk = group_keys(tgt.audio_file, schema.group_strip_regex)
    store.write_npy(d02 / "source_segment_keys.npy", sk.astype(object))
    store.write_npy(d02 / "target_segment_keys.npy", tk.astype(object))
    print(f"[02] source={len(src)} target={len(tgt)}")

    mods = recipe.features.get("modalities", {})
    Xs_row, mod_names = _stack_modalities(store, mods, "source", len(src))
    Xt_row, _ = _stack_modalities(store, mods, "target", len(tgt))
    d3 = store.stage_dir("03_features")
    for name, path_str in (recipe.features.get("source_views") or {}).items():
        x = _load_X(resolve_path(path_str))
        if x.shape[0] != len(src):
            raise ValueError(f"view {name} rows mismatch")
        store.write_npy(d3 / f"view_{name}_source_X.npy", x)
    use_view = recipe.features.get("use_source_view_for") or {}
    if use_view:
        parts = []
        for name in mod_names:
            if name in use_view:
                parts.append(store.read_npy(d3 / f"view_{use_view[name]}_source_X.npy"))
            else:
                parts.append(store.read_npy(d3 / f"{name}_source_X.npy"))
        Xs_row = np.hstack(parts).astype(np.float32)
        store.write_npy(d3 / "stacked_source_X.npy", Xs_row)
    store.write_json(
        d3 / "feature_index.json",
        {
            "modalities": mod_names,
            "source_shape": list(Xs_row.shape),
            "target_shape": list(Xt_row.shape),
            "use_source_view_for": use_view,
        },
    )
    print(f"[03] stacked source{Xs_row.shape} target{Xt_row.shape}")

    d04 = store.stage_dir("04_pooled")
    u_s, inv_s, Xs, ys = pool_mean(sk, Xs_row, y_s_row)
    u_t, inv_t, Xt, yt = pool_mean(tk, Xt_row, y_t_row)
    store.write_npy(d04 / "source_X_pooled.npy", Xs)
    store.write_npy(d04 / "target_X_pooled.npy", Xt)
    store.write_npy(d04 / "source_y_pooled.npy", ys)
    store.write_npy(d04 / "target_y_pooled.npy", yt)
    store.write_npy(d04 / "source_inverse.npy", inv_s.astype(np.int64))
    store.write_npy(d04 / "target_inverse.npy", inv_t.astype(np.int64))
    store.write_npy(d04 / "source_segment_ids.npy", u_s.astype(object))
    store.write_npy(d04 / "target_segment_ids.npy", u_t.astype(object))
    print(f"[04] pooled segs source={len(ys)} target={len(yt)}")

    # modality-pooled caches (for separate detectors)
    for name in mod_names:
        _pool_mod(store, name, "source", sk, y_s_row)
        _pool_mod(store, name, "target", tk, y_t_row)
    if "audio_handcrafted" in use_view:
        # pooled robot_mix view as handcrafted source substitute already in stack;
        # also cache view pool for mm pack reconstruction
        d3v = store.stage_dir("03_features")
        if (d3v / "view_robot_mix_source_X.npy").exists():
            x = store.read_npy(d3v / "view_robot_mix_source_X.npy")
            _, _, xp, _ = pool_mean(sk, x, y_s_row)
            store.write_npy(d04 / "view_robot_mix_source_X_pooled.npy", xp)

    cfg = SymmetricConfig(
        contact_classes=contact,
        non_contact_class=non_contact,
        class_names=class_names,
        n_splits=int(train_cfg.get("n_splits", 5)),
        random_state=int(train_cfg.get("random_state", 42)),
        C_multi=float(train_cfg.get("C_multi", 0.2)),
        C_contact=float(train_cfg.get("C_contact", 0.05)),
        max_iter=int(train_cfg.get("max_iter", 3000)),
        multi_backend=str(train_cfg.get("multi_backend", "logreg")),
        thr_grid=tuple(train_cfg.get("thr_grid", SymmetricConfig.thr_grid)),
        decode_mode=decode_mode,
        gamma_grid=tuple(train_cfg.get("gamma_grid", SymmetricConfig.gamma_grid)),
    )
    contact_ids = class_ids(contact, class_names)
    non_id = class_ids([non_contact], class_names)[0]
    y_c = np.isin(ys, contact_ids).astype(np.int64)

    d05 = store.stage_dir("05_base_probs")
    d06 = store.stage_dir("06_detectors")
    cache_ok = (
        not force_retrain
        and (d05 / "source_soft_oof.npy").exists()
        and (d06 / "source_contact_oof.npy").exists()
        and (d05 / "target_soft.npy").exists()
        and (d06 / "target_contact.npy").exists()
        and (d05 / "selection.json").exists()
    )

    v2_heads_t: dict[str, np.ndarray] | None = None
    soft_h_t = None
    pred_m_t = None
    pred_h_t = None
    score_bank_s: dict[str, np.ndarray] = {}
    score_bank_t: dict[str, np.ndarray] = {}
    soft_aux_oof: np.ndarray | None = None
    soft_aux_t: np.ndarray | None = None
    selected_blend_w: float | None = None

    def _fit_aux_soft(modality: str) -> tuple[np.ndarray, np.ndarray]:
        """Train equal-contact multiclass soft on one pooled modality (source OOF + target)."""
        if modality not in mod_names:
            raise KeyError(f"blend_aux_modality={modality} not in modalities {mod_names}")
        Xs_aux = _pool_mod(store, modality, "source", sk, y_s_row)
        Xt_aux = _pool_mod(store, modality, "target", tk, y_t_row)
        cfg_aux = SymmetricConfig(
            contact_classes=contact,
            non_contact_class=non_contact,
            class_names=class_names,
            n_splits=cfg.n_splits,
            random_state=cfg.random_state,
            C_multi=C_blend_aux,
            max_iter=cfg.max_iter,
            multi_backend=str(train_cfg.get("multi_backend_aux", "logreg")),
        )
        oof_aux, _, full_aux, _ = oof_multiclass_and_contact(
            Xs_aux, ys, contact_ids, cfg_aux
        )
        t_aux = multiclass_proba(full_aux, Xt_aux, len(class_names))
        store.write_npy(d05 / f"source_soft_aux_{modality}_oof.npy", oof_aux)
        store.write_npy(d05 / f"target_soft_aux_{modality}.npy", t_aux)
        store.write_pickle(d05 / f"model_multiclass_aux_{modality}.pkl", full_aux)
        print(
            f"[05] aux soft {modality}: source_oof_f1="
            f"{metrics_from_y_pred(ys, oof_aux.argmax(1), class_names=class_names)['macro_f1_4class']:.4f} "
            f"C={C_blend_aux}"
        )
        return oof_aux, t_aux

    if cache_ok:
        print("[05/06] cache hit — will re-decode with current selection/mode")
        soft_oof = store.read_npy(d05 / "source_soft_oof.npy")
        contact_oof = store.read_npy(d06 / "source_contact_oof.npy")
        soft_t = store.read_npy(d05 / "target_soft.npy")
        contact_t = store.read_npy(d06 / "target_contact.npy")
        selection = store.read_json(d05 / "selection.json")
        if (d06 / "source_contact_mm_oof.npy").exists():
            score_bank_s["mm"] = store.read_npy(d06 / "source_contact_mm_oof.npy")
            score_bank_t["mm"] = store.read_npy(d06 / "target_contact_mm.npy")
        if (d06 / "source_contact_image_oof.npy").exists():
            score_bank_s["image"] = store.read_npy(d06 / "source_contact_image_oof.npy")
            score_bank_t["image"] = store.read_npy(d06 / "target_contact_image.npy")
        if not score_bank_s:
            score_bank_s = {"mm": contact_oof}
            score_bank_t = {"mm": contact_t}
        # reload dual heads: fair (from soft+contact) preferred; legacy v2 only if asked
        v2_path = train_cfg.get("v2_segment_outputs") or recipe.base.get("segment_outputs")
        if use_dual_head and dual_head_source == "v2" and v2_path and soft_source in (
            "v2",
            "blend",
        ):
            try:
                v2_heads_t = load_v2_heads(resolve_path(v2_path), u_t)
                soft_h_t = v2_heads_t.get("p_h")
                pred_m_t = v2_heads_t.get("pred_m")
                pred_h_t = v2_heads_t.get("pred_h")
            except Exception as e:
                print(f"[05] dual_head v2 unavailable: {e}")
                use_dual_head = False
        # primary soft for decode: prefer pure v2 cache when present (legacy only)
        if soft_source in ("v2", "blend") and (d05 / "target_soft_v2.npy").exists():
            soft_t = store.read_npy(d05 / "target_soft_v2.npy")
        if soft_source == "learned" and (d05 / "target_soft_primary_pack.npy").exists():
            soft_t = store.read_npy(d05 / "target_soft_primary_pack.npy")
        # aux soft for optional blend
        if blend_aux_modality:
            aux_oof_p = d05 / f"source_soft_aux_{blend_aux_modality}_oof.npy"
            aux_t_p = d05 / f"target_soft_aux_{blend_aux_modality}.npy"
            if aux_oof_p.exists() and aux_t_p.exists() and not force_retrain:
                soft_aux_oof = store.read_npy(aux_oof_p)
                soft_aux_t = store.read_npy(aux_t_p)
            else:
                soft_aux_oof, soft_aux_t = _fit_aux_soft(str(blend_aux_modality))
        # re-select thr / blend; prefer primary selection soft (audio pack OOF on fair path)
        if force_retrain or train_cfg.get("reselect_on_cache", True):
            soft_for_select = soft_oof
            if (d05 / "source_soft_primary_oof.npy").exists():
                soft_for_select = store.read_npy(d05 / "source_soft_primary_oof.npy")
            elif (d05 / "source_soft_audio_oof.npy").exists():
                soft_for_select = store.read_npy(d05 / "source_soft_audio_oof.npy")
            bank = score_bank_s if len(score_bank_s) > 1 else None
            modes = score_modes if bank else None
            if soft_aux_oof is not None:
                selection = select_soft_blend_hparams(
                    soft_for_select,
                    soft_aux_oof,
                    contact_oof,
                    ys,
                    cfg,
                    blend_weights=blend_weight_grid,
                    contact_score_bank=bank,
                    score_modes=modes,
                    allow_disable_lift=allow_disable_lift,
                )
                selected_blend_w = float(selection["blend_weight"])
                selection["selection_soft"] = "primary_oof_x_aux_blend"
                selection["blend_aux_modality"] = str(blend_aux_modality)
            else:
                selection = select_hparams_on_source(
                    soft_for_select,
                    contact_oof,
                    ys,
                    cfg,
                    contact_score_bank=bank,
                    score_modes=modes,
                    allow_disable_lift=allow_disable_lift,
                )
                selection["selection_soft"] = (
                    "primary_oof"
                    if soft_for_select is not soft_oof
                    else "stack_oof"
                )
            store.write_json(d05 / "selection.json", selection)
    else:
        # Skip heavy full-stack multi when primary soft comes from audio/fair_meta pack
        # (still fit a light stack multi only if soft_pack=stack).
        skip_stack_multi = soft_source == "learned" and soft_pack in (
            "audio",
            "fair_meta",
            "mm",
            "hier_fair",
            "hier_meta",
        )
        if skip_stack_multi:
            print(
                f"[05/06] skip full-stack multi (soft_pack={soft_pack}); "
                "train contact detectors + primary pack…"
            )
            soft_oof = np.zeros((len(ys), len(class_names)), dtype=np.float64)
            soft_learned_t = np.zeros((len(yt), len(class_names)), dtype=np.float64)
            # cheap stack contact binary only (fallback score)
            contact_oof_mm_stack, full_bin_stack = _oof_binary(Xs, ys, y_c, cfg)
            contact_stack_t = predict_proba_pos(full_bin_stack, Xt)
            full_multi = None
        else:
            print(f"[05/06] train OOF multi({cfg.multi_backend})+contact…")
            soft_oof, contact_oof_mm_stack, full_multi, full_bin_stack = (
                oof_multiclass_and_contact(Xs, ys, contact_ids, cfg)
            )
            soft_learned_t = multiclass_proba(full_multi, Xt, len(class_names))
            contact_stack_t = predict_proba_pos(full_bin_stack, Xt)

        # Multimodal contact pack (prefer robot_mix + ssl + image on source)
        has_image = "image" in mod_names
        audio_names = [n for n in mod_names if n != "image"]
        if has_image:
            # build mm packs
            def _mm_source():
                parts = []
                for n in audio_names:
                    if n == "audio_handcrafted" and (
                        d04 / "view_robot_mix_source_X_pooled.npy"
                    ).exists():
                        parts.append(
                            store.read_npy(d04 / "view_robot_mix_source_X_pooled.npy")
                        )
                    else:
                        parts.append(_pool_mod(store, n, "source", sk, y_s_row))
                parts.append(_pool_mod(store, "image", "source", sk, y_s_row))
                return np.hstack(parts).astype(np.float32)

            def _mm_target():
                parts = [_pool_mod(store, n, "target", tk, y_t_row) for n in audio_names]
                parts.append(_pool_mod(store, "image", "target", tk, y_t_row))
                return np.hstack(parts).astype(np.float32)

            Xm_s = _mm_source()
            Xm_t = _mm_target()
            store.write_npy(d04 / "mm_pack_source_X_pooled.npy", Xm_s)
            store.write_npy(d04 / "mm_pack_target_X_pooled.npy", Xm_t)

            cfg_mm = SymmetricConfig(
                contact_classes=contact,
                non_contact_class=non_contact,
                class_names=class_names,
                n_splits=cfg.n_splits,
                random_state=cfg.random_state,
                C_contact=float(train_cfg.get("C_contact_mm", cfg.C_contact)),
                max_iter=cfg.max_iter,
            )
            oof_mm, full_mm = _oof_binary(Xm_s, ys, y_c, cfg_mm)
            t_mm = predict_proba_pos(full_mm, Xm_t)
            score_bank_s["mm"] = oof_mm
            score_bank_t["mm"] = t_mm
            store.write_npy(d06 / "source_contact_mm_oof.npy", oof_mm)
            store.write_npy(d06 / "target_contact_mm.npy", t_mm)
            store.write_pickle(d06 / "model_contact_mm.pkl", full_mm)

            Xi_s = _pool_mod(store, "image", "source", sk, y_s_row)
            Xi_t = _pool_mod(store, "image", "target", tk, y_t_row)
            cfg_img = SymmetricConfig(
                contact_classes=contact,
                non_contact_class=non_contact,
                class_names=class_names,
                n_splits=cfg.n_splits,
                random_state=cfg.random_state,
                C_contact=float(train_cfg.get("C_contact_image", 0.03)),
                max_iter=cfg.max_iter,
            )
            oof_img, full_img = _oof_binary(Xi_s, ys, y_c, cfg_img)
            t_img = predict_proba_pos(full_img, Xi_t)
            score_bank_s["image"] = oof_img
            score_bank_t["image"] = t_img
            store.write_npy(d06 / "source_contact_image_oof.npy", oof_img)
            store.write_npy(d06 / "target_contact_image.npy", t_img)
            store.write_pickle(d06 / "model_contact_image.pkl", full_img)
        else:
            score_bank_s["mm"] = contact_oof_mm_stack
            score_bank_t["mm"] = contact_stack_t
            store.write_npy(d06 / "source_contact_mm_oof.npy", contact_oof_mm_stack)
            store.write_npy(d06 / "target_contact_mm.npy", contact_stack_t)

        # default contact stream for legacy fields
        contact_oof = combine_contact_scores(
            score_bank_s, default_score_mode if default_score_mode in score_bank_s else "mm"
        )
        contact_t = combine_contact_scores(
            score_bank_t, default_score_mode if default_score_mode in score_bank_t else "mm"
        )

        soft_t = soft_learned_t
        store.write_npy(d05 / "target_soft_learned.npy", soft_learned_t)
        soft_for_select = soft_oof

        def _audio_pack(split: str) -> np.ndarray:
            parts = []
            for n in mod_names:
                if not n.startswith("audio"):
                    continue
                if (
                    split == "source"
                    and n == "audio_handcrafted"
                    and (d04 / "view_robot_mix_source_X_pooled.npy").exists()
                ):
                    parts.append(
                        store.read_npy(d04 / "view_robot_mix_source_X_pooled.npy")
                    )
                else:
                    keys = sk if split == "source" else tk
                    yrow = y_s_row if split == "source" else y_t_row
                    parts.append(_pool_mod(store, n, split, keys, yrow))
            if not parts:
                raise ValueError("soft_pack=audio but no audio modalities")
            return np.hstack(parts).astype(np.float32)

        # Fair primary soft: retrain multi on chosen pack (default stack).
        # soft_pack=audio | mm | fair_meta | stack
        if soft_source == "learned" and soft_pack == "hier_meta":
            # Contact structure from mm binary (domain-stable) + material from fair meta multi.
            if "image" not in mod_names:
                raise ValueError("soft_pack=hier_meta requires image")
            print(
                "[05] fair hier_meta soft "
                "(mm contact × fair-meta material; balanced; no trunk boost)…"
            )
            Xa_s = _audio_pack("source")
            Xa_t = _audio_pack("target")
            Xi_s = _pool_mod(store, "image", "source", sk, y_s_row)
            Xi_t = _pool_mod(store, "image", "target", tk, y_t_row)
            soft_meta_oof, _, meta_models = oof_fair_meta_soft(
                Xa_s, Xi_s, ys, contact_ids, cfg
            )
            soft_meta_t, _, _, _ = predict_fair_meta_soft(meta_models, Xa_t, Xi_t)
            if (d04 / "mm_pack_source_X_pooled.npy").exists():
                cs_s = score_bank_s.get("mm")
                cs_t = score_bank_t.get("mm")
                if cs_s is None:
                    # detectors not yet in bank on this branch order — rebuild below
                    cs_s = None
            else:
                cs_s = None
                cs_t = None
            # Prefer mm contact OOF already computed in detectors block
            if "mm" in score_bank_s:
                cs_s = score_bank_s["mm"]
                cs_t = score_bank_t["mm"]
            else:
                cs_s = contact_oof_mm_stack
                cs_t = contact_stack_t
            from core.symmetric_train import assemble_hier_soft

            mat_oof = soft_meta_oof[:, contact_ids]
            mat_oof = mat_oof / np.clip(mat_oof.sum(1, keepdims=True), 1e-12, None)
            mat_t = soft_meta_t[:, contact_ids]
            mat_t = mat_t / np.clip(mat_t.sum(1, keepdims=True), 1e-12, None)
            soft_h_oof = assemble_hier_soft(
                cs_s,
                mat_oof,
                contact_ids=contact_ids,
                non_contact_id=non_id,
                n_classes=len(class_names),
            )
            soft_h_t = assemble_hier_soft(
                cs_t,
                mat_t,
                contact_ids=contact_ids,
                non_contact_id=non_id,
                n_classes=len(class_names),
            )
            soft_oof = soft_h_oof
            soft_t = soft_h_t
            soft_for_select = soft_h_oof
            store.write_npy(d05 / "source_soft_primary_oof.npy", soft_h_oof)
            store.write_npy(d05 / "target_soft_primary_pack.npy", soft_h_t)
            store.write_npy(d05 / "target_soft_meta_raw.npy", soft_meta_t)
            store.write_pickle(d05 / "model_fair_meta.pkl", meta_models)
            print(
                "[05] hier_meta argmax source_f1="
                f"{metrics_from_y_pred(ys, soft_h_oof.argmax(1), class_names=class_names)['macro_f1_4class']:.4f}"
            )
        elif soft_source == "learned" and soft_pack == "hier_fair":
            print(
                "[05] fair hierarchical soft "
                "(binary contact + 3-class material balanced; no trunk boost)…"
            )
            # contact features: mm pack if available else audio; material: mm or audio+image
            if (d04 / "mm_pack_source_X_pooled.npy").exists():
                Xc_s = store.read_npy(d04 / "mm_pack_source_X_pooled.npy")
                Xc_t = store.read_npy(d04 / "mm_pack_target_X_pooled.npy")
            else:
                Xc_s = _audio_pack("source")
                Xc_t = _audio_pack("target")
            if "image" in mod_names:
                Xm_s = np.hstack(
                    [
                        _audio_pack("source"),
                        _pool_mod(store, "image", "source", sk, y_s_row),
                    ]
                ).astype(np.float32)
                Xm_t = np.hstack(
                    [
                        _audio_pack("target"),
                        _pool_mod(store, "image", "target", tk, y_t_row),
                    ]
                ).astype(np.float32)
            else:
                Xm_s, Xm_t = Xc_s, Xc_t
            soft_h_oof, oof_c_hier, hier_models = oof_fair_hier_soft(
                Xc_s,
                Xm_s,
                ys,
                contact_ids,
                non_id,
                cfg,
            )
            soft_h_t, c_t_hier, mat_t = predict_fair_hier_soft(
                hier_models, Xc_t, Xm_t
            )
            soft_oof = soft_h_oof
            soft_t = soft_h_t
            soft_for_select = soft_h_oof
            store.write_npy(d05 / "source_soft_primary_oof.npy", soft_h_oof)
            store.write_npy(d05 / "target_soft_primary_pack.npy", soft_h_t)
            store.write_npy(d05 / "target_material_soft3.npy", mat_t)
            store.write_npy(d05 / "target_contact_hier.npy", c_t_hier)
            store.write_pickle(d05 / "model_fair_hier.pkl", hier_models)
            print(
                "[05] fair-hier argmax source_f1="
                f"{metrics_from_y_pred(ys, soft_h_oof.argmax(1), class_names=class_names)['macro_f1_4class']:.4f}"
            )
        elif soft_source == "learned" and soft_pack == "fair_meta":
            if "image" not in mod_names:
                raise ValueError("soft_pack=fair_meta requires image modality")
            print("[05] fair meta soft (audio multi + image multi + contact → meta)…")
            Xa_s = _audio_pack("source")
            Xa_t = _audio_pack("target")
            Xi_s = _pool_mod(store, "image", "source", sk, y_s_row)
            Xi_t = _pool_mod(store, "image", "target", tk, y_t_row)
            store.write_npy(d04 / "audio_pack_source_X_pooled.npy", Xa_s)
            store.write_npy(d04 / "audio_pack_target_X_pooled.npy", Xa_t)
            soft_meta_oof, _, meta_models = oof_fair_meta_soft(
                Xa_s, Xi_s, ys, contact_ids, cfg
            )
            soft_meta_t, a_t, i_t, c_t = predict_fair_meta_soft(
                meta_models, Xa_t, Xi_t
            )
            soft_oof = soft_meta_oof
            soft_t = soft_meta_t
            soft_for_select = soft_meta_oof
            store.write_npy(d05 / "source_soft_primary_oof.npy", soft_meta_oof)
            store.write_npy(d05 / "target_soft_primary_pack.npy", soft_meta_t)
            store.write_npy(d05 / "target_soft_audio_base.npy", a_t)
            store.write_npy(d05 / "target_soft_image_base.npy", i_t)
            store.write_npy(d05 / "target_contact_image_meta.npy", c_t)
            store.write_pickle(d05 / "model_fair_meta.pkl", meta_models)
            print(
                "[05] fair-meta argmax source_f1="
                f"{metrics_from_y_pred(ys, soft_meta_oof.argmax(1), class_names=class_names)['macro_f1_4class']:.4f}"
            )
        elif soft_source == "learned" and soft_pack in ("audio", "mm"):
            print(f"[05] fair primary soft pack={soft_pack}…")
            if soft_pack == "audio":
                Xp_s = _audio_pack("source")
                Xp_t = _audio_pack("target")
                store.write_npy(d04 / "audio_pack_source_X_pooled.npy", Xp_s)
                store.write_npy(d04 / "audio_pack_target_X_pooled.npy", Xp_t)
            else:
                if (d04 / "mm_pack_source_X_pooled.npy").exists():
                    Xp_s = store.read_npy(d04 / "mm_pack_source_X_pooled.npy")
                    Xp_t = store.read_npy(d04 / "mm_pack_target_X_pooled.npy")
                else:
                    Xp_s, Xp_t = Xs, Xt
            soft_pack_oof, _, full_pack, _ = oof_multiclass_and_contact(
                Xp_s, ys, contact_ids, cfg
            )
            soft_pack_t = multiclass_proba(full_pack, Xp_t, len(class_names))
            soft_oof = soft_pack_oof
            soft_t = soft_pack_t
            soft_for_select = soft_pack_oof
            store.write_npy(d05 / "source_soft_primary_oof.npy", soft_pack_oof)
            store.write_npy(d05 / "target_soft_primary_pack.npy", soft_pack_t)
            store.write_pickle(d05 / "model_multiclass_primary.pkl", full_pack)
            print(
                "[05] primary-pack argmax source_f1="
                f"{metrics_from_y_pred(ys, soft_pack_oof.argmax(1), class_names=class_names)['macro_f1_4class']:.4f}"
            )
        elif soft_source == "learned":
            # stack pack: selection on stack OOF (may be optimistic); still fair train
            soft_for_select = soft_oof
            store.write_npy(d05 / "source_soft_primary_oof.npy", soft_oof)
            store.write_npy(d05 / "target_soft_primary_pack.npy", soft_t)

        # Legacy v2 soft path (biased backbone) — only when explicitly requested
        v2_path = train_cfg.get("v2_segment_outputs") or recipe.base.get("segment_outputs")
        if soft_source in ("v2", "blend") and v2_path:
            try:
                v2_heads_t = load_v2_heads(resolve_path(v2_path), u_t)
                v2_soft = v2_heads_t["p_meta"]
                store.write_npy(d05 / "target_soft_v2.npy", v2_soft)
                if dual_head_source == "v2":
                    if "p_h" in v2_heads_t:
                        store.write_npy(d05 / "target_soft_h.npy", v2_heads_t["p_h"])
                        soft_h_t = v2_heads_t["p_h"]
                    if "pred_m" in v2_heads_t:
                        store.write_npy(d05 / "target_pred_m.npy", v2_heads_t["pred_m"])
                        pred_m_t = v2_heads_t["pred_m"]
                    if "pred_h" in v2_heads_t:
                        store.write_npy(d05 / "target_pred_h.npy", v2_heads_t["pred_h"])
                        pred_h_t = v2_heads_t["pred_h"]
                if soft_source == "v2":
                    soft_t = v2_soft
                else:
                    soft_t = blend_soft(v2_soft, soft_learned_t, w_a=blend_w)
            except KeyError as e:
                print(f"[05] v2 soft unavailable ({e}); using learned soft")
                soft_t = soft_learned_t
                if dual_head_source == "v2":
                    use_dual_head = False

        # Legacy thr proxy: when using v2 target soft, select on audio OOF
        if soft_source in ("v2", "blend") and any(
            n.startswith("audio") for n in mod_names
        ):
            print("[05] building audio-only OOF soft for thr selection proxy…")
            try:
                Xa_s = _audio_pack("source")
            except ValueError:
                Xa_s = None
            if Xa_s is not None:
                store.write_npy(d04 / "audio_pack_source_X_pooled.npy", Xa_s)
                soft_audio_oof, _, full_audio, _ = oof_multiclass_and_contact(
                    Xa_s, ys, contact_ids, cfg
                )
                soft_for_select = soft_audio_oof
                store.write_npy(d05 / "source_soft_audio_oof.npy", soft_audio_oof)
                store.write_pickle(d05 / "model_multiclass_audio.pkl", full_audio)
                print(
                    "[05] audio-proxy argmax source_f1="
                    f"{metrics_from_y_pred(ys, soft_audio_oof.argmax(1), class_names=class_names)['macro_f1_4class']:.4f}"
                )

        bank = score_bank_s if len(score_bank_s) > 1 else None
        modes = score_modes if bank else None
        if blend_aux_modality:
            soft_aux_oof, soft_aux_t = _fit_aux_soft(str(blend_aux_modality))
            selection = select_soft_blend_hparams(
                soft_for_select,
                soft_aux_oof,
                contact_oof,
                ys,
                cfg,
                blend_weights=blend_weight_grid,
                contact_score_bank=bank,
                score_modes=modes,
                allow_disable_lift=allow_disable_lift,
            )
            selected_blend_w = float(selection["blend_weight"])
            selection["selection_soft"] = "primary_oof_x_aux_blend"
            selection["blend_aux_modality"] = str(blend_aux_modality)
        else:
            selection = select_hparams_on_source(
                soft_for_select,
                contact_oof,
                ys,
                cfg,
                contact_score_bank=bank,
                score_modes=modes,
                allow_disable_lift=allow_disable_lift,
            )
            selection["selection_soft"] = (
                "primary_oof" if soft_for_select is not soft_oof else "stack_oof"
            )
        selection["soft_pack"] = soft_pack
        selection["dual_head_source"] = dual_head_source
        selection["fair_path"] = bool(soft_source == "learned" and dual_head_source != "v2")
        store.write_npy(d05 / "source_soft_oof.npy", soft_oof)
        store.write_npy(d05 / "target_soft.npy", soft_t)
        store.write_npy(d06 / "source_contact_oof.npy", contact_oof)
        store.write_npy(d06 / "target_contact.npy", contact_t)
        if full_multi is not None:
            store.write_pickle(d05 / "model_multiclass.pkl", full_multi)
        store.write_pickle(d06 / "model_contact.pkl", full_bin_stack)
        store.write_json(d05 / "selection.json", selection)
        store.write_json(
            d06 / "detectors_summary.json",
            {
                "positive_classes": list(contact),
                "meaning": "Binary P(contact); full contact group only — equal for all 3",
                "score_bank": list(score_bank_s.keys()),
                "selected_score_mode": selection.get("score_mode"),
                "blend_aux_modality": blend_aux_modality,
                "blend_weight": selection.get("blend_weight"),
            },
        )
        print(
            f"[05/06] select thr={selection.get('thr')} gamma={selection.get('gamma')} "
            f"score_mode={selection.get('score_mode')} "
            f"blend_w={selection.get('blend_weight')} "
            f"source_f1={selection['macro_f1']:.4f} "
            f"argmax_only={selection.get('argmax_only_macro_f1', float('nan')):.4f}"
        )

    thr = float(selection.get("thr", 0.5))
    gamma = float(selection.get("gamma", 0.0))
    mode = str(selection.get("mode", decode_mode))
    score_mode = str(selection.get("score_mode", default_score_mode))
    if selected_blend_w is None and selection.get("blend_weight") is not None:
        selected_blend_w = float(selection["blend_weight"])
    if score_mode in ("default", ""):
        score_mode = default_score_mode if default_score_mode in score_bank_t else "mm"
    if not score_bank_t:
        score_bank_t = {"mm": contact_t}
        score_bank_s = {"mm": contact_oof}
    if score_mode not in score_bank_t and score_mode not in ("max", "min"):
        score_mode = "mm" if "mm" in score_bank_t else next(iter(score_bank_t))

    # Equal-contact soft ensemble: blend primary target soft with aux multi soft
    soft_primary_t = soft_t
    if (
        selected_blend_w is not None
        and soft_aux_t is not None
        and float(selected_blend_w) < 1.0 - 1e-12
    ):
        soft_t = blend_soft(soft_primary_t, soft_aux_t, w_a=float(selected_blend_w))
        store.write_npy(d05 / "target_soft_blended.npy", soft_t)
        print(
            f"[05] soft blend primary×aux w={selected_blend_w:.3f} "
            f"aux={blend_aux_modality}"
        )
    elif selected_blend_w is not None:
        print(f"[05] soft blend w={selected_blend_w:.3f} (primary only)")
    # keep pure primary for diagnostics
    store.write_npy(d05 / "target_soft_primary.npy", soft_primary_t)
    store.write_npy(d05 / "target_soft.npy", soft_t)

    contact_t_use = combine_contact_scores(score_bank_t, score_mode)
    contact_s_use = combine_contact_scores(score_bank_s, score_mode)
    store.write_npy(d06 / "target_contact_selected.npy", contact_t_use)
    store.write_npy(d06 / "source_contact_selected.npy", contact_s_use)

    # Fair dual-head: hierarchical soft from *current* equal-contact soft + contact score.
    # Never uses legacy v2 trunk boost / MAT_W.
    if use_dual_head and dual_head_source == "fair":
        heads_t = fair_hierarchical_heads(
            soft_t,
            contact_t_use,
            contact_ids=contact_ids,
            non_contact_id=non_id,
            contact_thr=dual_contact_thr,
        )
        soft_h_t = heads_t["p_h"]
        pred_m_t = heads_t["pred_m"]
        pred_h_t = heads_t["pred_h"]
        store.write_npy(d05 / "target_soft_h.npy", soft_h_t)
        store.write_npy(d05 / "target_pred_m.npy", pred_m_t)
        store.write_npy(d05 / "target_pred_h.npy", pred_h_t)
        store.write_json(
            d05 / "fair_dual_head_meta.json",
            {
                "source": "fair_hierarchical_heads",
                "contact_thr": dual_contact_thr,
                "equal_material": True,
                "no_trunk_boost": True,
                "no_mat_w": True,
            },
        )
        print(
            f"[05] fair dual-head thr={dual_contact_thr} "
            f"lift_n={int(((pred_m_t == non_id) & (pred_h_t != non_id)).sum())}"
        )

    # dual head only when soft_h / preds present
    dual_ok = bool(
        use_dual_head and soft_h_t is not None and pred_m_t is not None and pred_h_t is not None
    )
    if use_dual_head and not dual_ok and dual_head_source == "v2":
        if (d05 / "target_soft_h.npy").exists() and (d05 / "target_pred_h.npy").exists():
            soft_h_t = store.read_npy(d05 / "target_soft_h.npy")
            pred_m_t = store.read_npy(d05 / "target_pred_m.npy")
            pred_h_t = store.read_npy(d05 / "target_pred_h.npy")
            dual_ok = True

    d07 = store.stage_dir("07_fusion") / "full"
    d07.mkdir(parents=True, exist_ok=True)

    # source decode for diagnostics (no dual head — heads are target-only v2)
    pred_s = fuse_decode_pipeline(
        soft_oof,
        contact_s_use,
        contact_ids=contact_ids,
        non_contact_id=non_id,
        thr=thr,
        mode=mode,
        gamma=gamma,
        dual_head=False,
        equal_material=True,
    )
    pred_t_seg = fuse_decode_pipeline(
        soft_t,
        contact_t_use,
        contact_ids=contact_ids,
        non_contact_id=non_id,
        thr=thr,
        mode=mode,
        gamma=gamma,
        dual_head=dual_ok,
        soft_h=soft_h_t,
        pred_m=pred_m_t,
        pred_h=pred_h_t,
        equal_material=True,
    )

    pred_t_rows = pred_t_seg[inv_t]
    store.write_npy(d07 / "pred_segment.npy", pred_t_seg)
    store.write_npy(d07 / "pred_rows.npy", pred_t_rows)
    store.write_npy(d07 / "source_pred_segment.npy", pred_s)
    store.write_npy(d07 / "target_soft.npy", soft_t)
    store.write_npy(d07 / "target_contact.npy", contact_t_use)
    store.write_json(
        d07 / "fusion_meta.json",
        {
            "decode_mode": mode,
            "thr": thr,
            "gamma": gamma,
            "score_mode": score_mode,
            "soft_source": soft_source,
            "soft_pack": soft_pack,
            "dual_head": dual_ok,
            "dual_head_source": dual_head_source if dual_ok else None,
            "fair_path": bool(soft_source == "learned" and dual_head_source != "v2"),
            "blend_aux_modality": blend_aux_modality,
            "blend_weight": selected_blend_w,
            "contact_classes": list(contact),
            "non_contact": non_contact,
            "prefer_contact_over_non_contact": True,
            "intra_contact_equal": True,
            "legacy_v2_soft": soft_source in ("v2", "blend"),
            "selection": selection,
        },
    )

    metrics = metrics_from_y_pred(y_t_row, pred_t_rows, class_names=class_names)
    metrics_seg = metrics_from_y_pred(yt, pred_t_seg, class_names=class_names)

    d08 = store.stage_dir("08_eval") / "full"
    d08.mkdir(parents=True, exist_ok=True)
    out_df = tgt.copy()
    out_df["y"] = y_t_row
    out_df["pred_y"] = pred_t_rows
    out_df["pred_label"] = [class_names[i] for i in pred_t_rows]
    out_df.to_csv(d08 / "predictions.csv", index=False)

    # ablations
    ablations: dict[str, Any] = {}
    pred_base_rows = soft_t.argmax(1)[inv_t]
    ablations["base_argmax_only"] = metrics_from_y_pred(
        y_t_row, pred_base_rows, class_names=class_names
    )
    # dual head only
    if dual_ok:
        from core.symmetric_train import dual_head_ambient_lift

        pred_dh = dual_head_ambient_lift(
            soft_t,
            soft_h_t,
            pred_m_t,
            pred_h_t,
            contact_ids=contact_ids,
            non_contact_id=non_id,
        )
        # keep soft_h materials — do not remap onto soft_meta
        ablations["dual_head_only"] = metrics_from_y_pred(
            y_t_row, pred_dh[inv_t], class_names=class_names
        )
    # residual without dual head (neutral thr when primary mode is logit_boost)
    thr_res = thr if mode != "logit_boost" else 0.55
    pred_res = decode(
        soft_t,
        contact_t_use,
        contact_ids=contact_ids,
        non_contact_id=non_id,
        thr=thr_res,
        mode="residual",
        gamma=0.0,
    )
    pred_res = equal_material_remap(pred_res, soft_t, contact_ids=contact_ids)
    ablations["residual_only"] = metrics_from_y_pred(
        y_t_row, pred_res[inv_t], class_names=class_names
    )
    if mode == "logit_boost":
        for name, g in [
            ("gamma_0", 0.0),
            ("gamma_0.5", 0.5),
            ("gamma_1", 1.0),
            ("gamma_2", 2.0),
        ]:
            pr = decode(
                soft_t,
                contact_t_use,
                contact_ids=contact_ids,
                non_contact_id=non_id,
                thr=0.0,
                mode="logit_boost",
                gamma=g,
            )
            ablations[name] = metrics_from_y_pred(
                y_t_row, pr[inv_t], class_names=class_names
            )
    else:
        for name, t in [("thr_0.45", 0.45), ("thr_0.55", 0.55), ("thr_0.65", 0.65)]:
            pr = fuse_decode_pipeline(
                soft_t,
                contact_t_use,
                contact_ids=contact_ids,
                non_contact_id=non_id,
                thr=t,
                mode="residual",
                dual_head=dual_ok,
                soft_h=soft_h_t,
                pred_m=pred_m_t,
                pred_h=pred_h_t,
                equal_material=True,
            )
            ablations[name] = metrics_from_y_pred(
                y_t_row, pr[inv_t], class_names=class_names
            )
    ablations["no_contact_prefer"] = ablations["base_argmax_only"]

    # ablation: no soft blend (primary only)
    if soft_aux_t is not None and selected_blend_w is not None:
        pred_nb = fuse_decode_pipeline(
            soft_primary_t,
            contact_t_use,
            contact_ids=contact_ids,
            non_contact_id=non_id,
            thr=thr,
            mode=mode,
            gamma=gamma,
            dual_head=dual_ok,
            soft_h=soft_h_t,
            pred_m=pred_m_t,
            pred_h=pred_h_t,
            equal_material=True,
        )
        ablations["no_soft_blend"] = metrics_from_y_pred(
            y_t_row, pred_nb[inv_t], class_names=class_names
        )

    payload = {
        "recipe_id": recipe.recipe_id,
        "pipeline": "symmetric_general",
        "prefer_contact_over_non_contact": True,
        "intra_contact_policy": "equal_argmax",
        "decode_mode": mode,
        "soft_source": soft_source,
        "soft_pack": soft_pack,
        "dual_head": dual_ok,
        "dual_head_source": dual_head_source if dual_ok else None,
        "fair_path": bool(soft_source == "learned" and dual_head_source != "v2"),
        "score_mode": score_mode,
        "blend_aux_modality": blend_aux_modality,
        "blend_weight": selected_blend_w,
        "selection": selection,
        "metrics_window": metrics,
        "metrics_segment": metrics_seg,
        "ablations_window": {
            k: {
                "macro_f1_4class": v["macro_f1_4class"],
                "accuracy_4class": v["accuracy_4class"],
                "binary_macro_f1": v["binary_macro_f1"],
            }
            for k, v in ablations.items()
        },
        "modalities": mod_names,
        "n_target_windows": int(len(y_t_row)),
    }
    payload["per_class_f1"] = {
        c: metrics["per_class"][c]["f1-score"]
        for c in class_names
        if c in metrics["per_class"]
    }
    store.write_json(d08 / "metrics.json", payload)
    store.write_json(store.run_dir / "final_metrics.json", payload)
    store.write_json(store.ablations / "summary.json", payload["ablations_window"])

    print(
        f"[08] TARGET macro_f1={metrics['macro_f1_4class']:.4f} "
        f"acc={metrics['accuracy_4class']:.4f} "
        f"bin_f1={metrics['binary_macro_f1']:.4f} "
        f"base_only={ablations['base_argmax_only']['macro_f1_4class']:.4f} "
        f"dual_head={dual_ok} score={score_mode} thr={thr} "
        f"blend_w={selected_blend_w}"
    )
    print(f"     per_class_f1={payload['per_class_f1']}")
    return payload
