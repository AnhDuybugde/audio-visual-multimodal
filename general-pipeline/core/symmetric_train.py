"""Symmetric contact-preferring decode (equal among contact classes).

Rules
-----
- May prefer CONTACT over NON-CONTACT (binary residual / hierarchical).
- Must NOT prefer any single contact class (leaf/trunk/twig identical).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import metrics_from_y_pred


@dataclass(frozen=True)
class SymmetricConfig:
    contact_classes: tuple[str, ...]
    non_contact_class: str
    class_names: tuple[str, ...]
    n_splits: int = 5
    random_state: int = 42
    C_multi: float = 0.2
    C_contact: float = 0.05
    max_iter: int = 3000
    multi_backend: str = "hgb"  # "hgb" | "logreg"
    thr_grid: tuple[float, ...] = (
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
    )
    # residual | hierarchical | logit_boost (prefer contact group equally)
    decode_mode: str = "logit_boost"
    gamma_grid: tuple[float, ...] = (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        2.0,
        2.5,
        3.0,
    )
    soft_eps: float = 1e-12


def class_ids(names: Sequence[str], class_names: Sequence[str]) -> list[int]:
    idx = {c.lower(): i for i, c in enumerate(class_names)}
    return [idx[c.lower()] for c in names]


def fit_multiclass(X: np.ndarray, y: np.ndarray, cfg: SymmetricConfig):
    if cfg.multi_backend == "hgb":
        # sample weight balanced manually for HGB
        classes, counts = np.unique(y, return_counts=True)
        inv = {int(c): 1.0 / float(n) for c, n in zip(classes, counts)}
        w = np.array([inv[int(t)] for t in y], dtype=np.float64)
        w *= len(w) / w.sum()
        clf = HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.08,
            max_iter=200,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=cfg.random_state,
        )
        clf.fit(X, y, sample_weight=w)
        return clf
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=cfg.C_multi,
            max_iter=cfg.max_iter,
            class_weight="balanced",
            multi_class="multinomial",
            solver="lbfgs",
            random_state=cfg.random_state,
        ),
    ).fit(X, y)


def fit_contact_binary(X: np.ndarray, y_contact: np.ndarray, cfg: SymmetricConfig):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=cfg.C_contact,
            max_iter=cfg.max_iter,
            class_weight="balanced",
            random_state=cfg.random_state,
        ),
    ).fit(X, y_contact)


def predict_proba_pos(model, X: np.ndarray) -> np.ndarray:
    p = model.predict_proba(X)
    cl = list(model.classes_)
    if 1 in cl:
        return p[:, cl.index(1)]
    return p[:, -1]


def multiclass_proba(model, X: np.ndarray, n_classes: int) -> np.ndarray:
    p = model.predict_proba(X)
    out = np.zeros((len(X), n_classes), dtype=np.float64)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = p[:, j]
    s = np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out / s


def oof_multiclass_and_contact(
    X: np.ndarray,
    y: np.ndarray,
    contact_ids: list[int],
    cfg: SymmetricConfig,
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    n, C = X.shape[0], len(cfg.class_names)
    oof_soft = np.zeros((n, C), dtype=np.float64)
    oof_contact = np.zeros(n, dtype=np.float64)
    y_c = np.isin(y, contact_ids).astype(np.int64)

    skf = StratifiedKFold(
        n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state
    )
    for tr, va in skf.split(X, y):
        m_multi = fit_multiclass(X[tr], y[tr], cfg)
        m_bin = fit_contact_binary(X[tr], y_c[tr], cfg)
        oof_soft[va] = multiclass_proba(m_multi, X[va], C)
        oof_contact[va] = predict_proba_pos(m_bin, X[va])

    full_multi = fit_multiclass(X, y, cfg)
    full_bin = fit_contact_binary(X, y_c, cfg)
    return oof_soft, oof_contact, full_multi, full_bin


def _feat_meta_equal(
    audio_soft: np.ndarray,
    image_soft: np.ndarray,
    contact_score: np.ndarray,
    soft_eps: float = 1e-6,
) -> np.ndarray:
    """Equal-contact meta features (no class-specific transforms).

    Stacks log/raw audio multi, log/raw image multi, contact score, maxima.
    Same transform for every class column — no trunk/leaf special casing.
    """
    a = np.clip(audio_soft.astype(np.float64), soft_eps, 1.0)
    i = np.clip(image_soft.astype(np.float64), soft_eps, 1.0)
    p = contact_score.astype(np.float64).reshape(-1, 1)
    return np.hstack(
        [
            np.log(a),
            np.log(i),
            a,
            i,
            p,
            a.max(axis=1, keepdims=True),
            i.max(axis=1, keepdims=True),
        ]
    ).astype(np.float32)


def oof_fair_meta_soft(
    X_audio: np.ndarray,
    X_image: np.ndarray,
    y: np.ndarray,
    contact_ids: list[int],
    cfg: SymmetricConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train fair segment meta soft: audio multi + image multi + contact → meta multi.

    Fairness invariants vs legacy v2 meta:
    - multiclass uses ``class_weight='balanced'`` / inverse-freq only (no trunk=1.2)
    - image multi is full 4-class (not trunk-specialized head)
    - no trunk-only detector, no MAT_W asymmetry, no trunk_recall ranking here
    """
    n, C = X_audio.shape[0], len(cfg.class_names)
    y_c = np.isin(y, contact_ids).astype(np.int64)
    oof_audio = np.zeros((n, C), dtype=np.float64)
    oof_image = np.zeros((n, C), dtype=np.float64)
    oof_contact = np.zeros(n, dtype=np.float64)
    oof_meta = np.zeros((n, C), dtype=np.float64)

    skf = StratifiedKFold(
        n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state
    )
    for tr, va in skf.split(X_audio, y):
        m_a = fit_multiclass(X_audio[tr], y[tr], cfg)
        m_i = fit_multiclass(X_image[tr], y[tr], cfg)
        m_b = fit_contact_binary(X_image[tr], y_c[tr], cfg)
        oof_audio[va] = multiclass_proba(m_a, X_audio[va], C)
        oof_image[va] = multiclass_proba(m_i, X_image[va], C)
        oof_contact[va] = predict_proba_pos(m_b, X_image[va])
        z_tr = _feat_meta_equal(oof_audio[tr], oof_image[tr], oof_contact[tr])
        # nested: fit meta on train fold using its own base preds would need
        # inner OOF; use base models' train-proba on train (optimistic but
        # standard stacking uses OOF only on valid). Rebuild train OOF-free
        # features from models fitted on tr predicting tr (biased) — prefer
        # predicting tr with models fit on tr for meta training features.
        a_tr = multiclass_proba(m_a, X_audio[tr], C)
        i_tr = multiclass_proba(m_i, X_image[tr], C)
        c_tr = predict_proba_pos(m_b, X_image[tr])
        z_tr = _feat_meta_equal(a_tr, i_tr, c_tr)
        z_va = _feat_meta_equal(oof_audio[va], oof_image[va], oof_contact[va])
        m_meta = fit_multiclass(z_tr, y[tr], cfg)
        oof_meta[va] = multiclass_proba(m_meta, z_va, C)

    full_a = fit_multiclass(X_audio, y, cfg)
    full_i = fit_multiclass(X_image, y, cfg)
    full_b = fit_contact_binary(X_image, y_c, cfg)
    a_full = multiclass_proba(full_a, X_audio, C)
    i_full = multiclass_proba(full_i, X_image, C)
    c_full = predict_proba_pos(full_b, X_image)
    z_full = _feat_meta_equal(a_full, i_full, c_full)
    full_meta = fit_multiclass(z_full, y, cfg)
    models = {
        "audio_multi": full_a,
        "image_multi": full_i,
        "contact_image": full_b,
        "meta_multi": full_meta,
        "n_classes": C,
    }
    return oof_meta, oof_contact, models


def predict_fair_meta_soft(
    models: dict[str, Any],
    X_audio: np.ndarray,
    X_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply fair meta stack to target features.

    Returns meta_soft, audio_soft, image_soft, contact_score.
    """
    C = int(models["n_classes"])
    a = multiclass_proba(models["audio_multi"], X_audio, C)
    i = multiclass_proba(models["image_multi"], X_image, C)
    c = predict_proba_pos(models["contact_image"], X_image)
    z = _feat_meta_equal(a, i, c)
    meta = multiclass_proba(models["meta_multi"], z, C)
    return meta, a, i, c


def pool_soft_mean(
    segment_codes: np.ndarray,
    soft_rows: np.ndarray,
    n_segments: int,
) -> np.ndarray:
    """Mean-pool row-level soft probabilities to segment level."""
    C = soft_rows.shape[1]
    out = np.zeros((n_segments, C), dtype=np.float64)
    counts = np.zeros(n_segments, dtype=np.float64)
    for i, g in enumerate(segment_codes.astype(np.int64)):
        out[g] += soft_rows[i]
        counts[g] += 1.0
    counts = np.clip(counts, 1.0, None)
    out = out / counts[:, None]
    out = out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def oof_multiclass_window_then_pool(
    X_rows: np.ndarray,
    y_rows: np.ndarray,
    segment_codes: np.ndarray,
    n_segments: int,
    y_seg: np.ndarray,
    contact_ids: list[int],
    cfg: SymmetricConfig,
) -> tuple[np.ndarray, Any]:
    """Fair multiclass at window level (balanced), mean-pool soft to segments.

    OOF is by segment groups: entire segments held out together so pooled
    segment soft is honest for source selection.
    """
    n, C = X_rows.shape[0], len(cfg.class_names)
    oof_rows = np.zeros((n, C), dtype=np.float64)
    # group folds by segment id labels
    skf = StratifiedKFold(
        n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state
    )
    # fold assignment on segments
    seg_idx = np.arange(n_segments)
    for tr_seg, va_seg in skf.split(seg_idx, y_seg):
        tr_set = set(int(x) for x in tr_seg)
        va_set = set(int(x) for x in va_seg)
        tr_mask = np.array([int(c) in tr_set for c in segment_codes], dtype=bool)
        va_mask = np.array([int(c) in va_set for c in segment_codes], dtype=bool)
        if not va_mask.any() or not tr_mask.any():
            continue
        m = fit_multiclass(X_rows[tr_mask], y_rows[tr_mask], cfg)
        oof_rows[va_mask] = multiclass_proba(m, X_rows[va_mask], C)
    full = fit_multiclass(X_rows, y_rows, cfg)
    oof_seg = pool_soft_mean(segment_codes, oof_rows, n_segments)
    return oof_seg, full


def _fit_material_3(X: np.ndarray, y_mat: np.ndarray, cfg: SymmetricConfig):
    """3-class material model (leaf/trunk/twig indices 0,1,2) — balanced only."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=cfg.C_multi,
            max_iter=cfg.max_iter,
            class_weight="balanced",
            multi_class="multinomial",
            solver="lbfgs",
            random_state=cfg.random_state,
        ),
    ).fit(X, y_mat)


def assemble_hier_soft(
    contact_score: np.ndarray,
    material_soft3: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
    n_classes: int,
    soft_eps: float = 1e-12,
) -> np.ndarray:
    """Build 4-class soft: ambient=1-c; contact mass × equal material 3-soft.

    No per-class mix weights, no trunk boost.
    """
    cs = np.clip(contact_score.astype(np.float64), 0.0, 1.0)
    mat = np.clip(material_soft3.astype(np.float64), soft_eps, None)
    mat = mat / np.clip(mat.sum(axis=1, keepdims=True), soft_eps, None)
    n = len(cs)
    soft = np.zeros((n, n_classes), dtype=np.float64)
    soft[:, non_contact_id] = 1.0 - cs
    for j, cid in enumerate(contact_ids):
        soft[:, cid] = cs * mat[:, j]
    soft = soft / np.clip(soft.sum(axis=1, keepdims=True), soft_eps, None)
    return soft


def oof_fair_hier_soft(
    X_contact: np.ndarray,
    X_material: np.ndarray,
    y: np.ndarray,
    contact_ids: list[int],
    non_contact_id: int,
    cfg: SymmetricConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fair hierarchical soft: binary contact + 3-class material (balanced).

    Differs from legacy v2 hier: equal class_weight, no trunk detector, no MAT_W.
    """
    n, C = len(y), len(cfg.class_names)
    y_c = np.isin(y, contact_ids).astype(np.int64)
    # map contact labels → 0..2
    mat_map = {cid: j for j, cid in enumerate(contact_ids)}
    oof_contact = np.zeros(n, dtype=np.float64)
    oof_mat = np.zeros((n, 3), dtype=np.float64)
    skf = StratifiedKFold(
        n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state
    )
    for tr, va in skf.split(X_contact, y):
        m_bin = fit_contact_binary(X_contact[tr], y_c[tr], cfg)
        oof_contact[va] = predict_proba_pos(m_bin, X_contact[va])
        tr_c = y_c[tr] == 1
        if tr_c.sum() < 3:
            oof_mat[va] = 1.0 / 3.0
            continue
        y_tr_mat = np.array([mat_map[int(t)] for t in y[tr][tr_c]], dtype=np.int64)
        m_mat = _fit_material_3(X_material[tr][tr_c], y_tr_mat, cfg)
        proba = m_mat.predict_proba(X_material[va])
        # align columns to 0..2
        col = {int(c): j for j, c in enumerate(m_mat.classes_)}
        for j in range(3):
            if j in col:
                oof_mat[va, j] = proba[:, col[j]]
        s = np.clip(oof_mat[va].sum(axis=1, keepdims=True), 1e-12, None)
        oof_mat[va] = oof_mat[va] / s

    soft_oof = assemble_hier_soft(
        oof_contact,
        oof_mat,
        contact_ids=contact_ids,
        non_contact_id=non_contact_id,
        n_classes=C,
    )
    full_bin = fit_contact_binary(X_contact, y_c, cfg)
    contact_mask = y_c == 1
    y_mat_full = np.array([mat_map[int(t)] for t in y[contact_mask]], dtype=np.int64)
    full_mat = _fit_material_3(X_material[contact_mask], y_mat_full, cfg)
    models = {
        "contact": full_bin,
        "material": full_mat,
        "contact_ids": list(contact_ids),
        "non_contact_id": int(non_contact_id),
        "n_classes": C,
        "mat_map": mat_map,
    }
    return soft_oof, oof_contact, models


def predict_fair_hier_soft(
    models: dict[str, Any],
    X_contact: np.ndarray,
    X_material: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply fair hierarchical soft on target. Returns soft4, contact, mat3."""
    cs = predict_proba_pos(models["contact"], X_contact)
    m = models["material"]
    proba = m.predict_proba(X_material)
    mat = np.zeros((len(X_material), 3), dtype=np.float64)
    col = {int(c): j for j, c in enumerate(m.classes_)}
    for j in range(3):
        if j in col:
            mat[:, j] = proba[:, col[j]]
    mat = mat / np.clip(mat.sum(axis=1, keepdims=True), 1e-12, None)
    soft = assemble_hier_soft(
        cs,
        mat,
        contact_ids=list(models["contact_ids"]),
        non_contact_id=int(models["non_contact_id"]),
        n_classes=int(models["n_classes"]),
    )
    return soft, cs, mat


def hierarchical_decode(
    soft: np.ndarray,
    contact_score: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
    thr: float,
    soft_eps: float = 1e-12,
) -> np.ndarray:
    """If contact_score>=thr → argmax among contact; else non-contact."""
    p = soft.astype(np.float64)
    pred = np.full(len(p), non_contact_id, dtype=np.int64)
    contact_mask = contact_score >= thr
    if contact_mask.any():
        sub = p[contact_mask][:, contact_ids]
        local = sub.argmax(axis=1)
        pred[contact_mask] = np.array(contact_ids, dtype=np.int64)[local]
    return pred


def residual_contact_lift(
    soft: np.ndarray,
    contact_score: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
    thr: float,
    pred_init: np.ndarray | None = None,
    material_soft: np.ndarray | None = None,
) -> np.ndarray:
    """Start from full argmax (or pred_init); if non-contact but contact_score high
    → argmax among the full contact group (equal treatment).

    material_soft: optional soft used only for group argmax on lifted rows
    (defaults to soft). Still group-argmax — no single-class assignment.
    """
    p = soft.astype(np.float64)
    mat = p if material_soft is None else material_soft.astype(np.float64)
    if pred_init is None:
        pred = p.argmax(axis=1).astype(np.int64)
    else:
        pred = np.asarray(pred_init, dtype=np.int64).copy()
    if thr > 1.0:
        return pred
    amb = pred == non_contact_id
    lift = amb & (contact_score.astype(np.float64) >= float(thr))
    if lift.any():
        sub = mat[lift][:, contact_ids]
        pred[lift] = np.array(contact_ids, dtype=np.int64)[sub.argmax(axis=1)]
    return pred


def dual_head_ambient_lift(
    soft_meta: np.ndarray,
    soft_h: np.ndarray,
    pred_m: np.ndarray,
    pred_h: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
) -> np.ndarray:
    """Symmetric multi-head ambient lift (no class favoritism).

    If meta/hard predicts non-contact but hierarchical head predicts *any*
    contact class, reassign to argmax among **all** contact classes on soft_h.

    Differs from paper ``prefer trunk when pred_h==trunk``: here every contact
    class is exchangeable — only the contact *group* is preferred.
    """
    pred = np.asarray(pred_m, dtype=np.int64).copy()
    cset = set(int(x) for x in contact_ids)
    lift = (pred == non_contact_id) & np.isin(pred_h, list(cset))
    if lift.any():
        sub = soft_h.astype(np.float64)[lift][:, contact_ids]
        pred[lift] = np.array(contact_ids, dtype=np.int64)[sub.argmax(axis=1)]
    # if both heads already contact, keep meta hard (or meta soft group)
    # — no reordering among materials beyond meta
    _ = soft_meta  # reserved for future equal material blends
    return pred


def fair_hierarchical_heads(
    soft: np.ndarray,
    contact_score: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
    contact_thr: float = 0.5,
    soft_eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Build hierarchical soft/hard heads with **equal** material treatment.

    Unlike legacy segment-rule-stack v2:
    - no trunk-only detector boost
    - no unequal per-class material mix weights (MAT_W)
    - no class_weight favoring trunk/twig over leaf
    - material mass = renormalized multi soft on the full contact group

    p_h[ambient] = 1 - P(contact)
    p_h[c] = P(contact) * soft[c] / sum_{contact} soft   for c in contact
    pred_m = argmax soft
    pred_h = ambient if P(contact) < thr else argmax_contact soft
    """
    p = np.clip(soft.astype(np.float64), soft_eps, None)
    p = p / np.clip(p.sum(axis=1, keepdims=True), soft_eps, None)
    cs = np.clip(contact_score.astype(np.float64), 0.0, 1.0)
    n, C = p.shape
    mat = p[:, contact_ids]
    mat = mat / np.clip(mat.sum(axis=1, keepdims=True), soft_eps, None)

    p_h = np.zeros((n, C), dtype=np.float64)
    p_h[:, non_contact_id] = 1.0 - cs
    for j, cid in enumerate(contact_ids):
        p_h[:, cid] = cs * mat[:, j]
    p_h = p_h / np.clip(p_h.sum(axis=1, keepdims=True), soft_eps, None)

    pred_m = p.argmax(axis=1).astype(np.int64)
    pred_h = np.full(n, non_contact_id, dtype=np.int64)
    lift = cs >= float(contact_thr)
    if lift.any():
        local = mat[lift].argmax(axis=1)
        pred_h[lift] = np.asarray(contact_ids, dtype=np.int64)[local]
    return {
        "p_h": p_h,
        "pred_m": pred_m,
        "pred_h": pred_h,
        "p_meta": p,
    }


def soft_is_equal_contact_material(
    soft: np.ndarray,
    contact_ids: list[int],
    *,
    perm_seed: int = 0,
) -> bool:
    """Structural check: permuting contact columns of soft + re-decode argmax
    among contact must only permute labels (no fixed-class rule baked in).

    Used in tests for fair hierarchical construction.
    """
    p = soft.astype(np.float64)
    base = p[:, contact_ids].argmax(axis=1)
    rng = np.random.default_rng(perm_seed)
    order = np.arange(len(contact_ids))
    rng.shuffle(order)
    p2 = p.copy()
    for new_j, old_j in enumerate(order):
        p2[:, contact_ids[new_j]] = p[:, contact_ids[old_j]]
    # after column perm, argmax index in contact block should follow inverse map
    got = p2[:, contact_ids].argmax(axis=1)
    # map base class id through same perm of contact_ids
    inv = np.empty(len(order), dtype=np.int64)
    inv[order] = np.arange(len(order))
    expected = inv[base]
    return bool(np.array_equal(got, expected))


def contact_group_logit_boost(
    soft: np.ndarray,
    contact_score: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
    gamma: float,
    soft_eps: float = 1e-12,
) -> np.ndarray:
    """Prefer CONTACT as a group: add gamma * contact_score to ALL contact logits.

    Same additive boost for leaf/trunk/twig → no intra-contact favoritism.
    gamma=0 → pure argmax soft.
    """
    p = np.clip(soft.astype(np.float64), soft_eps, None)
    logits = np.log(p)
    # broadcast (N,) → add to every contact class column equally
    boost = float(gamma) * contact_score.astype(np.float64)
    for j in contact_ids:
        logits[:, j] = logits[:, j] + boost
    return logits.argmax(axis=1).astype(np.int64)


def combine_contact_scores(
    scores: dict[str, np.ndarray],
    mode: str = "mm",
) -> np.ndarray:
    """Combine named contact scores without class-specific ops.

    modes: mm | image | max | min
    """
    mode = str(mode).lower()
    if mode in scores:
        return scores[mode].astype(np.float64)
    if mode == "max":
        parts = [v.astype(np.float64) for v in scores.values()]
        return np.maximum.reduce(parts)
    if mode == "min":
        parts = [v.astype(np.float64) for v in scores.values()]
        return np.minimum.reduce(parts)
    # default prefer multimodal if present
    if "mm" in scores:
        return scores["mm"].astype(np.float64)
    return next(iter(scores.values())).astype(np.float64)


def decode(
    soft: np.ndarray,
    contact_score: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
    thr: float = 0.5,
    mode: str = "residual",
    gamma: float = 0.0,
    pred_init: np.ndarray | None = None,
    material_soft: np.ndarray | None = None,
) -> np.ndarray:
    if mode == "hierarchical":
        return hierarchical_decode(
            soft,
            contact_score,
            contact_ids=contact_ids,
            non_contact_id=non_contact_id,
            thr=thr,
        )
    if mode == "logit_boost":
        return contact_group_logit_boost(
            soft,
            contact_score,
            contact_ids=contact_ids,
            non_contact_id=non_contact_id,
            gamma=gamma,
        )
    return residual_contact_lift(
        soft,
        contact_score,
        contact_ids=contact_ids,
        non_contact_id=non_contact_id,
        thr=thr,
        pred_init=pred_init,
        material_soft=material_soft,
    )


def equal_material_remap(
    pred: np.ndarray,
    soft: np.ndarray,
    *,
    contact_ids: list[int],
) -> np.ndarray:
    """Re-argmax among full contact group for every contact prediction (bias=0)."""
    out = pred.astype(np.int64).copy()
    m = np.isin(out, contact_ids)
    if m.any():
        out[m] = np.array(contact_ids, dtype=np.int64)[
            soft.astype(np.float64)[m][:, contact_ids].argmax(1)
        ]
    return out


def select_hparams_on_source(
    soft_oof: np.ndarray,
    contact_oof: np.ndarray,
    y: np.ndarray,
    cfg: SymmetricConfig,
    *,
    contact_score_bank: dict[str, np.ndarray] | None = None,
    score_modes: Sequence[str] | None = None,
    pred_init: np.ndarray | None = None,
    allow_disable_lift: bool = True,
) -> dict[str, Any]:
    """Select thr / gamma / contact-score mode on source only (never target).

    contact_score_bank: optional named scores (e.g. mm, image) to search modes
    score_modes: subset of mm|image|max|min (default: single stream contact_oof)
    pred_init: optional starting hard labels (e.g. after dual-head on source proxy)
    allow_disable_lift: if True, also try thr=1.01 (no residual lift). Set False
        when residual contact lift is required (e.g. joint soft-blend + residual).
    """
    contact_ids = class_ids(cfg.contact_classes, cfg.class_names)
    non_id = class_ids([cfg.non_contact_class], cfg.class_names)[0]
    base_pred = (
        soft_oof.argmax(1)
        if pred_init is None
        else np.asarray(pred_init, dtype=np.int64)
    )
    base = metrics_from_y_pred(y, base_pred, class_names=cfg.class_names)
    base_f1 = base["macro_f1_4class"]
    # hierarchical thr>1 is degenerate (never contact). residual may start disabled.
    init_thr = (
        1.01
        if (allow_disable_lift and cfg.decode_mode != "hierarchical")
        else float(cfg.thr_grid[0])
    )
    best: dict[str, Any] = {
        "thr": init_thr,
        "gamma": 0.0,
        "macro_f1": base_f1,
        "binary_macro_f1": base["binary_macro_f1"],
        "mode": cfg.decode_mode,
        "score_mode": "default",
        "metrics": base,
        "argmax_only_macro_f1": base_f1,
    }

    def _consider(
        thr: float,
        gamma: float,
        pred: np.ndarray,
        *,
        score_mode: str,
        mode: str,
    ) -> None:
        nonlocal best
        m = metrics_from_y_pred(y, pred, class_names=cfg.class_names)
        f1 = m["macro_f1_4class"]
        # primary: macro F1; secondary: binary F1; tertiary: thr nearer 0.55
        # (domain-shift residual thr tends to transfer better mid-range than extremes)
        better = f1 > best["macro_f1"] + 1e-6
        tie_f1 = abs(f1 - best["macro_f1"]) <= 1e-6
        better_bin = m["binary_macro_f1"] > best.get("binary_macro_f1", -1) + 1e-6
        tie_bin = abs(m["binary_macro_f1"] - best.get("binary_macro_f1", -1)) <= 1e-6
        thr_pref = abs(float(thr) - 0.55) < abs(float(best["thr"]) - 0.55) - 1e-12
        if better or (tie_f1 and better_bin) or (tie_f1 and tie_bin and thr_pref):
            best = {
                "thr": thr,
                "gamma": gamma,
                "macro_f1": f1,
                "binary_macro_f1": m["binary_macro_f1"],
                "mode": mode,
                "score_mode": score_mode,
                "metrics": m,
                "argmax_only_macro_f1": base_f1,
            }

    if cfg.decode_mode == "logit_boost":
        streams: list[tuple[str, np.ndarray]] = [("default", contact_oof)]
        if contact_score_bank:
            modes = list(score_modes) if score_modes else list(contact_score_bank.keys())
            for sm in modes:
                streams.append((sm, combine_contact_scores(contact_score_bank, sm)))
        for sm, cs in streams:
            for gamma in cfg.gamma_grid:
                pred = decode(
                    soft_oof,
                    cs,
                    contact_ids=contact_ids,
                    non_contact_id=non_id,
                    thr=0.0,
                    mode="logit_boost",
                    gamma=gamma,
                )
                _consider(0.0, gamma, pred, score_mode=sm, mode="logit_boost")
    else:
        streams = [("default", contact_oof)]
        if contact_score_bank:
            modes = list(score_modes) if score_modes else ["mm", "max", "min"]
            modes = [m for m in modes if m in contact_score_bank or m in ("max", "min")]
            for sm in modes:
                try:
                    streams.append((sm, combine_contact_scores(contact_score_bank, sm)))
                except Exception:
                    continue
        mode = cfg.decode_mode
        thr_list = list(cfg.thr_grid)
        # hierarchical thr>1 ⇒ never predict contact (degenerate). Only residual
        # may disable lift via thr=1.01.
        if allow_disable_lift and mode != "hierarchical":
            thr_list = thr_list + [1.01]
        for sm, cs in streams:
            for thr in thr_list:
                pred = decode(
                    soft_oof,
                    cs,
                    contact_ids=contact_ids,
                    non_contact_id=non_id,
                    thr=float(thr),
                    mode=mode,
                    gamma=0.0,
                    pred_init=pred_init,
                )
                _consider(float(thr), 0.0, pred, score_mode=sm, mode=mode)
    return best


def select_soft_blend_hparams(
    primary_oof: np.ndarray,
    aux_oof: np.ndarray,
    contact_oof: np.ndarray,
    y: np.ndarray,
    cfg: SymmetricConfig,
    *,
    blend_weights: Sequence[float] = (
        0.4,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        1.0,
    ),
    contact_score_bank: dict[str, np.ndarray] | None = None,
    score_modes: Sequence[str] | None = None,
    allow_disable_lift: bool = True,
) -> dict[str, Any]:
    """Source-only two-stage selection: thr/score on primary soft, then blend weight.

    Stage 1 — select residual/boost thr + contact-score mode on **primary** OOF
    (audio proxy for v2). This thr transfers under domain shift better than thr
    retuned on every blend weight (source residual F1 is nearly flat in w).

    Stage 2 — freeze thr/score_mode; pick blend weight w maximizing source macro
    of residual decode on soft = w*primary + (1-w)*aux (equal-contact ensemble).

    All contact classes remain exchangeable — blend is not a class bias.
    """
    # Stage 1: thr / score mode on primary only (same path as non-blend fusion)
    base_sel = select_hparams_on_source(
        primary_oof,
        contact_oof,
        y,
        cfg,
        contact_score_bank=contact_score_bank,
        score_modes=score_modes,
        allow_disable_lift=allow_disable_lift,
    )
    thr = float(base_sel["thr"])
    gamma = float(base_sel.get("gamma", 0.0))
    mode = str(base_sel.get("mode", cfg.decode_mode))
    score_mode = str(base_sel.get("score_mode", "default"))

    contact_ids = class_ids(cfg.contact_classes, cfg.class_names)
    non_id = class_ids([cfg.non_contact_class], cfg.class_names)[0]
    if contact_score_bank and score_mode not in ("default", ""):
        try:
            cs = combine_contact_scores(contact_score_bank, score_mode)
        except Exception:
            cs = contact_oof.astype(np.float64)
    else:
        cs = contact_oof.astype(np.float64)

    best: dict[str, Any] = {
        **base_sel,
        "blend_weight": 1.0,
        "macro_f1": float(base_sel["macro_f1"]),
        "binary_macro_f1": float(base_sel["binary_macro_f1"]),
    }
    # Stage 2: blend weight at frozen thr / score stream
    for w in blend_weights:
        soft = blend_soft(primary_oof, aux_oof, w_a=float(w))
        pred = decode(
            soft,
            cs,
            contact_ids=contact_ids,
            non_contact_id=non_id,
            thr=thr,
            mode=mode,
            gamma=gamma,
        )
        m = metrics_from_y_pred(y, pred, class_names=cfg.class_names)
        f1 = m["macro_f1_4class"]
        better = f1 > best["macro_f1"] + 1e-6
        tie = abs(f1 - best["macro_f1"]) <= 1e-6
        better_bin = m["binary_macro_f1"] > best["binary_macro_f1"] + 1e-6
        bin_tie = abs(m["binary_macro_f1"] - best["binary_macro_f1"]) <= 1e-6
        better_w = float(w) > float(best.get("blend_weight", -1.0))
        if better or (tie and better_bin) or (tie and bin_tie and better_w):
            best = {
                **base_sel,
                "blend_weight": float(w),
                "macro_f1": f1,
                "binary_macro_f1": m["binary_macro_f1"],
                "metrics": m,
                "mode": mode,
                "thr": thr,
                "gamma": gamma,
                "score_mode": score_mode,
                "argmax_only_macro_f1": base_sel.get("argmax_only_macro_f1"),
            }
    return best


# backward-compatible alias
def select_thr_on_source(*args, **kwargs):
    return select_hparams_on_source(*args, **kwargs)


def blend_soft(a: np.ndarray, b: np.ndarray, w_a: float = 0.5) -> np.ndarray:
    out = w_a * a + (1.0 - w_a) * b
    out = out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def align_v2_soft_to_segments(
    v2_path,
    segment_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Load v2 base soft + base hard rule-free soft argmax for given segment ids."""
    heads = load_v2_heads(v2_path, segment_ids)
    return heads["p_meta"], heads["segment_ids_file"]


def load_v2_heads(
    v2_path,
    segment_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """Load multi-head v2 segment outputs aligned to segment_ids.

    Returns p_meta, p_h (if present), pred_m, pred_h.
    Missing optional keys are omitted.
    """
    z = np.load(v2_path, allow_pickle=True)
    ids = z["segment_ids"].astype(str)
    order = {k: i for i, k in enumerate(ids)}
    idxs = []
    missing = []
    for k in segment_ids.astype(str):
        if k not in order:
            missing.append(k)
            idxs.append(-1)
        else:
            idxs.append(order[k])
    if missing:
        raise KeyError(f"v2 missing {len(missing)} segments e.g. {missing[:3]}")
    idx = np.asarray(idxs, dtype=np.int64)
    out: dict[str, np.ndarray] = {
        "p_meta": z["p_meta"][idx].astype(np.float64),
        "segment_ids_file": ids,
    }
    if "p_h" in z.files:
        out["p_h"] = z["p_h"][idx].astype(np.float64)
    if "pred_m" in z.files:
        out["pred_m"] = z["pred_m"][idx].astype(np.int64)
    else:
        out["pred_m"] = out["p_meta"].argmax(1).astype(np.int64)
    if "pred_h" in z.files:
        out["pred_h"] = z["pred_h"][idx].astype(np.int64)
    elif "p_h" in out:
        out["pred_h"] = out["p_h"].argmax(1).astype(np.int64)
    return out


def fuse_decode_pipeline(
    soft: np.ndarray,
    contact_score: np.ndarray,
    *,
    contact_ids: list[int],
    non_contact_id: int,
    thr: float,
    mode: str = "residual",
    gamma: float = 0.0,
    dual_head: bool = False,
    soft_h: np.ndarray | None = None,
    pred_m: np.ndarray | None = None,
    pred_h: np.ndarray | None = None,
    equal_material: bool = True,
) -> np.ndarray:
    """Full symmetric fusion decode: optional dual-head → residual/boost → material.

    All contact classes remain exchangeable throughout.
    """
    pred_init = None
    if dual_head and soft_h is not None and pred_m is not None and pred_h is not None:
        pred_init = dual_head_ambient_lift(
            soft,
            soft_h,
            pred_m,
            pred_h,
            contact_ids=contact_ids,
            non_contact_id=non_contact_id,
        )
    pred = decode(
        soft,
        contact_score,
        contact_ids=contact_ids,
        non_contact_id=non_contact_id,
        thr=thr,
        mode=mode,
        gamma=gamma,
        pred_init=pred_init,
    )
    # Do not remap dual-head lifts back onto soft_meta — their material
    # came from soft_h (still group-argmax, equal among contact). Remapping
    # would erase that multi-head signal.
    if equal_material and not dual_head:
        pred = equal_material_remap(pred, soft, contact_ids=contact_ids)
    return pred
