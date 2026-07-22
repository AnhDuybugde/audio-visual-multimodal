"""Diagnose why fusion ≤ audio-only and search symmetric fusion upgrades.

Uses cached stage artifacts only. Target peek is for diagnosis; production
selection still must be source-only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.metrics import metrics_from_y_pred
from core.pool import pool_mean

NAMES = ["ambient", "leaf", "trunk", "twig"]
CONTACT = [1, 2, 3]
NON = 0
RUN = _GP / "artifacts" / "runs" / "symmetric_fusion" / "stages"


def mwin(y_row, inv, pred_seg):
    return metrics_from_y_pred(y_row, pred_seg[inv], class_names=NAMES)


def report(tag, m):
    print(
        f"{tag:40s} macro={m['macro_f1_4class']:.4f} "
        f"bin={m['binary_macro_f1']:.4f} acc={m['accuracy_4class']:.4f} "
        f"contact={m['contact_macro_f1']:.4f}"
    )


def multi_proba(clf, X, n_classes=4):
    p = clf.predict_proba(X)
    out = np.zeros((len(X), n_classes), dtype=np.float64)
    lr = clf.named_steps["logisticregression"]
    for j, c in enumerate(lr.classes_):
        out[:, int(c)] = p[:, j]
    out /= np.clip(out.sum(1, keepdims=True), 1e-12, None)
    return out


def fit_multi(X, y, C=0.1):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            max_iter=4000,
            class_weight="balanced",
            multi_class="multinomial",
            solver="lbfgs",
            random_state=42,
        ),
    ).fit(X, y)


def fit_bin(X, y, C=0.05):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C, max_iter=4000, class_weight="balanced", random_state=42
        ),
    ).fit(X, y)


def pos_proba(m, X):
    p = m.predict_proba(X)
    cl = list(m.named_steps["logisticregression"].classes_)
    return p[:, cl.index(1)] if 1 in cl else p[:, -1]


def oof_multi(X, y, C=0.1, n_splits=5):
    oof = np.zeros((len(y), 4), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr, va in skf.split(X, y):
        clf = fit_multi(X[tr], y[tr], C=C)
        oof[va] = multi_proba(clf, X[va])
    full = fit_multi(X, y, C=C)
    return oof, full


def oof_bin(X, y_bin, y_strat, C=0.05, n_splits=5):
    oof = np.zeros(len(y_bin), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr, va in skf.split(X, y_strat):
        m = fit_bin(X[tr], y_bin[tr], C=C)
        oof[va] = pos_proba(m, X[va])
    full = fit_bin(X, y_bin, C=C)
    return oof, full


def main():
    sk = np.load(RUN / "02_split" / "source_segment_keys.npy", allow_pickle=True)
    tk = np.load(RUN / "02_split" / "target_segment_keys.npy", allow_pickle=True)
    y_s_row = np.load(RUN / "02_split" / "source_y.npy")
    y_t_row = np.load(RUN / "02_split" / "target_y.npy")
    inv_t = np.load(RUN / "04_pooled" / "target_inverse.npy")
    ys = np.load(RUN / "04_pooled" / "source_y_pooled.npy")
    yt = np.load(RUN / "04_pooled" / "target_y_pooled.npy")

    def load(name, split):
        return np.load(RUN / "03_features" / f"{name}_{split}_X.npy")

    img_s_row = load("image", "source")
    img_t_row = load("image", "target")
    ssl_s = load("audio_ssl", "source")
    ssl_t = load("audio_ssl", "target")
    ah_t = load("audio_handcrafted", "target")
    rm = np.load(RUN / "03_features" / "view_robot_mix_source_X.npy")

    _, _, img_s, _ = pool_mean(sk, img_s_row, y_s_row)
    _, _, img_t, _ = pool_mean(tk, img_t_row, y_t_row)
    _, _, ssl_s_p, _ = pool_mean(sk, ssl_s, y_s_row)
    _, _, ssl_t_p, _ = pool_mean(tk, ssl_t, y_t_row)
    _, _, ah_t_p, _ = pool_mean(tk, ah_t, y_t_row)
    _, _, rm_p, _ = pool_mean(sk, rm, y_s_row)

    # packs
    Xa_s = np.hstack([rm_p, ssl_s_p]).astype(np.float32)
    Xa_t = np.hstack([ah_t_p, ssl_t_p]).astype(np.float32)
    Xi_s, Xi_t = img_s.astype(np.float32), img_t.astype(np.float32)
    Xm_s = np.hstack([rm_p, ssl_s_p, img_s]).astype(np.float32)
    Xm_t = np.hstack([ah_t_p, ssl_t_p, img_t]).astype(np.float32)

    v2 = np.load(RUN / "05_base_probs" / "target_soft_v2.npy")
    # v2 soft exists for robot TARGET only (domain audio backbone).
    v2_path = Path("fusion_v2/data/features/v2_base/segment_rule_stack_v2_base_segment_outputs.npz")
    z = np.load(v2_path, allow_pickle=True)
    order = {str(k): i for i, k in enumerate(z["segment_ids"].astype(str))}
    u_t = np.load(RUN / "04_pooled" / "target_segment_ids.npy", allow_pickle=True).astype(str)
    v2_t = np.vstack([z["p_meta"][order[k]] for k in u_t]).astype(np.float64)
    assert np.allclose(v2_t, v2)
    # Source proxy base = audio OOF multi (no image) — used only for HP selection.

    print("=== TARGET peek (diagnosis only) ===")
    report("v2 argmax", mwin(y_t_row, inv_t, v2.argmax(1)))

    # train heads
    print("training OOF heads...")
    oof_img, full_img = oof_multi(Xi_s, ys, C=0.1)
    p_img_t = multi_proba(full_img, Xi_t)
    report("image multi", mwin(y_t_row, inv_t, p_img_t.argmax(1)))

    oof_mm, full_mm = oof_multi(Xm_s, ys, C=0.05)
    p_mm_t = multi_proba(full_mm, Xm_t)
    report("mm multi learned", mwin(y_t_row, inv_t, p_mm_t.argmax(1)))

    oof_aud, full_aud = oof_multi(Xa_s, ys, C=0.1)
    p_aud_t = multi_proba(full_aud, Xa_t)
    report("audio multi learned", mwin(y_t_row, inv_t, p_aud_t.argmax(1)))
    # source proxy for HP selection (v2 not available on hand source)
    v2_s = oof_aud

    y_c = np.isin(ys, CONTACT).astype(np.int64)
    oof_c_img, full_c_img = oof_bin(Xi_s, y_c, ys, C=0.03)
    oof_c_mm, full_c_mm = oof_bin(Xm_s, y_c, ys, C=0.05)
    oof_c_aud, full_c_aud = oof_bin(Xa_s, y_c, ys, C=0.05)
    c_img_t = pos_proba(full_c_img, Xi_t)
    c_mm_t = pos_proba(full_c_mm, Xm_t)
    c_aud_t = pos_proba(full_c_aud, Xa_t)
    c_max_t = np.maximum(c_mm_t, c_img_t)

    # material-only 3-class image head (contact rows only for fit; predict on all)
    mask_c = np.isin(ys, CONTACT)
    clf_mat = fit_multi(Xi_s[mask_c], ys[mask_c], C=0.2)
    # map to 4 cols
    p3 = clf_mat.predict_proba(Xi_t)
    p_mat = np.zeros((len(yt), 4), dtype=np.float64)
    lr = clf_mat.named_steps["logisticregression"]
    for j, c in enumerate(lr.classes_):
        p_mat[:, int(c)] = p3[:, j]
    # renormalize contact only
    p_mat[:, CONTACT] /= np.clip(p_mat[:, CONTACT].sum(1, keepdims=True), 1e-12, None)
    # source OOF for 3-class material image head
    oof_mat = np.zeros((len(ys), 4), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in skf.split(Xi_s, ys):
        tr_c = tr[np.isin(ys[tr], CONTACT)]
        if len(np.unique(ys[tr_c])) < 2:
            continue
        clf = fit_multi(Xi_s[tr_c], ys[tr_c], C=0.2)
        p = clf.predict_proba(Xi_s[va])
        tmp = np.zeros((len(va), 4), dtype=np.float64)
        lr2 = clf.named_steps["logisticregression"]
        for j, c in enumerate(lr2.classes_):
            tmp[:, int(c)] = p[:, j]
        s = np.clip(tmp[:, CONTACT].sum(1, keepdims=True), 1e-12, None)
        tmp[:, CONTACT] /= s
        oof_mat[va] = tmp

    print("\n=== geometric late fusion (full soft) ===")
    for a in [0.5, 0.7, 0.85, 0.9, 0.95]:
        soft = (v2 ** a) * (p_img_t ** (1 - a))
        soft /= np.clip(soft.sum(1, keepdims=True), 1e-12, None)
        report(f"geo v2^a * img^(1-a) a={a}", mwin(y_t_row, inv_t, soft.argmax(1)))

    print("\n=== contact-dims only geo (ambient stays v2) ===")
    for w in [0.3, 0.5, 0.7, 0.85, 0.9]:
        soft = v2.copy()
        soft[:, CONTACT] = (v2[:, CONTACT] ** w) * (p_img_t[:, CONTACT] ** (1 - w))
        soft /= np.clip(soft.sum(1, keepdims=True), 1e-12, None)
        report(f"contact-geo w={w}", mwin(y_t_row, inv_t, soft.argmax(1)))

    print("\n=== material re-argmax among contact preds (product) ===")
    pred = v2.argmax(1).copy()
    m = np.isin(pred, CONTACT)
    for name, mat in [
        ("v2", v2[:, CONTACT]),
        ("img", p_img_t[:, CONTACT]),
        ("mat3", p_mat[:, CONTACT]),
        ("product", v2[:, CONTACT] * p_img_t[:, CONTACT]),
        ("product_mat3", v2[:, CONTACT] * p_mat[:, CONTACT]),
        ("geo50", np.sqrt(np.clip(v2[:, CONTACT], 1e-12, None) * np.clip(p_img_t[:, CONTACT], 1e-12, None))),
    ]:
        p = pred.copy()
        p[m] = np.array(CONTACT)[mat[m].argmax(1)]
        report(f"remap contact->{name}", mwin(y_t_row, inv_t, p))

    print("\n=== hierarchical contact gate + material ===")
    for thr in [0.35, 0.45, 0.55, 0.65, 0.75]:
        for cs_name, cs in [("c_mm", c_mm_t), ("c_max", c_max_t), ("c_img", c_img_t)]:
            for mat_name, mat in [
                ("v2", v2[:, CONTACT]),
                ("product", v2[:, CONTACT] * p_img_t[:, CONTACT]),
                ("mat3", p_mat[:, CONTACT]),
                ("prod_mat3", v2[:, CONTACT] * p_mat[:, CONTACT]),
            ]:
                pred = np.full(len(yt), NON, dtype=np.int64)
                mask = cs >= thr
                if mask.any():
                    pred[mask] = np.array(CONTACT)[mat[mask].argmax(1)]
                m = mwin(y_t_row, inv_t, pred)
                if m["macro_f1_4class"] >= 0.78:
                    report(f"hier {cs_name}>={thr} mat={mat_name}", m)

    print("\n=== residual lift + product material ===")
    for thr in [0.4, 0.5, 0.6, 0.7, 0.8, 0.85]:
        for cs_name, cs in [("c_img", c_img_t), ("c_max", c_max_t), ("c_mm", c_mm_t)]:
            pred = v2.argmax(1).copy()
            lift = (pred == NON) & (cs >= thr)
            if lift.any():
                mat = v2[lift][:, CONTACT] * p_img_t[lift][:, CONTACT]
                pred[lift] = np.array(CONTACT)[mat.argmax(1)]
            # also rematerialize all contact
            m = np.isin(pred, CONTACT)
            mat_all = v2[:, CONTACT] * p_img_t[:, CONTACT]
            pred[m] = np.array(CONTACT)[mat_all[m].argmax(1)]
            mm = mwin(y_t_row, inv_t, pred)
            if mm["macro_f1_4class"] >= 0.76:
                report(f"resid+remap {cs_name}>={thr}", mm)

    print("\n=== blend v2 with image multi (linear) ===")
    for w in [0.5, 0.7, 0.85, 0.9, 0.95]:
        soft = w * v2 + (1 - w) * p_img_t
        soft /= np.clip(soft.sum(1, keepdims=True), 1e-12, None)
        report(f"lin blend w_v2={w}", mwin(y_t_row, inv_t, soft.argmax(1)))

    print("\n=== soft = v2; logit boost from image contact only (equal) ===")
    for g in [0.0, 0.5, 1.0, 1.5, 2.0]:
        logits = np.log(np.clip(v2, 1e-12, None))
        for j in CONTACT:
            logits[:, j] += g * c_img_t
        report(f"logit_boost img g={g}", mwin(y_t_row, inv_t, logits.argmax(1)))

    print("\n=== hybrid: soft = contact-geo + residual image lift ===")
    best = None
    for w in [0.5, 0.7, 0.85, 0.9]:
        soft = v2.copy()
        soft[:, CONTACT] = (v2[:, CONTACT] ** w) * (p_img_t[:, CONTACT] ** (1 - w))
        soft /= np.clip(soft.sum(1, keepdims=True), 1e-12, None)
        for thr in [0.5, 0.6, 0.7, 0.8, 0.9]:
            pred = soft.argmax(1).copy()
            lift = (pred == NON) & (c_img_t >= thr)
            if lift.any():
                pred[lift] = np.array(CONTACT)[soft[lift][:, CONTACT].argmax(1)]
            mm = mwin(y_t_row, inv_t, pred)
            if best is None or mm["macro_f1_4class"] > best[0]:
                best = (mm["macro_f1_4class"], w, thr, mm)
            if mm["macro_f1_4class"] >= 0.78:
                report(f"hyb w={w} thr={thr}", mm)
    if best:
        print("BEST hybrid", best[1], best[2], best[0])
        report("best", best[3])

    # Source-selected version of best-looking family: contact-geo + residual
    print("\n=== SOURCE selection for contact-geo + residual image ===")
    # need image oof soft on source
    oof_img_soft = oof_img
    oof_c_img_s = oof_c_img
    # for source we don't have "v2" quality the same way - use v2_s
    results = []
    for w in [0.5, 0.7, 0.85, 0.9, 0.95, 1.0]:
        soft_s = v2_s.copy()
        if w < 1.0:
            soft_s[:, CONTACT] = (v2_s[:, CONTACT] ** w) * (
                oof_img_soft[:, CONTACT] ** (1 - w)
            )
            soft_s /= np.clip(soft_s.sum(1, keepdims=True), 1e-12, None)
        for thr in [1.01, 0.9, 0.8, 0.7, 0.6, 0.5]:
            pred = soft_s.argmax(1).copy()
            if thr <= 1.0:
                lift = (pred == NON) & (oof_c_img_s >= thr)
                if lift.any():
                    pred[lift] = np.array(CONTACT)[soft_s[lift][:, CONTACT].argmax(1)]
            m = metrics_from_y_pred(ys, pred, class_names=NAMES)
            results.append((m["macro_f1_4class"], m["binary_macro_f1"], w, thr))
    results.sort(reverse=True)
    print("top source configs:")
    for r in results[:10]:
        print(f"  macro={r[0]:.4f} bin={r[1]:.4f} w={r[2]} thr={r[3]}")

    # apply top source configs on target
    print("\n=== apply source-selected configs on TARGET ===")
    for _, _, w, thr in results[:5]:
        soft = v2_t.copy()
        if w < 1.0:
            soft[:, CONTACT] = (v2_t[:, CONTACT] ** w) * (
                p_img_t[:, CONTACT] ** (1 - w)
            )
            soft /= np.clip(soft.sum(1, keepdims=True), 1e-12, None)
        pred = soft.argmax(1).copy()
        if thr <= 1.0:
            lift = (pred == NON) & (c_img_t >= thr)
            if lift.any():
                pred[lift] = np.array(CONTACT)[soft[lift][:, CONTACT].argmax(1)]
        report(f"src-sel w={w} thr={thr}", mwin(y_t_row, inv_t, pred))

    # Another family: product material remap only (no lift) - source select?
    print("\n=== product remap only ===")
    pred = v2_t.argmax(1).copy()
    m = np.isin(pred, CONTACT)
    pred[m] = np.array(CONTACT)[(v2_t[:, CONTACT] * p_img_t[:, CONTACT])[m].argmax(1)]
    report("product remap only", mwin(y_t_row, inv_t, pred))

    # 3-class material when contact
    pred = v2_t.argmax(1).copy()
    m = np.isin(pred, CONTACT)
    pred[m] = np.array(CONTACT)[p_mat[m][:, CONTACT].argmax(1)]
    report("mat3 remap only", mwin(y_t_row, inv_t, pred))

    pred = v2_t.argmax(1).copy()
    m = np.isin(pred, CONTACT)
    pred[m] = np.array(CONTACT)[(v2_t[:, CONTACT] * p_mat[:, CONTACT])[m].argmax(1)]
    report("prod mat3 remap", mwin(y_t_row, inv_t, pred))


if __name__ == "__main__":
    main()
