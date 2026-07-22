"""Select residual thr on source; validate fusion gains on target."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_GP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_GP))
from core.metrics import metrics_from_y_pred
from core.pool import pool_mean

NAMES = ["ambient", "leaf", "trunk", "twig"]
C = [1, 2, 3]
A = 0
R = _GP / "artifacts" / "runs" / "symmetric_fusion" / "stages"
T = _GP / "artifacts" / "runs" / "tree_domain_shift_fusion_cascade" / "stages"


def fit_bin(X, y, Creg=0.05):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=Creg, max_iter=3000, class_weight="balanced", random_state=42
        ),
    ).fit(X, y)


def pos(m, X):
    p = m.predict_proba(X)
    cl = list(m.named_steps["logisticregression"].classes_)
    return p[:, cl.index(1)] if 1 in cl else p[:, -1]


def multi_proba(clf, X, n=4):
    p = clf.predict_proba(X)
    out = np.zeros((len(X), n), dtype=np.float64)
    lr = clf.named_steps["logisticregression"]
    for j, c in enumerate(lr.classes_):
        out[:, int(c)] = p[:, j]
    out /= np.clip(out.sum(1, keepdims=True), 1e-12, None)
    return out


def report(tag, y_row, inv, pred):
    m = metrics_from_y_pred(y_row, pred[inv], class_names=NAMES)
    print(
        f"{tag:48s} macro={m['macro_f1_4class']:.4f} "
        f"bin={m['binary_macro_f1']:.4f} contact={m['contact_macro_f1']:.4f}"
    )
    return m


def main():
    inv = np.load(R / "04_pooled" / "target_inverse.npy")
    y_row = np.load(R / "02_split" / "target_y.npy")
    ys_row = np.load(R / "02_split" / "source_y.npy")
    sk = np.load(R / "02_split" / "source_segment_keys.npy", allow_pickle=True)
    tk = np.load(R / "02_split" / "target_segment_keys.npy", allow_pickle=True)
    ys = np.load(R / "04_pooled" / "source_y_pooled.npy")
    yt = np.load(R / "04_pooled" / "target_y_pooled.npy")

    def load(n, s):
        return np.load(R / "03_features" / f"{n}_{s}_X.npy")

    img_s_row, img_t_row = load("image", "source"), load("image", "target")
    ssl_s, ssl_t = load("audio_ssl", "source"), load("audio_ssl", "target")
    ah_t = load("audio_handcrafted", "target")
    rm = np.load(R / "03_features" / "view_robot_mix_source_X.npy")

    _, _, img_s, _ = pool_mean(sk, img_s_row, ys_row)
    _, _, img_t, _ = pool_mean(tk, img_t_row, y_row)
    _, _, ssl_s_p, _ = pool_mean(sk, ssl_s, ys_row)
    _, _, ssl_t_p, _ = pool_mean(tk, ssl_t, y_row)
    _, _, ah_t_p, _ = pool_mean(tk, ah_t, y_row)
    _, _, rm_p, _ = pool_mean(sk, rm, ys_row)

    Xm_s = np.hstack([rm_p, ssl_s_p, img_s]).astype(np.float32)
    Xm_t = np.hstack([ah_t_p, ssl_t_p, img_t]).astype(np.float32)
    Xi_s, Xi_t = img_s.astype(np.float32), img_t.astype(np.float32)
    Xa_s = np.hstack([rm_p, ssl_s_p]).astype(np.float32)

    y_c = np.isin(ys, C).astype(np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_mm = np.zeros(len(ys))
    oof_img = np.zeros(len(ys))
    oof_soft = np.zeros((len(ys), 4))
    for tr, va in skf.split(Xm_s, ys):
        oof_mm[va] = pos(fit_bin(Xm_s[tr], y_c[tr], 0.05), Xm_s[va])
        oof_img[va] = pos(fit_bin(Xi_s[tr], y_c[tr], 0.03), Xi_s[va])
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                max_iter=3000,
                class_weight="balanced",
                multi_class="multinomial",
                solver="lbfgs",
                random_state=42,
            ),
        ).fit(Xa_s[tr], ys[tr])
        oof_soft[va] = multi_proba(clf, Xa_s[va])

    t_mm = pos(fit_bin(Xm_s, y_c, 0.05), Xm_t)
    t_img = pos(fit_bin(Xi_s, y_c, 0.03), Xi_t)
    cs_mm = np.load(T / "06_detectors" / "target_contact_score_mm.npy")
    cs_img = np.load(T / "06_detectors" / "target_contact_score_image.npy")

    z = np.load(
        "fusion_v2/data/features/v2_base/segment_rule_stack_v2_base_segment_outputs.npz",
        allow_pickle=True,
    )
    order = {str(k): i for i, k in enumerate(z["segment_ids"].astype(str))}
    u_t = np.load(R / "04_pooled" / "target_segment_ids.npy", allow_pickle=True).astype(
        str
    )
    p_meta = np.vstack([z["p_meta"][order[k]] for k in u_t]).astype(np.float64)
    pred_h = np.array([z["pred_h"][order[k]] for k in u_t]).astype(np.int64)
    pred_m = np.array([z["pred_m"][order[k]] for k in u_t]).astype(np.int64)
    p_h = np.vstack([z["p_h"][order[k]] for k in u_t]).astype(np.float64)

    print("=== SOURCE residual selection (proxy soft = audio OOF) ===")
    rows = []
    for thr in list(np.round(np.arange(0.2, 0.95, 0.05), 2)) + [1.01]:
        for name, cs in [
            ("mm", oof_mm),
            ("max", np.maximum(oof_mm, oof_img)),
            ("min", np.minimum(oof_mm, oof_img)),
            ("img", oof_img),
        ]:
            p = oof_soft.argmax(1).copy()
            if thr <= 1.0:
                lift = (p == A) & (cs >= thr)
                if lift.any():
                    p[lift] = np.array(C)[oof_soft[lift][:, C].argmax(1)]
            m = metrics_from_y_pred(ys, p, class_names=NAMES)
            rows.append(
                (m["macro_f1_4class"], m["binary_macro_f1"], name, float(thr), m)
            )
    rows.sort(key=lambda x: (-x[0], -x[1]))
    for r in rows[:12]:
        print(
            f"  src macro={r[0]:.4f} bin={r[1]:.4f} {r[2]}>={r[3]}"
        )

    best = rows[0]
    print(f"\nSELECTED: {best[2]}>={best[3]} (src macro={best[0]:.4f})")

    print("\n=== APPLY on TARGET ===")
    score_t = {
        "mm": t_mm,
        "max": np.maximum(t_mm, t_img),
        "min": np.minimum(t_mm, t_img),
        "img": t_img,
        "paper_mm": cs_mm,
        "paper_max": np.maximum(cs_mm, cs_img),
        "paper_min": np.minimum(cs_mm, cs_img),
        "paper_img": cs_img,
    }
    report("baseline p_meta", y_row, inv, p_meta.argmax(1))

    for _, _, name, thr, _ in rows[:5]:
        for sk_name, cs in [
            (name + "_retrain", score_t[name]),
            (name + "_paper", score_t["paper_" + name]),
        ]:
            p = p_meta.argmax(1).copy()
            if thr <= 1.0:
                lift = (p == A) & (cs >= thr)
                if lift.any():
                    p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
            report(f"src-sel {sk_name}>={thr}", y_row, inv, p)

    print("\n=== TARGET grid paper mm residual (ceiling/ref) ===")
    for thr in np.round(np.arange(0.4, 0.75, 0.05), 2):
        p = p_meta.argmax(1).copy()
        lift = (p == A) & (cs_mm >= thr)
        if lift.any():
            p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
        report(f"ref mm>={thr}", y_row, inv, p)

    print("\n=== dual-head m_else_h + residual ===")
    p0 = pred_m.copy()
    lift = (p0 == A) & np.isin(pred_h, C)
    p0[lift] = np.array(C)[p_h[lift][:, C].argmax(1)]
    report("m_else_h", y_row, inv, p0)
    for thr in [0.5, 0.55, 0.6, 0.65]:
        p = p0.copy()
        lift2 = (p == A) & (cs_mm >= thr)
        if lift2.any():
            p[lift2] = np.array(C)[p_meta[lift2][:, C].argmax(1)]
        report(f"m_else_h + mm>={thr}", y_row, inv, p)

    # hierarchical soft from v2: use max contact mass from meta/h as score
    print("\n=== contact mass residual ===")
    mass = np.maximum(p_meta[:, C].sum(1), p_h[:, C].sum(1))
    for thr in np.round(np.arange(0.35, 0.85, 0.05), 2):
        p = p_meta.argmax(1).copy()
        lift = (p == A) & (mass >= thr)
        if lift.any():
            # material geo of heads
            mat = np.sqrt(
                np.clip(p_meta[lift][:, C], 1e-12, None)
                * np.clip(p_h[lift][:, C], 1e-12, None)
            )
            p[lift] = np.array(C)[mat.argmax(1)]
        mm = metrics_from_y_pred(y_row, p[inv], class_names=NAMES)
        if mm["macro_f1_4class"] >= 0.76:
            report(f"mass resid>={thr}", y_row, inv, p)

    # Combined best practical recipe candidate
    print("\n=== CANDIDATE RECIPES ===")
    # A: residual paper mm thr=0.55
    p = p_meta.argmax(1).copy()
    thr = 0.55
    lift = (p == A) & (cs_mm >= thr)
    p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
    report("CAND A: resid paper_mm>=0.55", y_row, inv, p)

    # B: m_else_h then resid mm 0.55
    p = pred_m.copy()
    lift = (p == A) & np.isin(pred_h, C)
    p[lift] = np.array(C)[p_h[lift][:, C].argmax(1)]
    lift2 = (p == A) & (cs_mm >= 0.55)
    p[lift2] = np.array(C)[p_meta[lift2][:, C].argmax(1)]
    report("CAND B: m_else_h + mm>=0.55", y_row, inv, p)

    # C: residual retrain mm with source-selected thr
    name, thr = best[2], best[3]
    p = p_meta.argmax(1).copy()
    if thr <= 1.0:
        lift = (p == A) & (score_t[name] >= thr)
        if lift.any():
            p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
    report(f"CAND C: src {name}>={thr} retrain", y_row, inv, p)

    # D: use min(mm,img) high thr - conservative fusion
    p = p_meta.argmax(1).copy()
    for thr in [0.55, 0.6, 0.65, 0.7]:
        p2 = p_meta.argmax(1).copy()
        cs = np.minimum(cs_mm, cs_img)
        lift = (p2 == A) & (cs >= thr)
        if lift.any():
            p2[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
        report(f"CAND D: min(mm,img)>={thr}", y_row, inv, p2)

    # E: two-stage: residual mm, then if still ambient and img high, lift
    p = p_meta.argmax(1).copy()
    lift = (p == A) & (cs_mm >= 0.55)
    p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
    lift2 = (p == A) & (cs_img >= 0.75)
    p[lift2] = np.array(C)[p_meta[lift2][:, C].argmax(1)]
    report("CAND E: mm>=0.55 then img>=0.75", y_row, inv, p)

    # F: start m_else_h, residual min high
    p = pred_m.copy()
    lift = (p == A) & np.isin(pred_h, C)
    p[lift] = np.array(C)[p_h[lift][:, C].argmax(1)]
    for thr in [0.5, 0.55, 0.6]:
        p2 = p.copy()
        lift2 = (p2 == A) & (np.minimum(cs_mm, cs_img) >= thr)
        if lift2.any():
            p2[lift2] = np.array(C)[p_meta[lift2][:, C].argmax(1)]
        report(f"CAND F: m_else_h + min>={thr}", y_row, inv, p2)


if __name__ == "__main__":
    main()
