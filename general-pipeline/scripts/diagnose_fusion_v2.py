"""Symmetric reinterpretation of paper fusion lifts (no trunk favoritism)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_GP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_GP))
from core.metrics import metrics_from_y_pred
from core.pool import pool_mean
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

NAMES = ["ambient", "leaf", "trunk", "twig"]
C = [1, 2, 3]
A = 0
R = _GP / "artifacts" / "runs" / "symmetric_fusion" / "stages"
T = _GP / "artifacts" / "runs" / "tree_domain_shift_fusion_cascade" / "stages"


def report(tag, y, inv, pred):
    m = metrics_from_y_pred(y, pred[inv], class_names=NAMES)
    print(
        f"{tag:50s} macro={m['macro_f1_4class']:.4f} "
        f"bin={m['binary_macro_f1']:.4f} contact={m['contact_macro_f1']:.4f}"
    )
    return m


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


def main():
    inv = np.load(R / "04_pooled" / "target_inverse.npy")
    y = np.load(R / "02_split" / "target_y.npy")
    yt = np.load(R / "04_pooled" / "target_y_pooled.npy")
    ys = np.load(R / "04_pooled" / "source_y_pooled.npy")
    sk = np.load(R / "02_split" / "source_segment_keys.npy", allow_pickle=True)
    tk = np.load(R / "02_split" / "target_segment_keys.npy", allow_pickle=True)
    ys_row = np.load(R / "02_split" / "source_y.npy")

    z = np.load(
        "fusion_v2/data/features/v2_base/segment_rule_stack_v2_base_segment_outputs.npz",
        allow_pickle=True,
    )
    order = {str(k): i for i, k in enumerate(z["segment_ids"].astype(str))}
    u_t = np.load(R / "04_pooled" / "target_segment_ids.npy", allow_pickle=True).astype(
        str
    )
    idx = [order[k] for k in u_t]
    p_meta = z["p_meta"][idx].astype(np.float64)
    pred_h = z["pred_h"][idx].astype(np.int64)
    pred_m = z["pred_m"][idx].astype(np.int64)
    p_h = z["p_h"][idx].astype(np.float64)
    pred_base = np.load(T / "05_base_probs" / "target_pred_base.npy")

    cs_mm = np.load(T / "06_detectors" / "target_contact_score_mm.npy")
    cs_img = np.load(T / "06_detectors" / "target_contact_score_image.npy")
    tr_mm = np.load(T / "06_detectors" / "target_trunk_score_mm.npy")
    tr_img = np.load(T / "06_detectors" / "target_trunk_score_image.npy")

    print("=== baselines ===")
    report("paper pred_base (trunk prefer)", y, inv, pred_base)
    report("p_meta argmax", y, inv, p_meta.argmax(1))
    report("pred_m", y, inv, pred_m)
    report("pred_h", y, inv, pred_h)

    # paper cascade steps with trunk assign
    p = pred_base.copy()
    m = (p == A) & (tr_mm >= 0.5) & (np.maximum(cs_mm, cs_img) >= 0.1)
    p[m] = 2
    report("paper amb_lift->trunk", y, inv, p)
    m2 = (p == A) & (tr_img >= 0.625)
    p[m2] = 2
    report("paper +secondary->trunk", y, inv, p)
    # paper material with b_leaf
    logits = np.log(np.clip(p_meta, 1e-12, None))
    logits[:, 1] -= 1.3  # b_leaf
    mat = np.isin(p, C)
    p[mat] = np.array(C)[logits[mat][:, C].argmax(1)]
    report("paper full-ish (approx)", y, inv, p)

    print("\n=== SYMMETRIC: paper gates, group-assign ===")
    p = p_meta.argmax(1).copy()
    m = (p == A) & (tr_mm >= 0.5) & (np.maximum(cs_mm, cs_img) >= 0.1)
    p[m] = np.array(C)[p_meta[m][:, C].argmax(1)]
    report("amb_lift trunk-gate -> group(meta)", y, inv, p)
    m2 = (p == A) & (tr_img >= 0.625)
    p[m2] = np.array(C)[p_meta[m2][:, C].argmax(1)]
    report("+sec trunk-gate -> group(meta)", y, inv, p)
    mat = np.isin(p, C)
    p[mat] = np.array(C)[p_meta[mat][:, C].argmax(1)]
    report("+equal material", y, inv, p)

    # contact-only residual (no trunk score) — fully symmetric
    print("\n=== residual contact-only (symmetric) ===")
    best = []
    for thr in np.round(np.arange(0.15, 0.95, 0.05), 2):
        for cs_name, cs in [
            ("mm", cs_mm),
            ("img", cs_img),
            ("max", np.maximum(cs_mm, cs_img)),
            ("min", np.minimum(cs_mm, cs_img)),
        ]:
            p = p_meta.argmax(1).copy()
            lift = (p == A) & (cs >= thr)
            if lift.any():
                p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
            mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
            best.append((mm["macro_f1_4class"], mm["binary_macro_f1"], cs_name, thr, p))
    best.sort(key=lambda x: (-x[0], -x[1]))
    for row in best[:12]:
        report(f"resid {row[2]}>={row[3]}", y, inv, row[4])

    print("\n=== hierarchical contact gate ===")
    best = []
    for thr in np.round(np.arange(0.15, 0.9, 0.05), 2):
        for cs_name, cs in [
            ("mm", cs_mm),
            ("max", np.maximum(cs_mm, cs_img)),
            ("img", cs_img),
        ]:
            p = np.full(len(yt), A, dtype=np.int64)
            m = cs >= thr
            if m.any():
                p[m] = np.array(C)[p_meta[m][:, C].argmax(1)]
            mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
            best.append((mm["macro_f1_4class"], mm["binary_macro_f1"], cs_name, thr, p))
    best.sort(key=lambda x: (-x[0], -x[1]))
    for row in best[:10]:
        report(f"hier {row[2]}>={row[3]}", y, inv, row[4])

    print("\n=== dual-head fusion (symmetric) ===")
    # if either head contact -> contact group from better soft
    for rule in ["or_meta", "or_h", "and_meta", "m_else_h_group", "max_contact_mass"]:
        if rule == "or_meta":
            contactish = np.isin(pred_h, C) | np.isin(pred_m, C)
            p = np.where(
                contactish, np.array(C)[p_meta[:, C].argmax(1)], np.full(len(yt), A)
            )
        elif rule == "or_h":
            contactish = np.isin(pred_h, C) | np.isin(pred_m, C)
            p = np.where(
                contactish, np.array(C)[p_h[:, C].argmax(1)], np.full(len(yt), A)
            )
        elif rule == "and_meta":
            contactish = np.isin(pred_h, C) & np.isin(pred_m, C)
            p = pred_m.copy()
            p[contactish] = np.array(C)[p_meta[contactish][:, C].argmax(1)]
            # if disagree keep m
        elif rule == "m_else_h_group":
            p = pred_m.copy()
            lift = (pred_m == A) & np.isin(pred_h, C)
            p[lift] = np.array(C)[p_h[lift][:, C].argmax(1)]
        else:
            # max contact probability mass from either head
            mass_m = p_meta[:, C].sum(1)
            mass_h = p_h[:, C].sum(1)
            use_h = mass_h > mass_m
            soft = p_meta.copy()
            soft[use_h] = p_h[use_h]
            p = soft.argmax(1)
        report(rule, y, inv, p)

    # Contact mass threshold on max(meta,h)
    print("\n=== contact mass thresholds ===")
    mass = np.maximum(p_meta[:, C].sum(1), p_h[:, C].sum(1))
    for thr in np.round(np.arange(0.2, 0.9, 0.05), 2):
        p = np.full(len(yt), A, dtype=np.int64)
        m = mass >= thr
        # material: product of heads among contact
        mat = np.sqrt(np.clip(p_meta[:, C], 1e-12, None) * np.clip(p_h[:, C], 1e-12, None))
        p[m] = np.array(C)[mat[m].argmax(1)]
        mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
        if mm["macro_f1_4class"] >= 0.77:
            report(f"mass>={thr} geo-heads mat", y, inv, p)

    print("\n=== logit boost equal with paper contact scores ===")
    for g in [0, 0.25, 0.5, 0.75, 1, 1.5, 2]:
        for cs_name, cs in [
            ("mm", cs_mm),
            ("max", np.maximum(cs_mm, cs_img)),
            ("img", cs_img),
        ]:
            logits = np.log(np.clip(p_meta, 1e-12, None))
            for j in C:
                logits[:, j] += g * cs
            p = logits.argmax(1)
            mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
            if mm["macro_f1_4class"] >= 0.75:
                report(f"boost g={g} {cs_name}", y, inv, p)

    # Temperature-scaled dual soft
    print("\n=== dual soft geometric / linear blends ===")
    for a in [0.3, 0.5, 0.7, 0.85]:
        soft = (p_meta**a) * (p_h ** (1 - a))
        soft /= soft.sum(1, keepdims=True)
        report(f"geo meta^a * h a={a}", y, inv, soft.argmax(1))
    for w in [0.5, 0.7, 0.85]:
        soft = w * p_meta + (1 - w) * p_h
        soft /= soft.sum(1, keepdims=True)
        report(f"lin meta w={w}", y, inv, soft.argmax(1))

    # ---- Build better MM contact residual with same packs as paper ----
    print("\n=== retrain residual packs; residual lift grid ===")
    def load(n, s):
        return np.load(R / "03_features" / f"{n}_{s}_X.npy")

    img_s_row, img_t_row = load("image", "source"), load("image", "target")
    ssl_s, ssl_t = load("audio_ssl", "source"), load("audio_ssl", "target")
    ah_t = load("audio_handcrafted", "target")
    rm = np.load(R / "03_features" / "view_robot_mix_source_X.npy")
    _, _, img_s, _ = pool_mean(sk, img_s_row, ys_row)
    _, _, img_t, _ = pool_mean(tk, img_t_row, ys_row * 0)  # y unused for X
    # fix pool for target
    _, _, img_t, _ = pool_mean(tk, img_t_row, yt)
    _, _, ssl_s_p, _ = pool_mean(sk, ssl_s, ys_row)
    _, _, ssl_t_p, _ = pool_mean(tk, ssl_t, yt)
    _, _, ah_t_p, _ = pool_mean(tk, ah_t, yt)
    _, _, rm_p, _ = pool_mean(sk, rm, ys_row)

    Xm_s = np.hstack([rm_p, ssl_s_p, img_s]).astype(np.float32)
    Xm_t = np.hstack([ah_t_p, ssl_t_p, img_t]).astype(np.float32)
    Xi_s, Xi_t = img_s.astype(np.float32), img_t.astype(np.float32)

    y_c = np.isin(ys, C).astype(np.int64)
    # OOF contact for source selection
    oof_mm = np.zeros(len(ys))
    oof_img = np.zeros(len(ys))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in skf.split(Xm_s, ys):
        oof_mm[va] = pos(fit_bin(Xm_s[tr], y_c[tr], 0.05), Xm_s[va])
        oof_img[va] = pos(fit_bin(Xi_s[tr], y_c[tr], 0.03), Xi_s[va])
    full_mm = fit_bin(Xm_s, y_c, 0.05)
    full_img = fit_bin(Xi_s, y_c, 0.03)
    t_mm = pos(full_mm, Xm_t)
    t_img = pos(full_img, Xi_t)
    print(
        "score corr paper vs retrain mm",
        np.corrcoef(cs_mm, t_mm)[0, 1],
        "img",
        np.corrcoef(cs_img, t_img)[0, 1],
    )

    # SOURCE-select residual thr using p_meta is N/A; use audio OOF multi as proxy base
    # Actually for residual thr on TARGET with p_meta: select thr on source using
    # learned audio soft OOF as base + contact OOF
    from sklearn.linear_model import LogisticRegression as LR

    # audio OOF soft
    Xa_s = np.hstack([rm_p, ssl_s_p]).astype(np.float32)
    oof_soft = np.zeros((len(ys), 4))
    for tr, va in skf.split(Xa_s, ys):
        clf = make_pipeline(
            StandardScaler(),
            LR(
                C=0.2,
                max_iter=3000,
                class_weight="balanced",
                multi_class="multinomial",
                solver="lbfgs",
                random_state=42,
            ),
        ).fit(Xa_s[tr], ys[tr])
        oof_soft[va] = multi_proba(clf, Xa_s[va])

    print("\n=== SOURCE select residual thr (proxy base=audio OOF) ===")
    src_rows = []
    for thr in np.round(np.arange(0.2, 0.95, 0.05), 2):
        for cs_name, cs in [
            ("mm", oof_mm),
            ("max", np.maximum(oof_mm, oof_img)),
            ("img", oof_img),
            ("min", np.minimum(oof_mm, oof_img)),
        ]:
            p = oof_soft.argmax(1).copy()
            lift = (p == A) & (cs >= thr)
            if lift.any():
                p[lift] = np.array(C)[oof_soft[lift][:, C].argmax(1)]
            # also pure argmax baseline thr=1.01
            mm = metrics_from_y_pred(ys, p, class_names=NAMES)
            src_rows.append((mm["macro_f1_4class"], mm["binary_macro_f1"], cs_name, thr))
    # include no-lift
    mm0 = metrics_from_y_pred(ys, oof_soft.argmax(1), class_names=NAMES)
    src_rows.append((mm0["macro_f1_4class"], mm0["binary_macro_f1"], "none", 1.01))
    src_rows.sort(reverse=True)
    print("top source residual:")
    for r in src_rows[:8]:
        print(f"  macro={r[0]:.4f} bin={r[1]:.4f} {r[2]}>={r[3]}")

    print("\n=== apply source-selected residual on TARGET with p_meta ===")
    score_map = {
        "mm": t_mm,
        "max": np.maximum(t_mm, t_img),
        "img": t_img,
        "min": np.minimum(t_mm, t_img),
        "none": np.zeros(len(yt)),
    }
    for _, _, cs_name, thr in src_rows[:5]:
        p = p_meta.argmax(1).copy()
        if cs_name != "none" and thr <= 1.0:
            lift = (p == A) & (score_map[cs_name] >= thr)
            if lift.any():
                p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
        report(f"src-sel resid {cs_name}>={thr}", y, inv, p)

    # Oracle residual (peek) for ceiling
    print("\n=== ORACLE residual ceiling on target ===")
    for thr in np.round(np.arange(0.2, 0.95, 0.05), 2):
        for cs_name, cs in [
            ("mm", t_mm),
            ("max", np.maximum(t_mm, t_img)),
            ("paper_mm", cs_mm),
            ("paper_max", np.maximum(cs_mm, cs_img)),
        ]:
            p = p_meta.argmax(1).copy()
            lift = (p == A) & (cs >= thr)
            if lift.any():
                p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
            mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
            if mm["macro_f1_4class"] >= 0.78:
                report(f"ORACLE {cs_name}>={thr}", y, inv, p)

    # Try: suppress false contact when image says ambient strongly
    print("\n=== contact suppress with image (symmetric protect ambient) ===")
    # if pred contact but cs_img low and p_meta ambient mass high -> ambient
    for thr in [0.2, 0.3, 0.4, 0.5]:
        p = p_meta.argmax(1).copy()
        suppress = np.isin(p, C) & (cs_img < thr) & (p_meta[:, A] > 0.3)
        p[suppress] = A
        report(f"suppress contact if img<{thr}", y, inv, p)

    # Combined: residual lift + suppress
    for thr_l in [0.5, 0.6, 0.7, 0.8]:
        for thr_s in [0.2, 0.3, 0.4]:
            p = p_meta.argmax(1).copy()
            lift = (p == A) & (cs_mm >= thr_l)
            if lift.any():
                p[lift] = np.array(C)[p_meta[lift][:, C].argmax(1)]
            suppress = np.isin(p, C) & (cs_img < thr_s) & (p_meta[:, A] > 0.25)
            p[suppress] = A
            mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
            if mm["macro_f1_4class"] >= 0.76:
                report(f"lift mm>={thr_l} +supp img<{thr_s}", y, inv, p)

    # ---- Uncertainty-gated image material (only when meta contact entropy high) ----
    print("\n=== uncertainty-gated material (image only if unsure) ===")
    # train image multi
    clf_img = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1,
            max_iter=3000,
            class_weight="balanced",
            multi_class="multinomial",
            solver="lbfgs",
            random_state=42,
        ),
    ).fit(Xi_s, ys)
    p_img = multi_proba(clf_img, Xi_t)
    ent = -np.sum(p_meta * np.log(np.clip(p_meta, 1e-12, None)), axis=1)
    contact_ent = -np.sum(
        p_meta[:, C] / np.clip(p_meta[:, C].sum(1, keepdims=True), 1e-12, None)
        * np.log(
            np.clip(
                p_meta[:, C] / np.clip(p_meta[:, C].sum(1, keepdims=True), 1e-12, None),
                1e-12,
                None,
            )
        ),
        axis=1,
    )
    for ent_thr in [0.5, 0.7, 0.9, 1.0, 1.1]:
        p = p_meta.argmax(1).copy()
        m = np.isin(p, C) & (contact_ent >= ent_thr)
        if m.any():
            # product only on uncertain
            mat = p_meta[:, C] * p_img[:, C]
            p[m] = np.array(C)[mat[m].argmax(1)]
        report(f"uncert mat ent>={ent_thr} n={int(m.sum())}", y, inv, p)

    # ---- Use paper's full cascade but replace set_pred_to trunk with group ----
    print("\n=== paper cascade rewritten group-assign + no b_leaf ===")
    p = pred_base.copy()  # has trunk prefer - asymmetric base
    report("start paper base", y, inv, p)
    # Replace: if we start from p_meta pure
    p = p_meta.argmax(1).copy()
    m = (p == A) & (tr_mm >= 0.5) & (np.maximum(cs_mm, cs_img) >= 0.1)
    n1 = int(m.sum())
    p[m] = np.array(C)[p_meta[m][:, C].argmax(1)]
    m2 = (p == A) & (tr_img >= 0.625)
    n2 = int(m2.sum())
    p[m2] = np.array(C)[p_meta[m2][:, C].argmax(1)]
    report(f"group cascade n_amb={n1} n_sec={n2}", y, inv, p)

    # What if we use trunk scores only as "high contact confidence" proxy
    # i.e. max of all residual confidences without class meaning?
    # Can't use trunk score as contact without class favoritism in training
    # UNLESS we train 3 one-vs-rest and take max equally - that's symmetric!
    print("\n=== max of one-vs-rest contact class residuals (symmetric) ===")
    oof_ovr = {c: np.zeros(len(ys)) for c in C}
    t_ovr = {}
    for c in C:
        yb = (ys == c).astype(np.int64)
        oof = np.zeros(len(ys))
        for tr, va in skf.split(Xm_s, ys):
            oof[va] = pos(fit_bin(Xm_s[tr], yb[tr], 0.05), Xm_s[va])
        oof_ovr[c] = oof
        t_ovr[c] = pos(fit_bin(Xm_s, yb, 0.05), Xm_t)
    max_ovr_t = np.maximum.reduce([t_ovr[c] for c in C])
    max_ovr_s = np.maximum.reduce([oof_ovr[c] for c in C])
    # residual with max ovr
    for thr in np.round(np.arange(0.3, 0.9, 0.05), 2):
        p = p_meta.argmax(1).copy()
        lift = (p == A) & (max_ovr_t >= thr)
        if lift.any():
            # assign to argmax among the three OVR scores (equal treatment)
            stack = np.stack([t_ovr[c] for c in C], axis=1)
            p[lift] = np.array(C)[stack[lift].argmax(1)]
        mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
        if mm["macro_f1_4class"] >= 0.76:
            report(f"maxOVR lift thr={thr}", y, inv, p)
    # assign material always via OVR among contact preds
    p = p_meta.argmax(1).copy()
    m = np.isin(p, C)
    stack = np.stack([t_ovr[c] for c in C], axis=1)
    p[m] = np.array(C)[stack[m].argmax(1)]
    report("remap contact via max OVR heads", y, inv, p)
    # product p_meta * ovr
    p = p_meta.argmax(1).copy()
    m = np.isin(p, C)
    prod = p_meta[:, C] * stack
    p[m] = np.array(C)[prod[m].argmax(1)]
    report("remap contact via meta*OVR", y, inv, p)

    # residual + OVR material
    for thr in [0.4, 0.5, 0.6, 0.7]:
        p = p_meta.argmax(1).copy()
        lift = (p == A) & (max_ovr_t >= thr)
        stack = np.stack([t_ovr[c] for c in C], axis=1)
        if lift.any():
            p[lift] = np.array(C)[stack[lift].argmax(1)]
        m = np.isin(p, C)
        prod = p_meta[:, C] * np.clip(stack, 1e-6, None)
        p[m] = np.array(C)[prod[m].argmax(1)]
        mm = metrics_from_y_pred(y, p[inv], class_names=NAMES)
        if mm["macro_f1_4class"] >= 0.76:
            report(f"OVR resid+prod mat thr={thr}", y, inv, p)

    # SOURCE select OVR residual
    print("\n=== source-select OVR residual thr ===")
    rows = []
    for thr in list(np.round(np.arange(0.3, 0.95, 0.05), 2)) + [1.01]:
        p = oof_soft.argmax(1).copy()
        if thr <= 1.0:
            lift = (p == A) & (max_ovr_s >= thr)
            if lift.any():
                stack_s = np.stack([oof_ovr[c] for c in C], axis=1)
                p[lift] = np.array(C)[stack_s[lift].argmax(1)]
        mm = metrics_from_y_pred(ys, p, class_names=NAMES)
        rows.append((mm["macro_f1_4class"], mm["binary_macro_f1"], thr))
    rows.sort(reverse=True)
    for r in rows[:6]:
        print(f"  src macro={r[0]:.4f} bin={r[1]:.4f} thr={r[2]}")
    for _, _, thr in rows[:3]:
        p = p_meta.argmax(1).copy()
        if thr <= 1.0:
            lift = (p == A) & (max_ovr_t >= thr)
            stack = np.stack([t_ovr[c] for c in C], axis=1)
            if lift.any():
                p[lift] = np.array(C)[stack[lift].argmax(1)]
        report(f"src-sel OVR thr={thr}", y, inv, p)


if __name__ == "__main__":
    main()
