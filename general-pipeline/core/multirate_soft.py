"""Multi-rate × multi-view soft sources + source-only blend (equal-contact safe).

Design
------
- Each sample-rate stream uses views clean / robot_mix / bandlimit.
- Multi-view training stacks the three source views as extra rows (legacy stress style).
- Target always uses the real (clean) recording — no robot_mix/bandlimit on target.
- Soft sources are blended with weights selected on **source OOF only**.
- Contact classes stay exchangeable: blend is a single weight per source, not per class.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .metrics import metrics_from_y_pred
from .symmetric_train import (
    SymmetricConfig,
    class_ids,
    contact_group_logit_boost,
    fit_multiclass,
    multiclass_proba,
)


VIEWS = ("clean", "robot_mix", "bandlimit")


def multi_view_oof_soft(
    X_by_view: dict[str, np.ndarray],
    y: np.ndarray,
    cfg: SymmetricConfig,
    *,
    predict_view: str = "clean",
) -> tuple[np.ndarray, Any]:
    """OOF multiclass soft with multi-view row stacking on train folds.

    Parameters
    ----------
    X_by_view : dict view -> (N, D) aligned rows
    y : (N,) labels
    predict_view : view used for OOF validation rows and returned full model predict
    """
    if predict_view not in X_by_view:
        raise KeyError(f"predict_view={predict_view} missing from {list(X_by_view)}")
    n = len(y)
    n_classes = len(cfg.class_names)
    for v, X in X_by_view.items():
        if X.shape[0] != n:
            raise ValueError(f"view {v} rows {X.shape[0]} != n={n}")
    oof = np.zeros((n, n_classes), dtype=np.float64)
    skf = StratifiedKFold(
        n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state
    )
    for tr, va in skf.split(X_by_view[predict_view], y):
        parts_x = [X_by_view[v][tr] for v in VIEWS if v in X_by_view]
        parts_y = [y[tr] for v in VIEWS if v in X_by_view]
        X_tr = np.vstack(parts_x)
        y_tr = np.concatenate(parts_y)
        model = fit_multiclass(X_tr, y_tr, cfg)
        oof[va] = multiclass_proba(model, X_by_view[predict_view][va], n_classes)

    # full model on all multi-view rows
    parts_x = [X_by_view[v] for v in VIEWS if v in X_by_view]
    parts_y = [y for v in VIEWS if v in X_by_view]
    full = fit_multiclass(np.vstack(parts_x), np.concatenate(parts_y), cfg)
    return oof, full


def blend_soft_sources(
    sources: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Convex combination of soft matrices (weights need not already sum to 1)."""
    names = list(sources.keys())
    if not names:
        raise ValueError("no soft sources")
    w = np.array([float(weights.get(n, 0.0)) for n in names], dtype=np.float64)
    if float(w.sum()) <= 1e-12:
        w = np.ones(len(names), dtype=np.float64) / len(names)
    else:
        w = w / w.sum()
    out = np.zeros_like(next(iter(sources.values())), dtype=np.float64)
    for wi, n in zip(w, names):
        if wi <= 0:
            continue
        out = out + wi * sources[n].astype(np.float64)
    out = out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def _simplex_weight_grid(
    source_names: Sequence[str],
    step: float = 0.1,
) -> list[dict[str, float]]:
    """Enumerate non-negative weights summing to 1 (coarse grid)."""
    names = list(source_names)
    k = len(names)
    if k == 0:
        return []
    if k == 1:
        return [{names[0]: 1.0}]
    # recursive coarse grid
    out: list[dict[str, float]] = []
    n_steps = int(round(1.0 / step))

    def rec(i: int, remaining: int, acc: list[int]) -> None:
        if i == k - 1:
            acc2 = acc + [remaining]
            out.append({names[j]: acc2[j] * step for j in range(k)})
            return
        for v in range(remaining + 1):
            rec(i + 1, remaining - v, acc + [v])

    rec(0, n_steps, [])
    return out


def select_multi_soft_blend_on_source(
    soft_sources_oof: dict[str, np.ndarray],
    y: np.ndarray,
    cfg: SymmetricConfig,
    *,
    weight_step: float = 0.1,
    gamma_grid: Sequence[float] | None = None,
    require_primary: str | None = None,
    min_primary_weight: float = 0.0,
) -> dict[str, Any]:
    """Source-only selection of multi-source soft weights + equal-contact gamma.

    Protocol invariants:
    - never looks at target labels
    - logit boost gamma is shared across all contact classes
    """
    names = list(soft_sources_oof.keys())
    if not names:
        raise ValueError("soft_sources_oof empty")
    n = len(y)
    for nme, s in soft_sources_oof.items():
        if s.shape[0] != n:
            raise ValueError(f"{nme} OOF rows {s.shape[0]} != {n}")
        if s.shape[1] != len(cfg.class_names):
            raise ValueError(f"{nme} soft dim {s.shape[1]}")

    contact_ids = class_ids(cfg.contact_classes, cfg.class_names)
    non_id = class_ids([cfg.non_contact_class], cfg.class_names)[0]
    gammas = list(gamma_grid) if gamma_grid is not None else list(cfg.gamma_grid)
    weight_cfgs = _simplex_weight_grid(names, step=weight_step)
    if require_primary is not None and require_primary in names:
        weight_cfgs = [
            w
            for w in weight_cfgs
            if float(w.get(require_primary, 0.0)) + 1e-12 >= float(min_primary_weight)
        ]

    best: dict[str, Any] | None = None
    for wcfg in weight_cfgs:
        soft = blend_soft_sources(soft_sources_oof, wcfg)
        contact_score = 1.0 - soft[:, non_id]
        for gamma in gammas:
            pred = contact_group_logit_boost(
                soft,
                contact_score,
                contact_ids=contact_ids,
                non_contact_id=non_id,
                gamma=float(gamma),
            )
            m = metrics_from_y_pred(y, pred, class_names=cfg.class_names)
            f1 = float(m["macro_f1_4class"])
            bin_f1 = float(m["binary_macro_f1"])
            if best is None:
                better = True
            else:
                better = f1 > best["macro_f1"] + 1e-6
                tie = abs(f1 - best["macro_f1"]) <= 1e-6
                better_bin = bin_f1 > best["binary_macro_f1"] + 1e-6
                better = better or (tie and better_bin)
            if better:
                best = {
                    "weights": {k: float(v) for k, v in wcfg.items()},
                    "gamma": float(gamma),
                    "macro_f1": f1,
                    "binary_macro_f1": bin_f1,
                    "metrics": m,
                    "source_names": names,
                }
    assert best is not None
    return best


def apply_selected_decode(
    soft_sources: dict[str, np.ndarray],
    selection: dict[str, Any],
    cfg: SymmetricConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply selected weights + gamma; return (soft_blended, pred)."""
    soft = blend_soft_sources(soft_sources, selection["weights"])
    contact_ids = class_ids(cfg.contact_classes, cfg.class_names)
    non_id = class_ids([cfg.non_contact_class], cfg.class_names)[0]
    contact_score = 1.0 - soft[:, non_id]
    pred = contact_group_logit_boost(
        soft,
        contact_score,
        contact_ids=contact_ids,
        non_contact_id=non_id,
        gamma=float(selection["gamma"]),
    )
    return soft, pred
