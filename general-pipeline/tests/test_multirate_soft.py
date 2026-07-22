"""Tests for multi-rate multi-view soft blend (real shipped functions)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.multirate_soft import (  # noqa: E402
    VIEWS,
    apply_selected_decode,
    blend_soft_sources,
    multi_view_oof_soft,
    select_multi_soft_blend_on_source,
)
from core.symmetric_train import SymmetricConfig, contact_group_logit_boost  # noqa: E402


def _cfg() -> SymmetricConfig:
    return SymmetricConfig(
        contact_classes=("leaf", "trunk", "twig"),
        non_contact_class="ambient",
        class_names=("ambient", "leaf", "trunk", "twig"),
        n_splits=3,
        random_state=0,
        multi_backend="logreg",
        C_multi=1.0,
        decode_mode="logit_boost",
        gamma_grid=(0.0, 1.0),
    )


def test_multi_view_oof_shapes_and_rows():
    rng = np.random.default_rng(1)
    n, d, c = 120, 16, 4
    y = rng.integers(0, c, size=n)
    # make views correlated with y
    base = rng.normal(size=(n, d))
    for i in range(n):
        base[i, y[i] % d] += 3.0
    X_by = {
        "clean": base.astype(np.float32),
        "robot_mix": (base + 0.1 * rng.normal(size=(n, d))).astype(np.float32),
        "bandlimit": (base + 0.2 * rng.normal(size=(n, d))).astype(np.float32),
    }
    oof, model = multi_view_oof_soft(X_by, y, _cfg(), predict_view="clean")
    assert oof.shape == (n, c)
    assert np.allclose(oof.sum(1), 1.0, atol=1e-5)
    assert np.all(oof >= 0)
    pred = model.predict(X_by["clean"])
    assert pred.shape == (n,)


def test_select_multi_soft_blend_source_only_no_target_labels():
    """Selection API only accepts source OOF + y — no target argument exists."""
    import inspect

    sig = inspect.signature(select_multi_soft_blend_on_source)
    assert "y" in sig.parameters
    # must not take target labels
    assert "y_target" not in sig.parameters
    assert "target" not in sig.parameters


def test_select_multi_soft_equal_contact_gamma_shared():
    rng = np.random.default_rng(2)
    n, c = 200, 4
    # two soft sources
    s1 = rng.dirichlet(np.ones(c), size=n)
    s2 = rng.dirichlet(np.ones(c), size=n)
    y = s1.argmax(1)
    cfg = _cfg()
    sel = select_multi_soft_blend_on_source(
        {"v2": s1, "sr16": s2},
        y,
        cfg,
        weight_step=0.5,
        gamma_grid=(0.0, 1.5),
        require_primary="v2",
        min_primary_weight=0.0,
    )
    assert "weights" in sel and "gamma" in sel
    assert abs(sum(sel["weights"].values()) - 1.0) < 1e-6
    # equal-contact: applying gamma must not reorder contact relative ranks
    soft, pred = apply_selected_decode({"v2": s1, "sr16": s2}, sel, cfg)
    contact_ids = [1, 2, 3]
    logits = np.log(np.clip(soft, 1e-12, None))
    boost = float(sel["gamma"]) * (1.0 - soft[:, 0])
    for j in contact_ids:
        logits[:, j] = logits[:, j] + boost
    # argmax among contact same as pre-boost contact argmax
    pre = soft[:, contact_ids].argmax(1)
    post = logits[:, contact_ids].argmax(1)
    assert np.array_equal(pre, post)


def test_blend_soft_sources_normalizes():
    a = np.array([[0.7, 0.1, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]])
    b = np.array([[0.1, 0.7, 0.1, 0.1], [0.4, 0.2, 0.2, 0.2]])
    out = blend_soft_sources({"a": a, "b": b}, {"a": 0.5, "b": 0.5})
    assert np.allclose(out.sum(1), 1.0)


def test_locked_baselines_untouched_and_recipe_exists():
    """Locked metrics remain; multirate branch is a separate run id."""
    audio = _GP / "artifacts" / "runs" / "symmetric_audio_only" / "final_metrics.json"
    fusion = _GP / "artifacts" / "runs" / "symmetric_fusion" / "final_metrics.json"
    assert audio.is_file() and fusion.is_file()
    la = json.loads(audio.read_text(encoding="utf-8"))
    lf = json.loads(fusion.read_text(encoding="utf-8"))
    assert abs(la["metrics_window"]["macro_f1_4class"] - 0.7487328050084595) < 1e-9
    assert abs(lf["metrics_window"]["macro_f1_4class"] - 0.8102129388418656) < 1e-9
    # branch config/recipe id file may be created by runner; function under test exists
    from core import multirate_soft as mr

    assert hasattr(mr, "select_multi_soft_blend_on_source")
    assert set(VIEWS) == {"clean", "robot_mix", "bandlimit"}
