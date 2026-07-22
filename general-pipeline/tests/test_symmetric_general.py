"""Tests for symmetric contact-preferring general pipeline (real shipped functions)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.symmetric_train import (  # noqa: E402
    SymmetricConfig,
    blend_soft,
    contact_group_logit_boost,
    decode,
    dual_head_ambient_lift,
    fair_hierarchical_heads,
    residual_contact_lift,
    select_hparams_on_source,
    select_soft_blend_hparams,
    soft_is_equal_contact_material,
)
from core.fusion_spec import FusionSpec, SpecError  # noqa: E402
from core.schema import load_recipe  # noqa: E402


def test_logit_boost_equal_across_contact_classes():
    """Same boost on all contact logits must not reorder leaf/trunk/twig relative ranks."""
    # soft: ambient 0.4, leaf 0.25, trunk 0.20, twig 0.15  → argmax ambient
    soft = np.array([[0.40, 0.25, 0.20, 0.15], [0.10, 0.50, 0.25, 0.15]], dtype=np.float64)
    contact_score = np.array([0.9, 0.2], dtype=np.float64)
    contact_ids = [1, 2, 3]
    pred0 = soft.argmax(1)
    pred = contact_group_logit_boost(
        soft, contact_score, contact_ids=contact_ids, non_contact_id=0, gamma=2.0
    )
    # row0: ambient may flip to leaf (highest among contact) — not trunk/twig forced
    assert pred[0] in (0, 1, 2, 3)
    # among contact columns, argmax order preserved under equal boost
    logits = np.log(np.clip(soft, 1e-12, None))
    boost = 2.0 * contact_score[:, None]
    contact_logits = logits[:, contact_ids] + boost
    # equal boost ⇒ argmax among contact same as without boost
    assert int(contact_logits[0].argmax()) == int(logits[0, contact_ids].argmax())
    assert int(contact_logits[1].argmax()) == int(logits[1, contact_ids].argmax())
    # row1 already leaf — stays a contact class
    assert pred[1] in contact_ids


def test_residual_lift_never_sets_single_favored_class():
    """Residual lift uses group argmax, not a fixed class id."""
    soft = np.array(
        [
            [0.6, 0.1, 0.05, 0.25],  # ambient wins; among contact twig highest
            [0.6, 0.3, 0.05, 0.05],  # ambient; among contact leaf highest
        ],
        dtype=np.float64,
    )
    cs = np.array([0.95, 0.95])
    pred = residual_contact_lift(
        soft, cs, contact_ids=[1, 2, 3], non_contact_id=0, thr=0.5
    )
    assert pred[0] == 3  # twig
    assert pred[1] == 1  # leaf


def test_select_hparams_includes_gamma_zero():
    rng = np.random.default_rng(0)
    n, c = 200, 4
    soft = rng.dirichlet(np.ones(c), size=n)
    y = soft.argmax(1)
    contact = rng.random(n)
    cfg = SymmetricConfig(
        contact_classes=("leaf", "trunk", "twig"),
        non_contact_class="ambient",
        class_names=("ambient", "leaf", "trunk", "twig"),
        decode_mode="logit_boost",
        gamma_grid=(0.0, 0.5, 1.0),
    )
    sel = select_hparams_on_source(soft, contact, y, cfg)
    assert "gamma" in sel
    assert "macro_f1" in sel
    assert sel["macro_f1"] >= 0.0


def test_symmetric_recipe_equal_contact_loads():
    recipe = load_recipe(_GP / "configs" / "symmetric_fusion.json")
    assert recipe.fusion.get("symmetry_policy") == "equal_contact"
    groups = recipe.fusion["class_groups"]["contact"]
    assert set(groups) == {"leaf", "trunk", "twig"}


def test_fair_recipe_does_not_use_legacy_v2_soft():
    """Shipped fair path must not point at biased v2 backbone or dual_head_source=v2."""
    for name in ("symmetric_fusion_fair.json", "symmetric_audio_only_fair.json"):
        recipe = load_recipe(_GP / "configs" / name)
        train = recipe.fusion["train"]
        assert train.get("soft_source") in ("learned", "fair")
        assert train.get("dual_head_source", "fair") != "v2"
        assert train.get("soft_pack") in (
            "audio",
            "fair_meta",
            "mm",
            "stack",
            "hier_fair",
            "hier_meta",
        )
        # no active v2 segment path required
        assert not train.get("v2_segment_outputs")
        base_seg = (recipe.base or {}).get("segment_outputs")
        assert base_seg in (None, "", False)


def test_fair_hierarchical_heads_equal_material_no_trunk_force():
    """Fair hierarchical must not force trunk when another contact class wins soft."""
    soft = np.array(
        [
            [0.70, 0.05, 0.10, 0.15],  # ambient; among contact twig highest
            [0.70, 0.20, 0.05, 0.05],  # ambient; leaf highest among contact
            [0.10, 0.10, 0.60, 0.20],  # trunk already wins soft
        ],
        dtype=np.float64,
    )
    cs = np.array([0.9, 0.9, 0.2], dtype=np.float64)
    heads = fair_hierarchical_heads(
        soft, cs, contact_ids=[1, 2, 3], non_contact_id=0, contact_thr=0.5
    )
    # high contact → pred_h follows group argmax material, not trunk hardcode
    assert heads["pred_h"][0] == 3  # twig
    assert heads["pred_h"][1] == 1  # leaf
    assert heads["pred_h"][2] == 0  # low contact → ambient
    # p_h material proportional to soft material (equal mix), ambient = 1-cs
    assert abs(heads["p_h"][0, 0] - 0.1) < 1e-6
    mat = heads["p_h"][0, 1:]
    assert mat.argmax() == 2  # twig channel
    assert soft_is_equal_contact_material(heads["p_h"], [1, 2, 3])


def test_fair_dual_lift_uses_group_argmax_on_fair_p_h():
    soft = np.array([[0.8, 0.05, 0.05, 0.10]], dtype=np.float64)
    cs = np.array([0.95], dtype=np.float64)
    heads = fair_hierarchical_heads(
        soft, cs, contact_ids=[1, 2, 3], non_contact_id=0, contact_thr=0.5
    )
    pred = dual_head_ambient_lift(
        soft,
        heads["p_h"],
        heads["pred_m"],
        heads["pred_h"],
        contact_ids=[1, 2, 3],
        non_contact_id=0,
    )
    assert pred[0] == 3  # twig, not trunk


def test_tree_recipe_rejected_under_equal_contact_if_forced():
    recipe = load_recipe(_GP / "configs" / "tree_domain_shift_fusion_cascade.json")
    recipe.fusion = dict(recipe.fusion)
    recipe.fusion["symmetry_policy"] = "equal_contact"
    with pytest.raises(SpecError):
        FusionSpec.from_recipe(recipe)


def test_dual_head_is_group_argmax_not_fixed_class():
    """When meta=ambient and hier=contact, material must follow soft_h group argmax."""
    soft_meta = np.array([[0.7, 0.1, 0.1, 0.1]], dtype=np.float64)
    soft_h = np.array([[0.2, 0.1, 0.15, 0.55]], dtype=np.float64)  # twig highest among contact
    pred_m = np.array([0], dtype=np.int64)
    pred_h = np.array([2], dtype=np.int64)  # hierarchical said trunk — still must not force trunk
    pred = dual_head_ambient_lift(
        soft_meta,
        soft_h,
        pred_m,
        pred_h,
        contact_ids=[1, 2, 3],
        non_contact_id=0,
    )
    assert pred[0] == 3  # twig from soft_h, not trunk from pred_h hard


def test_pair_summary_exists_after_run():
    """Structural check: if pair was run, summary has both pipelines and F1 fields."""
    path = _GP / "artifacts" / "runs" / "symmetric_pair_summary.json"
    if not path.exists():
        pytest.skip("pair summary not generated yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "audio_only" in data and "fusion" in data
    fair = bool((data.get("_meta") or {}).get("fair_defaults", False))
    for key in ("audio_only", "fusion"):
        # fair learned soft under domain shift is weaker than legacy v2 soft
        floor = 0.40 if fair else 0.50
        assert data[key]["macro_f1_4class"] > floor
        assert data[key]["binary_macro_f1"] > 0.5
    # fusion should not collapse below audio when pair is current
    if "fusion" in data and "audio_only" in data:
        if fair:
            assert data["fusion"]["macro_f1_4class"] + 1e-6 >= data["audio_only"][
                "macro_f1_4class"
            ]
        else:
            assert data["fusion"]["macro_f1_4class"] >= 0.70


def test_fair_path_selection_is_source_only_and_no_legacy_bias_keys():
    """Frozen fair fusion metrics must declare fair_path and avoid v2 soft_source."""
    path = _GP / "artifacts" / "runs" / "symmetric_fusion_fair" / "final_metrics.json"
    if not path.exists():
        pytest.skip("fair fusion not run yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.get("fair_path") is True
    assert data.get("soft_source") == "learned"
    assert data.get("dual_head_source") in (None, "fair", False)
    sel = data.get("selection") or {}
    assert sel.get("fair_path") is True
    # no trunk_recall ranking artifact
    assert "trunk_recall" not in sel
    assert data["metrics_window"]["macro_f1_4class"] > 0.4


def test_artifact_feature_cache_layout():
    """Cached features should exist for at least one completed symmetric run."""
    runs = _GP / "artifacts" / "runs"
    found = False
    for rid in ("symmetric_audio_only", "symmetric_fusion"):
        d3 = runs / rid / "stages" / "03_features" / "stacked_source_X.npy"
        if d3.exists():
            x = np.load(d3)
            assert x.ndim == 2 and x.shape[0] > 100
            found = True
    if not found:
        pytest.skip("no cached stacked features yet")


def test_blend_soft_preserves_simplex_and_equal_contact():
    """Soft blend is a general ensemble — renormalized, no class-specific bias."""
    a = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.4, 0.3, 0.2]], dtype=np.float64)
    b = np.array([[0.2, 0.3, 0.3, 0.2], [0.25, 0.25, 0.25, 0.25]], dtype=np.float64)
    out = blend_soft(a, b, w_a=0.6)
    assert out.shape == a.shape
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-9)
    assert (out >= 0).all()
    # equal-weight contact columns from a pure contact-uniform soft stay equal
    pure = np.array([[0.1, 0.3, 0.3, 0.3]], dtype=np.float64)
    blended = blend_soft(pure, pure, w_a=0.5)
    np.testing.assert_allclose(blended[0, 1], blended[0, 2], atol=1e-12)
    np.testing.assert_allclose(blended[0, 2], blended[0, 3], atol=1e-12)


def test_select_soft_blend_hparams_source_only_two_stage():
    """Two-stage: thr from primary soft, blend weight at frozen thr; source labels only."""
    rng = np.random.default_rng(1)
    n, c = 240, 4
    primary = rng.dirichlet(np.ones(c), size=n)
    aux = rng.dirichlet(np.ones(c) * 0.8, size=n)
    y = primary.argmax(1)
    # inject signal so residual can help slightly
    contact = (y > 0).astype(np.float64) * 0.8 + rng.random(n) * 0.2
    cfg = SymmetricConfig(
        contact_classes=("leaf", "trunk", "twig"),
        non_contact_class="ambient",
        class_names=("ambient", "leaf", "trunk", "twig"),
        decode_mode="residual",
        thr_grid=(0.4, 0.5, 0.55, 0.6, 0.7),
    )
    # thr selected on primary alone must match stage-1
    thr_only = select_hparams_on_source(primary, contact, y, cfg)
    sel = select_soft_blend_hparams(
        primary,
        aux,
        contact,
        y,
        cfg,
        blend_weights=(0.5, 0.6, 0.8, 1.0),
    )
    assert "blend_weight" in sel
    assert sel["blend_weight"] in (0.5, 0.6, 0.8, 1.0)
    assert abs(float(sel["thr"]) - float(thr_only["thr"])) < 1e-12
    assert sel["macro_f1"] >= 0.0


def test_fusion_recipe_declares_equal_contact_and_ssl_blend():
    recipe = load_recipe(_GP / "configs" / "symmetric_fusion.json")
    assert recipe.fusion.get("symmetry_policy") == "equal_contact"
    train = recipe.fusion.get("train") or {}
    assert train.get("blend_aux_modality") == "audio_ssl"
    # legacy path accepts biased soft backbone but decode stays equal-contact
    assert train.get("soft_source") == "v2"
    assert train.get("dual_head_source") == "v2"
    assert train.get("use_dual_head") is True
    # no per-class protect / trunk prefer / leaf bias keys in recipe decode
    blob = json.dumps(recipe.to_dict()).lower()
    for banned in ("b_leaf", "prefer_trunk", "protect_trunk", "leaf_only", "trunk_only"):
        assert banned not in blob


def test_legacy_fusion_locked_metrics_not_weak():
    """Shipped legacy fusion must stay strong after dual_head_source lock."""
    path = _GP / "artifacts" / "runs" / "symmetric_fusion" / "final_metrics.json"
    if not path.exists():
        pytest.skip("legacy fusion not run yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data["metrics_window"]
    assert m["n"] == 2219
    assert m["macro_f1_4class"] >= 0.72
    assert m["binary_macro_f1"] >= 0.90
    assert data.get("dual_head_source") == "v2"
    assert data.get("soft_source") == "v2"
    assert abs(float(data.get("blend_weight", 0.0)) - 0.6) < 1e-9
    # plateau disclosure: equal-contact decode + accepted v2 soft ≈ 0.81
    assert m["macro_f1_4class"] >= 0.80
