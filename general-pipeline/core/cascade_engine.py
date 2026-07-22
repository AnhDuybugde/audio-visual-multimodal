"""Execute declarative FusionSpec (class-named interactions, no magic indices)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .fusion_spec import CascadeStep, DetectorSpec, FitConfig, FusionSpec, SpecError


def fit_binary_detector(x: np.ndarray, y_bin: np.ndarray, fit: FitConfig):
    if fit.model != "logistic_regression":
        raise SpecError(f"Unsupported detector model {fit.model}")
    steps = []
    if fit.scale:
        steps.append(StandardScaler())
    steps.append(
        LogisticRegression(
            C=fit.C,
            max_iter=fit.max_iter,
            class_weight=fit.class_weight,
            random_state=fit.random_state,
        )
    )
    m = make_pipeline(*steps)
    m.fit(x, y_bin)
    return m


def positive_proba(model, x: np.ndarray) -> np.ndarray:
    p = model.predict_proba(x)
    cl = list(model.classes_)
    return p[:, cl.index(1)] if 1 in cl else p[:, -1]


def hstack_features(
    load_mod,
    names: tuple[str, ...] | list[str],
    split: str,
) -> np.ndarray:
    parts = [load_mod(n, split) for n in names]
    return np.hstack(parts).astype(np.float32)


@dataclass
class CascadeRuntimeFlags:
    """Ablation toggles by *step id* / material — not tree class names."""

    use_base: bool = True
    # step_id -> enabled; if empty, use each step.enabled from spec
    step_enabled: dict[str, bool] = field(default_factory=dict)
    use_material: bool = True

    def is_step_on(self, step_id: str, default: bool = True) -> bool:
        if step_id in self.step_enabled:
            return self.step_enabled[step_id]
        return default


def apply_fusion_program(
    pred_base: np.ndarray,
    soft: np.ndarray,
    scores: dict[str, np.ndarray],
    spec: FusionSpec,
    *,
    flags: CascadeRuntimeFlags | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run base → cascade steps → material under flags.

    Returns final pred, snapshots, and a log of applied interactions.
    """
    flags = flags or CascadeRuntimeFlags()
    log: list[dict[str, Any]] = []

    if not flags.use_base:
        # neutral start: first class name as background (schema order[0])
        pred = np.zeros_like(pred_base)
        log.append(
            {
                "op": "init_without_base",
                "meaning": f"start as class[{spec.classes.names[0]}]=id0 (schema first class)",
            }
        )
    else:
        pred = pred_base.copy()
        log.append({"op": "init_from_base", "meaning": spec.base_decode.meaning})

    snaps: dict[str, np.ndarray] = {"after_base": pred.copy()}

    for step in spec.cascade_steps:
        on = flags.is_step_on(step.id, step.enabled)
        if not on:
            snaps[f"after_{step.id}"] = pred.copy()
            log.append(
                {
                    "op": "skip_step",
                    "step_id": step.id,
                    "meaning": step.meaning,
                    "reason": "disabled_by_flag_or_spec",
                }
            )
            continue
        before = pred.copy()
        forced = CascadeStep(
            id=step.id,
            meaning=step.meaning,
            when_pred_in=step.when_pred_in,
            gates=step.gates,
            step_type=step.step_type,
            set_pred_to=step.set_pred_to,
            assign_group=step.assign_group,
            logit_bias=step.logit_bias,
            temperature=step.temperature,
            soft_eps=step.soft_eps,
            enabled=True,
        )
        pred = forced.apply(pred, scores, spec.classes, soft=soft)
        n_flip = int(np.sum(before != pred))
        snaps[f"after_{step.id}"] = pred.copy()
        log.append(
            {
                "op": "cascade_step",
                "step_id": step.id,
                "step_type": step.step_type,
                "meaning": step.meaning,
                "when_pred_in": list(step.when_pred_in),
                "set_pred_to": step.set_pred_to,
                "assign_group": list(step.assign_group),
                "n_flipped": n_flip,
            }
        )

    if spec.material and flags.use_material and spec.material.enabled:
        before = pred.copy()
        pred = spec.material.apply(pred, soft, spec.classes)
        n_flip = int(np.sum(before != pred))
        snaps["after_material"] = pred.copy()
        log.append(
            {
                "op": "material_decode",
                "meaning": spec.material.meaning,
                "apply_when_pred_in": list(spec.material.apply_when_pred_in),
                "protect_classes": list(spec.material.protect_classes),
                "logit_bias": spec.material.logit_bias,
                "n_flipped": n_flip,
            }
        )
    else:
        snaps["after_material"] = pred.copy()
        log.append({"op": "skip_material", "reason": "disabled"})

    return pred, snaps, log


def flags_from_ablation_variant(
    variant: dict[str, Any],
    spec: FusionSpec,
) -> CascadeRuntimeFlags:
    """Map ablation JSON to runtime flags.

    Supports:
      - use_base / use_material booleans
      - use_<step_id> or disable_steps: ["amb_lift"]
      - legacy: use_amb_lift, use_secondary
    """
    step_enabled: dict[str, bool] = {}
    # default from spec
    for s in spec.cascade_steps:
        step_enabled[s.id] = s.enabled

    # legacy aliases
    legacy_map = {
        "use_amb_lift": "amb_lift",
        "use_secondary": "secondary",
    }
    for key, step_id in legacy_map.items():
        if key in variant and step_id in step_enabled:
            step_enabled[step_id] = bool(variant[key])

    for s in spec.cascade_steps:
        k = f"use_{s.id}"
        if k in variant:
            step_enabled[s.id] = bool(variant[k])

    if "disable_steps" in variant:
        for sid in variant["disable_steps"]:
            step_enabled[str(sid)] = False
    if "enable_steps_only" in variant:
        only = set(variant["enable_steps_only"])
        for sid in step_enabled:
            step_enabled[sid] = sid in only

    return CascadeRuntimeFlags(
        use_base=bool(variant.get("use_base", True)),
        step_enabled=step_enabled,
        use_material=bool(variant.get("use_material", True)),
    )
