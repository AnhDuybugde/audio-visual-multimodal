"""Declarative class-interaction fusion spec.

Design rules
------------
1. Never hard-code class indices in cascade logic — resolve names via schema.
2. Every numeric threshold / bias lives in the recipe with a human `meaning`.
3. Locked fine-tuned values are allowed; they must still be *named* parameters,
   not magic literals buried in Python.
4. Class interactions are explicit steps: when_pred_in → set_pred_to under gates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .schema import DatasetSchema, Recipe


class SpecError(ValueError):
    pass


@dataclass(frozen=True)
class ClassIndex:
    names: tuple[str, ...]

    @classmethod
    def from_schema(cls, schema: DatasetSchema) -> "ClassIndex":
        return cls(tuple(n.lower() for n in schema.class_names))

    def id(self, name: str) -> int:
        key = name.lower()
        try:
            return self.names.index(key)
        except ValueError as e:
            raise SpecError(
                f"Unknown class {name!r}. Known: {list(self.names)}"
            ) from e

    def ids(self, names: list[str] | tuple[str, ...]) -> list[int]:
        return [self.id(n) for n in names]

    def name(self, i: int) -> str:
        return self.names[i]

    def n(self) -> int:
        return len(self.names)


@dataclass(frozen=True)
class FitConfig:
    """How a binary detector is fit (all knobs explicit + meaningful)."""

    model: str = "logistic_regression"
    C: float = 0.05
    C_meaning: str = "inverse L2 strength for residual head"
    class_weight: str | None = "balanced"
    max_iter: int = 2000
    random_state: int = 42
    scale: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "FitConfig":
        d = d or {}
        return cls(
            model=d.get("model", "logistic_regression"),
            C=float(d.get("C", 0.05)),
            C_meaning=d.get("C_meaning", "inverse L2 strength for residual head"),
            class_weight=d.get("class_weight", "balanced"),
            max_iter=int(d.get("max_iter", 2000)),
            random_state=int(d.get("random_state", 42)),
            scale=bool(d.get("scale", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "C": self.C,
            "C_meaning": self.C_meaning,
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "scale": self.scale,
        }


@dataclass(frozen=True)
class DetectorSpec:
    """Binary residual head over a named positive set of classes."""

    id: str
    meaning: str
    # positive label construction
    positive_classes: tuple[str, ...]
    feature_pack_source: tuple[str, ...]
    feature_pack_target: tuple[str, ...]
    fit: FitConfig
    # optional: which ablation flag / group this detector belongs to
    group: str = "default"

    @classmethod
    def from_dict(cls, det_id: str, d: dict[str, Any]) -> "DetectorSpec":
        pos = d.get("positive_classes")
        if not pos:
            # convenience: single positive_class
            if "positive_class" in d:
                pos = [d["positive_class"]]
            else:
                raise SpecError(f"detector {det_id}: need positive_classes or positive_class")
        pack = d.get("feature_pack", {})
        src = pack.get("source") or d.get("feature_pack_source")
        tgt = pack.get("target") or d.get("feature_pack_target") or src
        if not src or not tgt:
            raise SpecError(f"detector {det_id}: feature_pack.source/target required")
        return cls(
            id=det_id,
            meaning=d.get("meaning", det_id),
            positive_classes=tuple(str(x).lower() for x in pos),
            feature_pack_source=tuple(src),
            feature_pack_target=tuple(tgt),
            fit=FitConfig.from_dict(d.get("fit")),
            group=d.get("group", "default"),
        )

    def positive_mask(self, y: np.ndarray, classes: ClassIndex) -> np.ndarray:
        pos_ids = set(classes.ids(self.positive_classes))
        return np.isin(y, list(pos_ids)).astype(np.int64)


# --- Gates -----------------------------------------------------------------

GateOp = Literal[">=", ">", "<=", "<"]


@dataclass(frozen=True)
class ScoreGate:
    """score_id op threshold  (threshold is a locked fine-tuned number)."""

    score: str
    op: GateOp
    threshold: float
    threshold_meaning: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoreGate":
        return cls(
            score=d["score"],
            op=d.get("op", ">="),
            threshold=float(d["threshold"]),
            threshold_meaning=d.get("threshold_meaning", d.get("meaning", "")),
        )

    def eval(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        if self.score not in scores:
            raise SpecError(f"Gate references unknown score {self.score!r}")
        s = scores[self.score]
        thr = self.threshold
        if self.op == ">=":
            return s >= thr
        if self.op == ">":
            return s > thr
        if self.op == "<=":
            return s <= thr
        if self.op == "<":
            return s < thr
        raise SpecError(f"Unsupported op {self.op}")


@dataclass(frozen=True)
class MaxOfGate:
    """max(score_a, score_b, ...) op threshold — models OR-ish contact evidence."""

    scores: tuple[str, ...]
    op: GateOp
    threshold: float
    threshold_meaning: str = ""
    meaning: str = "max aggregation of residual scores"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MaxOfGate":
        return cls(
            scores=tuple(d["scores"]),
            op=d.get("op", ">="),
            threshold=float(d["threshold"]),
            threshold_meaning=d.get("threshold_meaning", ""),
            meaning=d.get("meaning", "max aggregation of residual scores"),
        )

    def eval(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        arrs = []
        for name in self.scores:
            if name not in scores:
                raise SpecError(f"MaxOfGate unknown score {name!r}")
            arrs.append(scores[name])
        s = np.maximum.reduce(arrs)
        thr = self.threshold
        if self.op == ">=":
            return s >= thr
        if self.op == ">":
            return s > thr
        if self.op == "<=":
            return s <= thr
        if self.op == "<":
            return s < thr
        raise SpecError(f"Unsupported op {self.op}")


def parse_gate(d: dict[str, Any]) -> ScoreGate | MaxOfGate:
    if "scores" in d and "score" not in d:
        return MaxOfGate.from_dict(d)
    if d.get("type") == "max_of":
        return MaxOfGate.from_dict(d)
    return ScoreGate.from_dict(d)


@dataclass(frozen=True)
class CascadeStep:
    """One class-interaction rule applied in order.

    step_type
    ---------
    set_to_class:
        when pred ∈ when_pred_in and gates → fixed set_pred_to
        (task-specific; can encode class favoritism — avoid in unbiased recipes)

    lift_to_group_argmax:
        when pred ∈ when_pred_in and gates → assign argmax soft over assign_group
        with optional *uniform* logit_bias (all equal = no favoritism)
    """

    id: str
    meaning: str
    when_pred_in: tuple[str, ...]
    gates: tuple[ScoreGate | MaxOfGate, ...]  # AND of all gates
    step_type: str = "set_to_class"
    set_pred_to: str | None = None
    assign_group: tuple[str, ...] = ()
    logit_bias: dict[str, float] = field(default_factory=dict)
    temperature: float = 1.0
    soft_eps: float = 1e-12
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CascadeStep":
        gates = tuple(parse_gate(g) for g in d.get("gates", []))
        step_type = d.get("type", d.get("step_type", "set_to_class"))
        set_to = d.get("set_pred_to")
        assign = d.get("assign_group") or d.get("assign_from_group") or []
        bias = {str(k).lower(): float(v) for k, v in d.get("logit_bias", {}).items()}
        return cls(
            id=d["id"],
            meaning=d.get("meaning", d["id"]),
            when_pred_in=tuple(str(x).lower() for x in d["when_pred_in"]),
            gates=gates,
            step_type=step_type,
            set_pred_to=str(set_to).lower() if set_to is not None else None,
            assign_group=tuple(str(x).lower() for x in assign),
            logit_bias=bias,
            temperature=float(d.get("temperature", 1.0)),
            soft_eps=float(d.get("soft_eps", 1e-12)),
            enabled=bool(d.get("enabled", True)),
        )

    def apply(
        self,
        pred: np.ndarray,
        scores: dict[str, np.ndarray],
        classes: ClassIndex,
        soft: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self.enabled:
            return pred
        out = pred.copy()
        when_ids = set(classes.ids(self.when_pred_in))
        mask = np.isin(out, list(when_ids))
        for g in self.gates:
            mask = mask & g.eval(scores)
        if not mask.any():
            return out

        if self.step_type == "set_to_class":
            if self.set_pred_to is None:
                raise SpecError(f"step {self.id}: set_to_class needs set_pred_to")
            out[mask] = classes.id(self.set_pred_to)
            return out

        if self.step_type == "lift_to_group_argmax":
            if soft is None:
                raise SpecError(f"step {self.id}: lift_to_group_argmax needs soft scores")
            if not self.assign_group:
                raise SpecError(f"step {self.id}: assign_group required")
            dec_ids = classes.ids(self.assign_group)
            p = soft[mask][:, dec_ids]
            T = self.temperature if self.temperature > 0 else 1.0
            logits = np.log(np.clip(p, self.soft_eps, None)) / T
            bias_vec = np.array(
                [self.logit_bias.get(c, 0.0) for c in self.assign_group],
                dtype=np.float64,
            )
            logits = logits + bias_vec
            chosen = np.array(dec_ids, dtype=np.int64)[logits.argmax(1)]
            out[mask] = chosen
            return out

        raise SpecError(f"step {self.id}: unknown step_type {self.step_type}")


@dataclass(frozen=True)
class MaterialDecode:
    """Logit bias among interacting material classes; protect some classes."""

    enabled: bool
    meaning: str
    apply_when_pred_in: tuple[str, ...]
    protect_classes: tuple[str, ...]
    decode_classes: tuple[str, ...]  # argmax domain (order matters for bias vector)
    logit_bias: dict[str, float]  # class_name -> bias
    logit_bias_meaning: dict[str, str]
    temperature: float = 1.0
    temperature_meaning: str = "softmax temperature on base soft (1 = identity log)"
    soft_eps: float = 1e-12
    soft_eps_meaning: str = "floor for log(soft) numerical stability"

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "MaterialDecode | None":
        if not d:
            return None
        bias = {str(k).lower(): float(v) for k, v in d.get("logit_bias", {}).items()}
        bias_m = {str(k).lower(): str(v) for k, v in d.get("logit_bias_meaning", {}).items()}
        decode = d.get("decode_classes") or list(bias.keys())
        return cls(
            enabled=bool(d.get("enabled", True)),
            meaning=d.get("meaning", "material logit bias among interacting classes"),
            apply_when_pred_in=tuple(str(x).lower() for x in d["apply_when_pred_in"]),
            protect_classes=tuple(str(x).lower() for x in d.get("protect_classes", [])),
            decode_classes=tuple(str(x).lower() for x in decode),
            logit_bias=bias,
            logit_bias_meaning=bias_m,
            temperature=float(d.get("temperature", 1.0)),
            temperature_meaning=d.get(
                "temperature_meaning",
                "softmax temperature on base soft (1 = identity log)",
            ),
            soft_eps=float(d.get("soft_eps", 1e-12)),
            soft_eps_meaning=d.get(
                "soft_eps_meaning", "floor for log(soft) numerical stability"
            ),
        )

    def apply(
        self,
        pred: np.ndarray,
        soft: np.ndarray,
        classes: ClassIndex,
    ) -> np.ndarray:
        if not self.enabled:
            return pred
        out = pred.copy()
        # protect: never rewrite these (also typically excluded from apply_when)
        protect = set(classes.ids(self.protect_classes))
        apply_ids = set(classes.ids(self.apply_when_pred_in))
        m = np.isin(out, list(apply_ids)) & ~np.isin(out, list(protect))
        if not m.any():
            return out

        dec_ids = classes.ids(self.decode_classes)
        # soft columns for decode classes
        p = soft[m][:, dec_ids]
        T = self.temperature if self.temperature > 0 else 1.0
        logits = np.log(np.clip(p, self.soft_eps, None)) / T
        bias_vec = np.array(
            [self.logit_bias.get(c, 0.0) for c in self.decode_classes],
            dtype=np.float64,
        )
        logits = logits + bias_vec
        chosen = np.array(dec_ids, dtype=np.int64)[logits.argmax(1)]
        out[m] = chosen
        return out


@dataclass(frozen=True)
class BaseDecode:
    """How multi-head base hard labels are combined (class-named)."""

    type: str  # prefer_class_from_head | use_head
    meaning: str
    preferred_class: str | None = None
    prefer_head: str = "pred_h"
    else_head: str = "pred_m"
    single_head: str = "pred_m"
    soft_key: str = "p_meta"

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "BaseDecode":
        d = d or {}
        return cls(
            type=d.get("type", "prefer_class_from_head"),
            meaning=d.get(
                "meaning",
                "Combine base heads using named class preference",
            ),
            preferred_class=(
                str(d["preferred_class"]).lower() if d.get("preferred_class") else None
            ),
            prefer_head=d.get("prefer_head", "pred_h"),
            else_head=d.get("else_head", "pred_m"),
            single_head=d.get("single_head", "pred_m"),
            soft_key=d.get("soft_key", "p_meta"),
        )

    def decode_hard(
        self,
        heads: dict[str, np.ndarray],
        classes: ClassIndex,
        soft: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.type == "use_head":
            return heads[self.single_head].astype(np.int64)
        if self.type == "argmax_soft":
            if soft is None:
                raise SpecError("argmax_soft base decode needs soft probability matrix")
            return soft.argmax(axis=1).astype(np.int64)
        if self.type == "prefer_class_from_head":
            if self.preferred_class is None:
                raise SpecError("prefer_class_from_head needs preferred_class")
            pref = classes.id(self.preferred_class)
            h = heads[self.prefer_head].astype(np.int64)
            e = heads[self.else_head].astype(np.int64)
            return np.where(h == pref, h, e).astype(np.int64)
        raise SpecError(f"Unknown base decode type {self.type}")


@dataclass
class FusionSpec:
    """Full declarative fusion program for one recipe."""

    locked: bool
    lock_note: str
    detectors: dict[str, DetectorSpec]
    base_decode: BaseDecode
    cascade_steps: list[CascadeStep]
    material: MaterialDecode | None
    classes: ClassIndex
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_recipe(cls, recipe: Recipe) -> "FusionSpec":
        fusion = recipe.fusion or {}
        classes = ClassIndex.from_schema(recipe.schema)

        # Prefer new declarative block; fall back to legacy tree flat hparams
        if "detectors" in fusion and "cascade_steps" in fusion:
            return cls._from_declarative(fusion, classes)
        return cls._from_legacy_tree(fusion, classes)

    @classmethod
    def _from_declarative(cls, fusion: dict[str, Any], classes: ClassIndex) -> "FusionSpec":
        dets = {
            k: DetectorSpec.from_dict(k, v) for k, v in fusion.get("detectors", {}).items()
        }
        steps = [CascadeStep.from_dict(s) for s in fusion.get("cascade_steps", [])]
        material = MaterialDecode.from_dict(fusion.get("material_decode"))
        base = BaseDecode.from_dict(fusion.get("base_decode"))
        # validate class names used
        for det in dets.values():
            classes.ids(det.positive_classes)
        for st in steps:
            classes.ids(st.when_pred_in)
            if st.step_type == "set_to_class":
                if st.set_pred_to is None:
                    raise SpecError(f"step {st.id}: missing set_pred_to")
                classes.id(st.set_pred_to)
            elif st.step_type == "lift_to_group_argmax":
                classes.ids(st.assign_group)
        if material:
            classes.ids(material.apply_when_pred_in)
            classes.ids(material.protect_classes)
            classes.ids(material.decode_classes)
        spec = cls(
            locked=bool(fusion.get("locked", True)),
            lock_note=fusion.get(
                "lock_note",
                "Numeric thresholds/biases assumed fine-tuned on source; locked for claim.",
            ),
            detectors=dets,
            base_decode=base,
            cascade_steps=steps,
            material=material,
            classes=classes,
            raw=fusion,
        )
        if fusion.get("symmetry_policy") == "equal_contact":
            spec.validate_equal_contact_symmetry()
        return spec

    @classmethod
    def _from_legacy_tree(cls, fusion: dict[str, Any], classes: ClassIndex) -> "FusionSpec":
        """Translate old flat tree recipe into declarative form (compat)."""
        hp = fusion.get("hparams", {})
        src = tuple(
            fusion.get(
                "amb_lift_source_modalities",
                ["view:robot_mix", "audio_ssl", "image"],
            )
        )
        tgt = tuple(
            fusion.get(
                "amb_lift_target_modalities",
                ["audio_handcrafted", "audio_ssl", "image"],
            )
        )
        img = fusion.get("image_modality", "image")
        dets = {
            "trunk_score_mm": DetectorSpec(
                id="trunk_score_mm",
                meaning="legacy: multimodal trunk-vs-rest",
                positive_classes=("trunk",),
                feature_pack_source=src,
                feature_pack_target=tgt,
                fit=FitConfig.from_dict({"C": fusion.get("C_ts", 0.05)}),
                group="amb_lift",
            ),
            "contact_score_mm": DetectorSpec(
                id="contact_score_mm",
                meaning="legacy: multimodal contact-vs-ambient",
                positive_classes=("leaf", "trunk", "twig"),
                feature_pack_source=src,
                feature_pack_target=tgt,
                fit=FitConfig.from_dict({"C": fusion.get("C_cs", 0.05)}),
                group="amb_lift",
            ),
            "contact_score_image": DetectorSpec(
                id="contact_score_image",
                meaning="legacy: image contact-vs-ambient",
                positive_classes=("leaf", "trunk", "twig"),
                feature_pack_source=(img,),
                feature_pack_target=(img,),
                fit=FitConfig.from_dict({"C": fusion.get("C_bin", 0.03)}),
                group="secondary",
            ),
            "trunk_score_image": DetectorSpec(
                id="trunk_score_image",
                meaning="legacy: image trunk-vs-rest",
                positive_classes=("trunk",),
                feature_pack_source=(img,),
                feature_pack_target=(img,),
                fit=FitConfig.from_dict({"C": fusion.get("C_tr", 0.1)}),
                group="secondary",
            ),
        }
        steps = [
            CascadeStep(
                id="amb_lift",
                meaning="legacy amb-lift ambient→trunk",
                when_pred_in=("ambient",),
                set_pred_to="trunk",
                gates=(
                    ScoreGate(
                        "trunk_score_mm",
                        ">=",
                        float(hp.get("ts_th", 0.5)),
                        "legacy ts_th",
                    ),
                    MaxOfGate(
                        scores=("contact_score_mm", "contact_score_image"),
                        op=">=",
                        threshold=float(hp.get("cs_th", 0.1)),
                        threshold_meaning="legacy cs_th on max(cs,bin)",
                    ),
                ),
            ),
            CascadeStep(
                id="secondary",
                meaning="legacy secondary ambient→trunk",
                when_pred_in=("ambient",),
                set_pred_to="trunk",
                gates=(
                    ScoreGate(
                        "trunk_score_image",
                        ">=",
                        float(hp.get("img_th", 0.625)),
                        "legacy img_th",
                    ),
                    ScoreGate(
                        "contact_score_image",
                        ">=",
                        float(hp.get("img_cs", 0.75)),
                        "legacy img_cs",
                    ),
                ),
            ),
        ]
        material = MaterialDecode(
            enabled=True,
            meaning="legacy leaf bias protect trunk",
            apply_when_pred_in=("leaf", "twig"),
            protect_classes=("trunk",),
            decode_classes=("leaf", "trunk", "twig"),
            logit_bias={
                "leaf": float(hp.get("b_leaf", -1.3)),
                "trunk": 0.0,
                "twig": 0.0,
            },
            logit_bias_meaning={
                "leaf": "legacy b_leaf",
                "trunk": "locked 0",
                "twig": "locked 0",
            },
        )
        return cls(
            locked=True,
            lock_note="legacy flat hparams expanded to declarative",
            detectors=dets,
            base_decode=BaseDecode(
                type="prefer_class_from_head",
                meaning="legacy hier_trunk_meta_else",
                preferred_class="trunk",
            ),
            cascade_steps=steps,
            material=material,
            classes=classes,
            raw=fusion,
        )

    def step_by_id(self) -> dict[str, CascadeStep]:
        return {s.id: s for s in self.cascade_steps}

    def contact_group(self) -> list[str]:
        g = (self.raw.get("class_groups") or {}).get("contact")
        if g:
            return [str(x).lower() for x in g]
        # fallback: all classes except first non_contact group / name ambient|background
        nc = (self.raw.get("class_groups") or {}).get("non_contact")
        if nc:
            ban = {str(x).lower() for x in nc}
            return [c for c in self.classes.names if c not in ban]
        return [c for c in self.classes.names if c not in ("ambient", "background")]

    def non_contact_group(self) -> list[str]:
        g = (self.raw.get("class_groups") or {}).get("non_contact")
        if g:
            return [str(x).lower() for x in g]
        return [c for c in self.classes.names if c in ("ambient", "background")]

    def validate_equal_contact_symmetry(self) -> None:
        """Fail if recipe sneaks class favoritism among contact labels."""
        contact = set(self.contact_group())
        if len(contact) < 2:
            return
        # base must not prefer one contact class
        if self.base_decode.type == "prefer_class_from_head":
            pref = self.base_decode.preferred_class
            if pref in contact:
                raise SpecError(
                    "symmetry_policy=equal_contact forbids base preferred_class "
                    f"inside contact group ({pref})"
                )
        for st in self.cascade_steps:
            if st.step_type == "set_to_class" and st.set_pred_to in contact:
                raise SpecError(
                    f"step {st.id}: set_to_class→{st.set_pred_to} breaks equal_contact; "
                    "use lift_to_group_argmax over the full contact group"
                )
            if st.step_type == "lift_to_group_argmax":
                if set(st.assign_group) != contact:
                    raise SpecError(
                        f"step {st.id}: assign_group must equal full contact group {sorted(contact)}"
                    )
                vals = [st.logit_bias.get(c, 0.0) for c in st.assign_group]
                if vals and max(vals) - min(vals) > 1e-12:
                    raise SpecError(
                        f"step {st.id}: logit_bias not uniform across contact (favoritism)"
                    )
        if self.material and self.material.enabled:
            if set(self.material.decode_classes) != contact:
                raise SpecError(
                    "material.decode_classes must equal full contact group under equal_contact"
                )
            if set(self.material.apply_when_pred_in) != contact:
                raise SpecError(
                    "material.apply_when_pred_in must be full contact group (treat all equally)"
                )
            # protect: empty OR full contact (never a proper subset)
            prot = set(self.material.protect_classes)
            if prot and prot != contact:
                raise SpecError(
                    "under equal_contact, protect_classes must be empty or the FULL contact group "
                    f"(got {sorted(prot)})"
                )
            bvals = [self.material.logit_bias.get(c, 0.0) for c in self.material.decode_classes]
            if bvals and max(bvals) - min(bvals) > 1e-12:
                raise SpecError("material.logit_bias must be uniform across contact classes")
        # detectors: positive set is either full contact, single non-contact, or not a proper subset of contact
        for det in self.detectors.values():
            pos = set(det.positive_classes)
            if pos < contact and len(pos) >= 1 and pos.issubset(contact):
                # proper subset of contact = class-specific residual among materials — forbidden
                if pos != contact:
                    raise SpecError(
                        f"detector {det.id}: positive_classes {sorted(pos)} is a proper subset "
                        f"of contact {sorted(contact)} — forbids equal_contact (class-specific head)"
                    )

    def parameter_catalog(self) -> list[dict[str, Any]]:
        """Flat list of every locked numeric parameter with meaning."""
        rows: list[dict[str, Any]] = []
        for det in self.detectors.values():
            rows.append(
                {
                    "scope": f"detector.{det.id}.fit.C",
                    "value": det.fit.C,
                    "meaning": det.fit.C_meaning,
                    "detector_meaning": det.meaning,
                    "positive_classes": list(det.positive_classes),
                }
            )
            rows.append(
                {
                    "scope": f"detector.{det.id}.fit.max_iter",
                    "value": det.fit.max_iter,
                    "meaning": "optimizer iteration cap",
                }
            )
            rows.append(
                {
                    "scope": f"detector.{det.id}.fit.random_state",
                    "value": det.fit.random_state,
                    "meaning": "fit reproducibility seed",
                }
            )
        for st in self.cascade_steps:
            rows.append(
                {
                    "scope": f"cascade.{st.id}.step_type",
                    "value": st.step_type,
                    "meaning": st.meaning,
                    "when_pred_in": list(st.when_pred_in),
                    "set_pred_to": st.set_pred_to,
                    "assign_group": list(st.assign_group),
                }
            )
            for i, g in enumerate(st.gates):
                if isinstance(g, ScoreGate):
                    rows.append(
                        {
                            "scope": f"cascade.{st.id}.gate[{i}].threshold",
                            "value": g.threshold,
                            "meaning": g.threshold_meaning or st.meaning,
                            "score": g.score,
                            "op": g.op,
                            "when_pred_in": list(st.when_pred_in),
                            "set_pred_to": st.set_pred_to,
                            "assign_group": list(st.assign_group),
                        }
                    )
                elif isinstance(g, MaxOfGate):
                    rows.append(
                        {
                            "scope": f"cascade.{st.id}.gate[{i}].threshold",
                            "value": g.threshold,
                            "meaning": g.threshold_meaning or g.meaning,
                            "scores": list(g.scores),
                            "op": g.op,
                            "when_pred_in": list(st.when_pred_in),
                            "set_pred_to": st.set_pred_to,
                            "assign_group": list(st.assign_group),
                        }
                    )
            if st.step_type == "lift_to_group_argmax":
                for c, b in st.logit_bias.items():
                    rows.append(
                        {
                            "scope": f"cascade.{st.id}.logit_bias.{c}",
                            "value": b,
                            "meaning": "must be uniform under equal_contact",
                        }
                    )
        if self.material:
            for c, b in self.material.logit_bias.items():
                rows.append(
                    {
                        "scope": f"material.logit_bias.{c}",
                        "value": b,
                        "meaning": self.material.logit_bias_meaning.get(
                            c, self.material.meaning
                        ),
                        "apply_when_pred_in": list(self.material.apply_when_pred_in),
                        "protect_classes": list(self.material.protect_classes),
                    }
                )
            rows.append(
                {
                    "scope": "material.temperature",
                    "value": self.material.temperature,
                    "meaning": self.material.temperature_meaning,
                }
            )
            rows.append(
                {
                    "scope": "material.soft_eps",
                    "value": self.material.soft_eps,
                    "meaning": self.material.soft_eps_meaning,
                }
            )
        return rows

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "locked": self.locked,
            "lock_note": self.lock_note,
            "classes": list(self.classes.names),
            "base_decode": {
                "type": self.base_decode.type,
                "meaning": self.base_decode.meaning,
                "preferred_class": self.base_decode.preferred_class,
            },
            "detectors": {
                k: {
                    "meaning": v.meaning,
                    "positive_classes": list(v.positive_classes),
                    "feature_pack": {
                        "source": list(v.feature_pack_source),
                        "target": list(v.feature_pack_target),
                    },
                    "fit": v.fit.to_dict(),
                    "group": v.group,
                }
                for k, v in self.detectors.items()
            },
            "symmetry_policy": self.raw.get("symmetry_policy"),
            "class_groups": self.raw.get("class_groups"),
            "cascade_steps": [
                {
                    "id": s.id,
                    "type": s.step_type,
                    "meaning": s.meaning,
                    "when_pred_in": list(s.when_pred_in),
                    "set_pred_to": s.set_pred_to,
                    "assign_group": list(s.assign_group),
                    "logit_bias": s.logit_bias,
                    "enabled": s.enabled,
                    "gates": [
                        (
                            {
                                "type": "score",
                                "score": g.score,
                                "op": g.op,
                                "threshold": g.threshold,
                                "threshold_meaning": g.threshold_meaning,
                            }
                            if isinstance(g, ScoreGate)
                            else {
                                "type": "max_of",
                                "scores": list(g.scores),
                                "op": g.op,
                                "threshold": g.threshold,
                                "threshold_meaning": g.threshold_meaning,
                                "meaning": g.meaning,
                            }
                        )
                        for g in s.gates
                    ],
                }
                for s in self.cascade_steps
            ],
            "material_decode": None
            if not self.material
            else {
                "enabled": self.material.enabled,
                "meaning": self.material.meaning,
                "apply_when_pred_in": list(self.material.apply_when_pred_in),
                "protect_classes": list(self.material.protect_classes),
                "decode_classes": list(self.material.decode_classes),
                "logit_bias": self.material.logit_bias,
                "logit_bias_meaning": self.material.logit_bias_meaning,
                "temperature": self.material.temperature,
            },
            "parameter_catalog": self.parameter_catalog(),
        }
