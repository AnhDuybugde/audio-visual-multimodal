"""Stage 01 — freeze schema + protocol + class-interaction fusion graph."""
from __future__ import annotations

from typing import Any

from core.artifacts import ArtifactStore
from core.fusion_spec import FusionSpec
from core.schema import Recipe


def run(store: ArtifactStore, recipe: Recipe) -> dict[str, Any]:
    spec = FusionSpec.from_recipe(recipe)
    payload = {
        "stage": "01_schema",
        "role": "Define class set, columns, group keys, claim protocol, and "
        "declarative class-interaction fusion graph. Numeric HPs may be locked "
        "fine-tunes but every value must appear in the parameter catalog with meaning.",
        "why_not_skip": "Without a frozen schema + interaction graph, labels and "
        "rewrite rules silently drift across runs.",
        "schema": recipe.schema.to_dict(),
        "protocol": recipe.protocol.to_dict(),
        "recipe_id": recipe.recipe_id,
        "description": recipe.description,
        "fusion_locked": spec.locked,
        "fusion_lock_note": spec.lock_note,
        "class_interaction_graph": {
            "cascade_steps": [
                {
                    "id": s.id,
                    "when_pred_in": list(s.when_pred_in),
                    "set_pred_to": s.set_pred_to,
                    "meaning": s.meaning,
                }
                for s in spec.cascade_steps
            ],
            "material": None
            if not spec.material
            else {
                "apply_when_pred_in": list(spec.material.apply_when_pred_in),
                "protect_classes": list(spec.material.protect_classes),
                "logit_bias": spec.material.logit_bias,
            },
        },
        "parameter_catalog": spec.parameter_catalog(),
    }
    store.freeze_recipe(recipe.to_dict())
    store.write_json(store.stage_dir("01_schema") / "schema.json", payload)
    store.write_json(store.stage_dir("01_schema") / "parameter_catalog.json", spec.parameter_catalog())
    store.write_json(store.stage_dir("01_schema") / "fusion_spec.json", spec.to_public_dict())
    store.write_stage_meta(
        "01_schema",
        {"status": "ok", "n_classes": recipe.schema.n_classes(), "locked": spec.locked},
    )
    return payload
