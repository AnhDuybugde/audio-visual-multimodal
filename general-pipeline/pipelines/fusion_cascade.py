"""End-to-end fusion cascade pipeline (stages 01–08)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure general-pipeline root on path
_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.artifacts import ArtifactStore
from core.paths import default_run_dir
from core.schema import Recipe, load_recipe
from stages import (
    s01_schema,
    s02_split,
    s03_extract_load,
    s04_pool,
    s05_base_probs,
    s06_detectors,
    s07_fusion_cascade,
    s08_lock_eval,
)
from stages.s07_fusion_cascade import CascadeFlags


def run_e2e(
    recipe: Recipe | str | Path,
    *,
    run_dir: Path | None = None,
    skip_if_features_missing: bool = False,
) -> dict[str, Any]:
    if not isinstance(recipe, Recipe):
        recipe = load_recipe(recipe)

    run_dir = Path(run_dir) if run_dir else default_run_dir(recipe.recipe_id)
    store = ArtifactStore(run_dir)

    print(f"[e2e] recipe={recipe.recipe_id}")
    print(f"[e2e] run_dir={run_dir}")

    s01_schema.run(store, recipe)
    print("[01] schema frozen")

    split = s02_split.run(store, recipe)
    print(
        f"[02] split source={split['meta']['source_n']} "
        f"target={split['meta']['target_n']}"
    )

    try:
        s03_extract_load.run(
            store,
            recipe,
            n_source=split["meta"]["source_n"],
            n_target=split["meta"]["target_n"],
        )
    except FileNotFoundError as e:
        if skip_if_features_missing:
            raise
        raise SystemExit(f"Feature load failed: {e}") from e
    print("[03] features loaded into artifacts")

    s04_pool.run(store, recipe)
    print("[04] segment pooled")

    s05_base_probs.run(store, recipe)
    print("[05] base probs aligned")

    s06_detectors.run(store, recipe)
    print("[06] detectors fit (source) + target scores")

    fusion_out = s07_fusion_cascade.run(
        store, recipe, flags=CascadeFlags(), variant_name="full"
    )
    print("[07] cascade fusion full")

    expected = None
    tol = 1e-4
    if recipe.raw.get("eval"):
        expected = recipe.raw["eval"].get("expected_macro_f1")
        tol = float(recipe.raw["eval"].get("tolerance", 1e-4))

    eval_out = s08_lock_eval.run(
        store,
        recipe,
        pred_rows=fusion_out["pred_rows"],
        y_rows=fusion_out["y_rows"],
        variant_name="full",
        expected_macro_f1=expected,
        tol=tol,
    )
    m = eval_out["metrics"]
    print(
        f"[08] eval macro_f1={m['macro_f1_4class']:.6f} "
        f"acc={m['accuracy_4class']:.4f} n={m['n']}"
    )
    if expected is not None:
        print(
            f"[08] expected={expected} match={eval_out.get('match')} "
            f"diff={eval_out.get('abs_diff')}"
        )

    return {
        "run_dir": str(run_dir),
        "recipe_id": recipe.recipe_id,
        "metrics": m,
        "eval": eval_out,
        "store": store,
        "recipe": recipe,
    }
