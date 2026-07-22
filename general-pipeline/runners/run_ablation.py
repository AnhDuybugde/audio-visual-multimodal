#!/usr/bin/env python3
"""Run ablation study on a completed E2E artifact run.

Usage::

    # after E2E
    python general-pipeline/runners/run_ablation.py
    python general-pipeline/runners/run_ablation.py --run-dir general-pipeline/artifacts/runs/tree_domain_shift_fusion_cascade

If stages are missing, re-runs E2E first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.artifacts import ArtifactStore
from core.paths import default_run_dir, pipeline_root
from core.schema import load_recipe
from pipelines.ablation import run_ablations
from pipelines.fusion_cascade import run_e2e


def main() -> int:
    p = argparse.ArgumentParser(description="Ablation study for general pipeline")
    p.add_argument(
        "--recipe",
        default=str(
            pipeline_root() / "configs" / "tree_domain_shift_fusion_cascade.json"
        ),
    )
    p.add_argument("--run-dir", default=None)
    p.add_argument(
        "--force-e2e",
        action="store_true",
        help="Always re-run full E2E before ablation",
    )
    args = p.parse_args()

    recipe_path = Path(args.recipe)
    if not recipe_path.exists():
        alt = pipeline_root() / "configs" / Path(args.recipe).name
        if alt.exists():
            recipe_path = alt
    recipe = load_recipe(recipe_path)
    run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(recipe.recipe_id)
    store = ArtifactStore(run_dir)

    need_e2e = args.force_e2e or not (store.stage_dir("06_detectors") / "target_ts.npy").exists()
    if need_e2e:
        print("[ablation] E2E artifacts missing or --force-e2e → running E2E first")
        result = run_e2e(recipe, run_dir=run_dir)
        store = result["store"]

    summary = run_ablations(store, recipe)
    print("\n=== Ablation summary (sorted by macro_f1) ===")
    print(f"full_macro_f1 = {summary['full_macro_f1']}")
    for r in summary["variants"]:
        print(
            f"  {r['name']:24s}  f1={r['macro_f1_4class']:.4f}  "
            f"drop={r['drop_vs_full']:+.4f}  kind={r['kind']}"
        )
    out = store.ablations / "summary.json"
    print(f"\nWrote {out}")
    print(json.dumps({"full_macro_f1": summary["full_macro_f1"], "n": summary["n_variants"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
