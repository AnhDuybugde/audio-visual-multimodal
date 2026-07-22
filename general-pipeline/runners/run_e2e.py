#!/usr/bin/env python3
"""Run general multimodal E2E pipeline from a recipe JSON.

Usage (from project root or general-pipeline/)::

    python general-pipeline/runners/run_e2e.py
    python general-pipeline/runners/run_e2e.py --recipe configs/tree_domain_shift_fusion_cascade.json
    python general-pipeline/runners/run_e2e.py --run-dir artifacts/runs/my_run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from core.paths import pipeline_root
from pipelines.fusion_cascade import run_e2e


def main() -> int:
    p = argparse.ArgumentParser(description="General multimodal E2E pipeline")
    p.add_argument(
        "--recipe",
        default=str(
            pipeline_root() / "configs" / "tree_domain_shift_fusion_cascade.json"
        ),
        help="Path to recipe JSON",
    )
    p.add_argument("--run-dir", default=None, help="Artifact output directory")
    args = p.parse_args()

    recipe_path = Path(args.recipe)
    if not recipe_path.is_absolute():
        # try relative to cwd, then general-pipeline
        if not recipe_path.exists():
            alt = pipeline_root() / recipe_path
            if alt.exists():
                recipe_path = alt
            else:
                alt2 = pipeline_root() / "configs" / Path(args.recipe).name
                if alt2.exists():
                    recipe_path = alt2

    run_dir = Path(args.run_dir) if args.run_dir else None
    result = run_e2e(recipe_path, run_dir=run_dir)

    summary = {
        "recipe_id": result["recipe_id"],
        "run_dir": result["run_dir"],
        "macro_f1_4class": result["metrics"]["macro_f1_4class"],
        "accuracy_4class": result["metrics"]["accuracy_4class"],
        "binary_macro_f1": result["metrics"]["binary_macro_f1"],
        "match_expected": result["eval"].get("match"),
        "expected_macro_f1": result["eval"].get("expected_macro_f1"),
    }
    print(json.dumps(summary, indent=2))
    if summary.get("match_expected") is False:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
