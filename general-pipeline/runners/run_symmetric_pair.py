#!/usr/bin/env python3
"""Run symmetric general audio-only + fusion pipelines.

Usage::

    python general-pipeline/runners/run_symmetric_pair.py
    python general-pipeline/runners/run_symmetric_pair.py --force-retrain
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_GP = Path(__file__).resolve().parents[1]
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))

from pipelines.symmetric_general import run_symmetric_pipeline


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument(
        "--audio-recipe",
        default=str(_GP / "configs" / "symmetric_audio_only_fair.json"),
    )
    p.add_argument(
        "--fusion-recipe",
        default=str(_GP / "configs" / "symmetric_fusion_fair.json"),
    )
    p.add_argument(
        "--legacy-v2",
        action="store_true",
        help="Use legacy biased-v2 soft recipes instead of fair defaults",
    )
    p.add_argument("--only", choices=["audio", "fusion", "both"], default="both")
    p.add_argument(
        "--summary-name",
        default="",
        help="Override pair summary filename under artifacts/runs/",
    )
    args = p.parse_args()
    if args.legacy_v2:
        args.audio_recipe = str(_GP / "configs" / "symmetric_audio_only.json")
        args.fusion_recipe = str(_GP / "configs" / "symmetric_fusion.json")

    results = {}
    if args.only in ("audio", "both"):
        results["audio_only"] = run_symmetric_pipeline(
            args.audio_recipe, force_retrain=args.force_retrain
        )
    if args.only in ("fusion", "both"):
        results["fusion"] = run_symmetric_pipeline(
            args.fusion_recipe, force_retrain=args.force_retrain
        )

    def _pack(v: dict) -> dict:
        return {
            "recipe_id": v["recipe_id"],
            "macro_f1_4class": v["metrics_window"]["macro_f1_4class"],
            "accuracy_4class": v["metrics_window"]["accuracy_4class"],
            "binary_macro_f1": v["metrics_window"]["binary_macro_f1"],
            "contact_macro_f1": v["metrics_window"]["contact_macro_f1"],
            "selection": v["selection"],
            "ablations": v["ablations_window"],
            "dual_head": v.get("dual_head"),
            "score_mode": v.get("score_mode"),
            "decode_mode": v.get("decode_mode"),
            "per_class_f1": v.get("per_class_f1"),
        }

    summary_name = args.summary_name or (
        "symmetric_pair_summary_legacy_v2.json"
        if args.legacy_v2
        else "symmetric_pair_summary_fair.json"
    )
    out = _GP / "artifacts" / "runs" / summary_name
    # also keep canonical fair summary path
    canonical = _GP / "artifacts" / "runs" / "symmetric_pair_summary.json"
    # merge with previous summary when running --only one side
    summary = {}
    if out.exists() and args.only != "both":
        try:
            summary = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.update({k: _pack(v) for k, v in results.items()})
    summary["_meta"] = {
        "fair_defaults": not args.legacy_v2,
        "audio_recipe": str(args.audio_recipe),
        "fusion_recipe": str(args.fusion_recipe),
    }
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.legacy_v2:
        canonical.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PAIR SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
