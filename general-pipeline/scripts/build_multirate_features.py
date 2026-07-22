#!/usr/bin/env python3
"""Build / register 16 kHz + 44.1 kHz total240 × {clean, robot_mix, bandlimit}.

Does not modify locked general-pipeline run artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "audio_only" / "code" / "train_chain"),
    str(ROOT / "e2e_code"),
    str(ROOT / "general-pipeline"),
]


def _shape(path: Path) -> list[int]:
    return list(np.load(path, mmap_mode="r").shape)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import train_stress_cv_select_final_test as stress
    import train_val_select_final_test as base

    out_root = ROOT / "fusion_v2" / "data" / "features" / "multirate"
    out_root.mkdir(parents=True, exist_ok=True)
    inventory: dict = {"rates": {}}

    # 16 kHz existing caches
    p16 = {
        "clean_source": ROOT / "fusion_v2/data/features/total240/hand_train_full/X.npy",
        "clean_target": ROOT / "fusion_v2/data/features/total240/robot_test/X.npy",
        "robot_mix_source": ROOT / "fusion_v2/data/features/total240/robot_mix/X.npy",
        "bandlimit_source": ROOT
        / "outputs/audio_feature_benchmarks/total240_stress_cv_select/stress_features/bandlimit/X.npy",
    }
    inv16 = {}
    for k, p in p16.items():
        if not p.exists():
            raise FileNotFoundError(p)
        inv16[k] = {"path": str(p.resolve()), "shape": _shape(p), "sample_rate_hz": 16000}
    inventory["rates"]["16000"] = inv16
    print("[16k] ok", {k: v["shape"] for k, v in inv16.items()})

    # 44.1 kHz total240
    base.configure_feature_set("total240")
    base.CONFIG["audio"]["sr"] = 44100
    base.CONFIG["audio"]["target_len"] = 44100
    base.CONFIG["audio"]["duration"] = 1.0

    feat_dir = out_root / "total240_sr44100"
    stress_dir = out_root / "total240_sr44100_stress"
    feat_dir.mkdir(parents=True, exist_ok=True)
    stress_dir.mkdir(parents=True, exist_ok=True)

    hand = base.load_manifest(
        ROOT / "dataset" / "audio_visual_dataset_default" / "dataset.csv", "hand_train"
    )
    robot = base.load_manifest(
        ROOT / "dataset" / "audio_visual_dataset_robo_default" / "dataset.csv",
        "robot_test",
    )
    print(f"[44k] extract total240 clean hand={len(hand)} robot={len(robot)}")

    hand_payload, hand_t = base.build_or_load_feature_cache(
        hand, "hand_train_full", feat_dir, args.force
    )
    robot_payload, robot_t = base.build_or_load_feature_cache(
        robot, "robot_test", feat_dir, args.force
    )
    inv44 = {
        "clean_source": {
            "path": str((feat_dir / "hand_train_full" / "X.npy").resolve()),
            "shape": list(hand_payload["X"].shape),
            "sample_rate_hz": 44100,
            "timing": hand_t,
        },
        "clean_target": {
            "path": str((feat_dir / "robot_test" / "X.npy").resolve()),
            "shape": list(robot_payload["X"].shape),
            "sample_rate_hz": 44100,
            "timing": robot_t,
        },
    }
    for view in ("robot_mix", "bandlimit"):
        print(f"[44k] stress view={view}")
        payload, timing = stress.build_or_load_stress_cache(
            hand, view, stress_dir, args.force
        )
        # stress stores under stress_dir/view/
        cand = list(stress_dir.rglob("X.npy"))
        # prefer exact view folder
        x_path = stress_dir / view / "X.npy"
        if not x_path.exists():
            # fallback scan
            for c in cand:
                if view in str(c):
                    x_path = c
                    break
        inv44[f"{view}_source"] = {
            "path": str(x_path.resolve()),
            "shape": list(payload["X"].shape),
            "sample_rate_hz": 44100,
            "timing": timing,
        }

    inventory["rates"]["44100"] = inv44
    inv_path = out_root / "feature_inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2, default=float), encoding="utf-8")
    print(json.dumps(inventory, indent=2, default=float)[:2000])
    print("[build] wrote", inv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
