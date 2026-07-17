#!/usr/bin/env python3
"""Inspect the public audio-visual dataset: sample counts and segments.

Usage (from project root, with venv activated)::

    python scripts/inspect_dataset.py
    python scripts/inspect_dataset.py --json
    python scripts/inspect_dataset.py --split train
    python scripts/inspect_dataset.py --keep-missing
    python scripts/inspect_dataset.py --output-dir output

By default, results are also written as CSV files under ``output/``:
  - inspect_summary_by_split.csv
  - inspect_counts_by_class.csv
  - inspect_segments_catalog.csv
  - inspect_skipped_missing_files.csv

This script only uses the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python scripts/inspect_dataset.py` without installing the package
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASET_ROOT, OUTPUT_DIR, SPLIT_DIRS  # noqa: E402
from src.export_csv import export_inspection_csvs  # noqa: E402
from src.loader import load_all, load_split  # noqa: E402
from src.stats import compute_split_stats, format_report  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Count raw window samples vs segment clusters in the "
            "audio-visual tree contact dataset."
        )
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=DATASET_ROOT,
        help=f"Path to dataset/ folder (default: {DATASET_ROOT})",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Folder for CSV exports (default: {OUTPUT_DIR})",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write CSV files under --output-dir",
    )
    p.add_argument(
        "--split",
        choices=("train", "test", "all"),
        default="all",
        help="Which split to inspect (default: all)",
    )
    p.add_argument(
        "--keep-missing",
        action="store_true",
        help=(
            "Keep CSV rows even if audio/image is missing "
            "(default: skip incomplete pairs; robot split has 1 missing image)"
        ),
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of the text report",
    )
    p.add_argument(
        "--list-segments",
        action="store_true",
        help="Also print every segment key, class, and window count",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    require_files = not args.keep_missing
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()

    # Quick existence checks with clear errors
    for name, rel in (
        ("train", "audio_visual_dataset_default"),
        ("test", "audio_visual_dataset_robo_default"),
    ):
        if args.split in (name, "all") and not (dataset_root / rel).is_dir():
            print(f"[error] Missing {name} dir: {dataset_root / rel}", file=sys.stderr)
            return 1

    if args.split == "all":
        bundles = load_all(dataset_root=dataset_root, require_files=require_files)
        ordered = [("train", bundles["train"]), ("test", bundles["test"])]
    else:
        ordered = [
            (
                args.split,
                load_split(
                    args.split,  # type: ignore[arg-type]
                    dataset_root=dataset_root,
                    require_files=require_files,
                ),
            )
        ]

    stats_list = [compute_split_stats(name, bundle) for name, bundle in ordered]

    saved: dict[str, Path] = {}
    if not args.no_save:
        saved = export_inspection_csvs(
            stats_list, ordered, output_dir=output_dir
        )

    if args.json:
        payload = {
            "dataset_root": str(dataset_root),
            "output_dir": str(output_dir),
            "require_files": require_files,
            "splits": [st.to_dict() for st in stats_list],
            "csv_files": {k: str(v) for k, v in saved.items()},
        }
        if args.list_segments:
            payload["segments"] = {
                name: [
                    {
                        "key": seg.key,
                        "category": seg.category,
                        "n_windows": seg.n_windows,
                        "complete": seg.is_complete,
                    }
                    for seg in bundle.segments
                ]
                for name, bundle in ordered
            }
        print(json.dumps(payload, indent=2))
    else:
        print(f"dataset_root: {dataset_root}")
        print(f"require_files: {require_files}")
        print(f"expected dirs: train={SPLIT_DIRS['train'].name}, "
              f"test={SPLIT_DIRS['test'].name}")
        print()
        print(format_report(stats_list))
        if args.list_segments:
            print()
            print("Segment listing")
            print("-" * 72)
            for name, bundle in ordered:
                print(f"[{name}] {len(bundle.segments)} segments")
                for seg in bundle.segments:
                    flag = "" if seg.is_complete else "  [INCOMPLETE]"
                    print(
                        f"  {seg.category:<8}  windows={seg.n_windows:>3}  "
                        f"{seg.key}{flag}"
                    )
        if saved:
            print()
            print(f"CSV saved under: {output_dir}")
            for key, path in saved.items():
                print(f"  - {path.name}  ({key})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
