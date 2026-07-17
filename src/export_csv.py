"""Write inspection results to clearly named CSV files under output/."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

from .config import CLASSES, OUTPUT_DIR
from .loader import DatasetBundle
from .stats import SplitStats

# Fixed, human-readable filenames written by inspect_dataset
CSV_SUMMARY_BY_SPLIT = "inspect_summary_by_split.csv"
CSV_COUNTS_BY_CLASS = "inspect_counts_by_class.csv"
CSV_SEGMENTS_CATALOG = "inspect_segments_catalog.csv"
CSV_SKIPPED_MISSING = "inspect_skipped_missing_files.csv"


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def export_inspection_csvs(
    stats_list: list[SplitStats],
    ordered_bundles: list[tuple[str, DatasetBundle]],
    *,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Export all inspection tables. Returns map of logical name -> path."""
    out = (output_dir or OUTPUT_DIR).resolve()
    out.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    written["summary_by_split"] = _export_summary_by_split(
        out / CSV_SUMMARY_BY_SPLIT, stats_list
    )
    written["counts_by_class"] = _export_counts_by_class(
        out / CSV_COUNTS_BY_CLASS, stats_list
    )
    written["segments_catalog"] = _export_segments_catalog(
        out / CSV_SEGMENTS_CATALOG, ordered_bundles
    )
    written["skipped_missing_files"] = _export_skipped_missing(
        out / CSV_SKIPPED_MISSING, ordered_bundles
    )
    return written


def _export_summary_by_split(path: Path, stats_list: list[SplitStats]) -> Path:
    fields = [
        "split",
        "n_samples",
        "n_segments",
        "n_skipped_incomplete",
        "n_prefixes",
        "windows_per_segment_min",
        "windows_per_segment_max",
        "windows_per_segment_mean",
        "windows_per_segment_median",
    ]
    rows = []
    for st in stats_list:
        w = st.windows_per_segment
        rows.append(
            {
                "split": st.split,
                "n_samples": st.n_csv_rows_kept,
                "n_segments": st.n_segments,
                "n_skipped_incomplete": st.n_skipped_incomplete,
                "n_prefixes": st.n_prefixes,
                "windows_per_segment_min": w["min"],
                "windows_per_segment_max": w["max"],
                "windows_per_segment_mean": w["mean"],
                "windows_per_segment_median": w["median"],
            }
        )
    # total row for convenience
    if stats_list:
        rows.append(
            {
                "split": "TOTAL",
                "n_samples": sum(st.n_csv_rows_kept for st in stats_list),
                "n_segments": sum(st.n_segments for st in stats_list),
                "n_skipped_incomplete": sum(
                    st.n_skipped_incomplete for st in stats_list
                ),
                "n_prefixes": "",
                "windows_per_segment_min": "",
                "windows_per_segment_max": "",
                "windows_per_segment_mean": "",
                "windows_per_segment_median": "",
            }
        )
    return _write_csv(path, fields, rows)


def _export_counts_by_class(path: Path, stats_list: list[SplitStats]) -> Path:
    fields = [
        "split",
        "class",
        "n_samples",
        "n_segments",
    ]
    rows = []
    for st in stats_list:
        for cls in CLASSES:
            rows.append(
                {
                    "split": st.split,
                    "class": cls,
                    "n_samples": st.samples_per_class[cls],
                    "n_segments": st.segments_per_class[cls],
                }
            )
    return _write_csv(path, fields, rows)


def _export_segments_catalog(
    path: Path,
    ordered_bundles: list[tuple[str, DatasetBundle]],
) -> Path:
    fields = [
        "split",
        "segment_key",
        "prefix",
        "segment_id",
        "class",
        "n_windows",
        "is_complete",
        "n_missing_files",
    ]
    rows = []
    for split_name, bundle in ordered_bundles:
        for seg in bundle.segments:
            rows.append(
                {
                    "split": split_name,
                    "segment_key": seg.key,
                    "prefix": seg.prefix,
                    "segment_id": seg.segment_id,
                    "class": seg.category,
                    "n_windows": seg.n_windows,
                    "is_complete": int(seg.is_complete),
                    "n_missing_files": seg.n_missing_files,
                }
            )
    return _write_csv(path, fields, rows)


def _export_skipped_missing(
    path: Path,
    ordered_bundles: list[tuple[str, DatasetBundle]],
) -> Path:
    fields = [
        "split",
        "category",
        "segment_key",
        "window_id",
        "audio_file",
        "image_file",
        "audio_exists",
        "image_exists",
    ]
    rows = []
    for split_name, bundle in ordered_bundles:
        for s in bundle.skipped:
            rows.append(
                {
                    "split": split_name,
                    "category": s.category,
                    "segment_key": s.segment_key,
                    "window_id": s.window_id,
                    "audio_file": s.audio_rel,
                    "image_file": s.image_rel,
                    "audio_exists": int(s.audio_exists),
                    "image_exists": int(s.image_exists),
                }
            )
    return _write_csv(path, fields, rows)
