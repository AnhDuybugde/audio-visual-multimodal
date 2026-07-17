"""Summaries: raw sample counts vs segment (cluster) counts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from .config import CLASSES
from .loader import DatasetBundle, Segment


@dataclass(slots=True)
class SplitStats:
    split: str
    n_csv_rows_kept: int
    n_skipped_incomplete: int
    n_segments: int
    n_incomplete_segments: int
    samples_per_class: dict[str, int]
    segments_per_class: dict[str, int]
    windows_per_segment: dict[str, float | int]
    n_prefixes: int
    skipped_paths: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "n_samples": self.n_csv_rows_kept,
            "n_skipped_incomplete": self.n_skipped_incomplete,
            "n_segments": self.n_segments,
            "n_incomplete_segments": self.n_incomplete_segments,
            "samples_per_class": self.samples_per_class,
            "segments_per_class": self.segments_per_class,
            "windows_per_segment": self.windows_per_segment,
            "n_prefixes": self.n_prefixes,
            "skipped_paths": self.skipped_paths,
        }


def _class_counter(keys: list[str]) -> dict[str, int]:
    c = Counter(keys)
    return {cls: int(c.get(cls, 0)) for cls in CLASSES}


def _window_stats(segments: list[Segment]) -> dict[str, float | int]:
    if not segments:
        return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    counts = sorted(seg.n_windows for seg in segments)
    n = len(counts)
    mid = n // 2
    median = (
        float(counts[mid])
        if n % 2 == 1
        else (counts[mid - 1] + counts[mid]) / 2.0
    )
    return {
        "min": counts[0],
        "max": counts[-1],
        "mean": round(sum(counts) / n, 3),
        "median": median,
    }


def compute_split_stats(split: str, bundle: DatasetBundle) -> SplitStats:
    """Compare window-level samples vs segment-level clusters for one split."""
    samples_per_class = _class_counter([s.category for s in bundle.samples])
    segments_per_class = _class_counter([seg.category for seg in bundle.segments])
    incomplete_segs = sum(1 for seg in bundle.segments if not seg.is_complete)
    prefixes = {s.prefix for s in bundle.samples}
    skipped_paths = sorted(
        {
            *(s.audio_rel for s in bundle.skipped if not s.audio_exists),
            *(s.image_rel for s in bundle.skipped if not s.image_exists),
        }
    )
    return SplitStats(
        split=split,
        n_csv_rows_kept=len(bundle.samples),
        n_skipped_incomplete=len(bundle.skipped),
        n_segments=len(bundle.segments),
        n_incomplete_segments=incomplete_segs,
        samples_per_class=samples_per_class,
        segments_per_class=segments_per_class,
        windows_per_segment=_window_stats(bundle.segments),
        n_prefixes=len(prefixes),
        skipped_paths=skipped_paths,
    )


def format_report(stats_list: list[SplitStats]) -> str:
    """Human-readable multi-split report (EN)."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("Audio-Visual Tree Contact Dataset — sample vs segment counts")
    lines.append("=" * 72)
    lines.append("")
    lines.append(
        "Unit definitions:\n"
        "  • sample  = one CSV row = one audio window + one image frame\n"
        "  • segment = one physical contact/ambient interval (cluster of windows)\n"
        "             key = {prefix}::segment_{id}\n"
        "  Split train/val later MUST be at segment level (audio overlap +\n"
        "  related single-frame images share the same interaction)."
    )
    lines.append("")

    total_samples = 0
    total_segments = 0
    total_skipped = 0

    for st in stats_list:
        total_samples += st.n_csv_rows_kept
        total_segments += st.n_segments
        total_skipped += st.n_skipped_incomplete

        lines.append("-" * 72)
        lines.append(f"SPLIT: {st.split}")
        lines.append("-" * 72)
        lines.append(f"  Raw samples (complete pairs):  {st.n_csv_rows_kept:>6}")
        lines.append(f"  Skipped (missing file(s)):     {st.n_skipped_incomplete:>6}")
        lines.append(f"  Segments (clusters):           {st.n_segments:>6}")
        lines.append(f"  Recording prefixes:            {st.n_prefixes:>6}")
        w = st.windows_per_segment
        lines.append(
            f"  Windows / segment:  min={w['min']}  max={w['max']}  "
            f"mean={w['mean']}  median={w['median']}"
        )
        lines.append("")
        lines.append("  Samples per class:")
        for cls in CLASSES:
            lines.append(f"    {cls:<10} {st.samples_per_class[cls]:>6}")
        lines.append("  Segments per class:")
        for cls in CLASSES:
            lines.append(f"    {cls:<10} {st.segments_per_class[cls]:>6}")
        if st.skipped_paths:
            lines.append("  Missing media paths:")
            for p in st.skipped_paths:
                lines.append(f"    - {p}")
        lines.append("")

    lines.append("=" * 72)
    lines.append("TOTAL (all listed splits)")
    lines.append(f"  samples  : {total_samples}")
    lines.append(f"  segments : {total_segments}")
    lines.append(f"  skipped  : {total_skipped}")
    lines.append("=" * 72)
    return "\n".join(lines)
