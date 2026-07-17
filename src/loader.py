"""Load CSV mappings, verify files on disk, group into segments.

The robot (test) CSV references one image that is missing on disk::

    images/umass_tree2_robot_leaf2_segment_2_window_2_ambient.jpg

Callers should prefer ``require_files=True`` (default) so that sample is
skipped rather than causing a hard crash later when reading media.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Literal

from .config import CLASSES, CSV_NAME, SPLIT_DIRS
from .naming import ParsedName, parse_filename

SplitName = Literal["train", "test"]


@dataclass(slots=True)
class Sample:
    """One audio–image window pair (one CSV row)."""

    split: SplitName
    audio_rel: str
    image_rel: str
    category: str
    parsed: ParsedName
    root: Path
    audio_exists: bool
    image_exists: bool

    @property
    def audio_path(self) -> Path:
        return self.root / self.audio_rel

    @property
    def image_path(self) -> Path:
        return self.root / self.image_rel

    @property
    def segment_key(self) -> str:
        return self.parsed.segment_key

    @property
    def prefix(self) -> str:
        return self.parsed.prefix

    @property
    def segment_id(self) -> int:
        return self.parsed.segment_id

    @property
    def window_id(self) -> int:
        return self.parsed.window_id

    @property
    def window_label(self) -> str:
        return self.parsed.window_label

    @property
    def is_complete(self) -> bool:
        """Both media files exist on disk."""
        return self.audio_exists and self.image_exists


@dataclass(slots=True)
class Segment:
    """One contact / ambient interval: one or more overlapping windows."""

    key: str
    split: SplitName
    prefix: str
    segment_id: int
    category: str
    samples: list[Sample] = field(default_factory=list)

    @property
    def n_windows(self) -> int:
        return len(self.samples)

    @property
    def is_complete(self) -> bool:
        return bool(self.samples) and all(s.is_complete for s in self.samples)

    @property
    def n_missing_files(self) -> int:
        return sum(
            (0 if s.audio_exists else 1) + (0 if s.image_exists else 1)
            for s in self.samples
        )


@dataclass(slots=True)
class DatasetBundle:
    """All samples / segments for one split (or both)."""

    samples: list[Sample]
    segments: list[Segment]
    skipped: list[Sample]  # incomplete pairs filtered out

    def __len__(self) -> int:
        return len(self.samples)

    def by_category(self) -> dict[str, list[Sample]]:
        out: dict[str, list[Sample]] = defaultdict(list)
        for s in self.samples:
            out[s.category].append(s)
        return dict(out)

    def segments_by_category(self) -> dict[str, list[Segment]]:
        out: dict[str, list[Segment]] = defaultdict(list)
        for seg in self.segments:
            out[seg.category].append(seg)
        return dict(out)


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing dataset CSV: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"audio_file", "image_file", "category"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV {csv_path} must have columns {sorted(required)}; "
                f"got {reader.fieldnames}"
            )
        return list(reader)


def load_split(
    split: SplitName,
    *,
    dataset_root: Path | None = None,
    require_files: bool = True,
    classes: Iterable[str] = CLASSES,
) -> DatasetBundle:
    """Load one split (train = probe, test = robot).

    Parameters
    ----------
    split:
        ``\"train\"`` → ``audio_visual_dataset_default``
        ``\"test\"``  → ``audio_visual_dataset_robo_default``
    require_files:
        If True, drop rows where audio or image is missing (recommended).
        Incomplete rows are still listed in ``bundle.skipped``.
    """
    roots = dict(SPLIT_DIRS)
    if dataset_root is not None:
        roots = {
            "train": dataset_root / "audio_visual_dataset_default",
            "test": dataset_root / "audio_visual_dataset_robo_default",
        }
    root = roots[split]
    if not root.is_dir():
        raise FileNotFoundError(f"Split directory not found: {root}")

    allowed = set(classes)
    rows = _read_csv_rows(root / CSV_NAME)
    samples: list[Sample] = []
    for row in rows:
        category = row["category"].strip().lower()
        if category not in allowed:
            raise ValueError(
                f"Unknown category {category!r} in {root / CSV_NAME} "
                f"(audio={row['audio_file']})"
            )
        parsed = parse_filename(row["audio_file"])
        # Image stem should match audio stem in the released data; still parse
        # image path so mismatches are visible if the public set changes.
        img_parsed = parse_filename(row["image_file"])
        if (
            parsed.prefix != img_parsed.prefix
            or parsed.segment_id != img_parsed.segment_id
            or parsed.window_id != img_parsed.window_id
        ):
            raise ValueError(
                f"Audio/image name mismatch: {row['audio_file']} vs {row['image_file']}"
            )

        audio_rel = row["audio_file"].replace("\\", "/")
        image_rel = row["image_file"].replace("\\", "/")
        sample = Sample(
            split=split,
            audio_rel=audio_rel,
            image_rel=image_rel,
            category=category,
            parsed=parsed,
            root=root,
            audio_exists=(root / audio_rel).is_file(),
            image_exists=(root / image_rel).is_file(),
        )
        samples.append(sample)

    if require_files:
        kept = [s for s in samples if s.is_complete]
        skipped = [s for s in samples if not s.is_complete]
    else:
        kept = list(samples)
        skipped = [s for s in samples if not s.is_complete]

    segments = group_into_segments(kept)
    return DatasetBundle(samples=kept, segments=segments, skipped=skipped)


def load_all(
    *,
    dataset_root: Path | None = None,
    require_files: bool = True,
) -> dict[SplitName, DatasetBundle]:
    """Load both train and test splits."""
    return {
        "train": load_split("train", dataset_root=dataset_root, require_files=require_files),
        "test": load_split("test", dataset_root=dataset_root, require_files=require_files),
    }


def group_into_segments(samples: Iterable[Sample]) -> list[Segment]:
    """Group window-level samples into segments (prefix + segment_id).

    Each segment keeps a single category (enforced). Windows are sorted by
    ``window_id``.
    """
    buckets: dict[tuple[str, str, int], list[Sample]] = defaultdict(list)
    for s in samples:
        buckets[(s.split, s.prefix, s.segment_id)].append(s)

    segments: list[Segment] = []
    for (split, prefix, seg_id), group in sorted(
        buckets.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])
    ):
        group_sorted = sorted(group, key=lambda s: s.window_id)
        cats = {s.category for s in group_sorted}
        if len(cats) != 1:
            raise ValueError(
                f"Segment {prefix}::segment_{seg_id} has mixed categories: {cats}"
            )
        category = next(iter(cats))
        key = f"{prefix}::segment_{seg_id}"
        segments.append(
            Segment(
                key=key,
                split=split,  # type: ignore[arg-type]
                prefix=prefix,
                segment_id=seg_id,
                category=category,
                samples=group_sorted,
            )
        )
    return segments


def iter_missing(samples: Iterable[Sample]) -> Iterator[Sample]:
    """Yield incomplete samples (missing audio and/or image)."""
    for s in samples:
        if not s.is_complete:
            yield s
