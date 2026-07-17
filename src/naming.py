"""Parse structure embedded in sample filenames.

Naming pattern (both train and test)::

    {prefix}_segment_{seg_id}_window_{win_id}_{window_label}.{ext}

Examples::

    leaf1_1_segment_1_window_2_contact.wav
    umass_tree7_robot_trunk2_segment_0_window_0_contact.jpg
    letwig1.4_segment_4_window_15_ambient.wav

Notes for later train/val split (leakage):
  * **Audio**: consecutive windows from the same segment come from one
    continuous contact interval and may **overlap in time** (valid in the
    paper pipeline). Putting window_i in train and window_j in val would leak.
  * **Images**: each window is a **single RGB frame** with a distinct name,
    so they look independent in a CSV — but frames of the same segment are
    still from the same physical interaction / viewpoint sequence.
  * Therefore the atomic unit for splitting is the **segment**
    ``(prefix, segment_id)``, not the individual window row.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Strict pattern covering every file in the released dataset
FILENAME_RE = re.compile(
    r"^(?P<prefix>.+)"
    r"_segment_(?P<segment_id>\d+)"
    r"_window_(?P<window_id>\d+)"
    r"_(?P<window_label>ambient|contact)"
    r"\.(?P<ext>wav|jpg|jpeg|png)$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ParsedName:
    """Structured fields extracted from one sample basename."""

    prefix: str
    segment_id: int
    window_id: int
    window_label: str  # "ambient" | "contact" (from filename, not 4-class)
    ext: str
    basename: str

    @property
    def segment_key(self) -> str:
        """Stable segment id used for grouping / leakage-safe splits."""
        return f"{self.prefix}::segment_{self.segment_id}"


def parse_filename(path_or_name: str | Path) -> ParsedName:
    """Parse a basename or relative path; raise ValueError if pattern fails."""
    name = Path(path_or_name).name
    m = FILENAME_RE.match(name)
    if m is None:
        raise ValueError(f"Unrecognized sample filename: {name!r}")
    return ParsedName(
        prefix=m.group("prefix"),
        segment_id=int(m.group("segment_id")),
        window_id=int(m.group("window_id")),
        window_label=m.group("window_label").lower(),
        ext=m.group("ext").lower(),
        basename=name,
    )


def try_parse_filename(path_or_name: str | Path) -> ParsedName | None:
    """Parse or return None (no exception)."""
    try:
        return parse_filename(path_or_name)
    except ValueError:
        return None
