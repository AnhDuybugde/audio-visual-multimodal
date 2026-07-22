"""Dataset schema + recipe loading (portable across multimodal datasets)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSchema:
    """What every multimodal recipe must declare."""

    class_names: list[str]
    label_column: str = "category"
    audio_column: str = "audio_file"
    image_column: str = "image_file"
    # Group key for CV / segment pool: regex strip windows from audio stem
    group_strip_regex: str = r"_window_\d+.*$"
    # Optional secondary group (specimen) — strip segment too
    specimen_strip_regex: str = r"_segment_\d+.*$"

    def label_map(self) -> dict[str, int]:
        return {name.lower(): i for i, name in enumerate(self.class_names)}

    def n_classes(self) -> int:
        return len(self.class_names)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SplitProtocol:
    """How train/selection vs test are defined.

    domain_shift: train only on source; never use target for HP selection.
    iid: same distribution; still hold out a locked test after selection.
    """

    mode: str  # "domain_shift" | "iid"
    source_name: str = "source"  # e.g. hand / train
    target_name: str = "target"  # e.g. robot / test
    # Forbidden operations (honest claim protocol)
    forbid_target_in_selection: bool = True
    forbid_filename_class_features: bool = True
    single_target_open: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Recipe:
    """Full portable recipe: schema + protocol + feature map + fusion HPs."""

    recipe_id: str
    description: str
    schema: DatasetSchema
    protocol: SplitProtocol
    # Paths relative to project root unless absolute
    source_csv: str
    target_csv: str
    source_media_dir: str
    target_media_dir: str
    features: dict[str, Any] = field(default_factory=dict)
    fusion: dict[str, Any] = field(default_factory=dict)
    base: dict[str, Any] = field(default_factory=dict)
    ablation: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "description": self.description,
            "schema": self.schema.to_dict(),
            "protocol": self.protocol.to_dict(),
            "source_csv": self.source_csv,
            "target_csv": self.target_csv,
            "source_media_dir": self.source_media_dir,
            "target_media_dir": self.target_media_dir,
            "features": self.features,
            "fusion": self.fusion,
            "base": self.base,
            "ablation": self.ablation,
        }


def load_recipe(path: str | Path) -> Recipe:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    schema = DatasetSchema(**raw["schema"])
    protocol = SplitProtocol(**raw["protocol"])
    return Recipe(
        recipe_id=raw["recipe_id"],
        description=raw.get("description", ""),
        schema=schema,
        protocol=protocol,
        source_csv=raw["source_csv"],
        target_csv=raw["target_csv"],
        source_media_dir=raw["source_media_dir"],
        target_media_dir=raw["target_media_dir"],
        features=raw.get("features", {}),
        fusion=raw.get("fusion", {}),
        base=raw.get("base", {}),
        ablation=raw.get("ablation", {}),
        raw=raw,
    )
