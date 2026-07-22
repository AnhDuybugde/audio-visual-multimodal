"""Load multimodal CSV manifests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import DatasetSchema


def load_manifest(
    csv_path: Path,
    media_dir: Path,
    *,
    source: str,
    schema: DatasetSchema,
) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    labels = schema.label_map()
    frame = pd.DataFrame(
        {
            "audio_file": raw[schema.audio_column].astype(str),
            "image_file": raw[schema.image_column].astype(str),
            "audio_path": raw[schema.audio_column].map(lambda x: str(media_dir / str(x))),
            "image_path": raw[schema.image_column].map(lambda x: str(media_dir / str(x))),
            "label": raw[schema.label_column].astype(str).str.lower(),
            "source": source,
        }
    )
    frame = frame[frame.label.isin(labels)].copy()
    frame["y"] = frame["label"].map(labels).astype(np.int64)
    return frame.reset_index(drop=True)
