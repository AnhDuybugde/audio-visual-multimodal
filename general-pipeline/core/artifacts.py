"""Disk-backed stage artifacts for E2E + cross-run + ablation."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


class ArtifactStore:
    """Layout::

        <run_dir>/
          recipe.frozen.json
          stages/
            01_schema.json
            02_split/
            03_features/
            04_pooled/
            05_base_probs/
            06_detectors/
            07_fusion/
            08_eval/
          ablations/
            summary.json
            <variant>/metrics.json
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.stages = self.run_dir / "stages"
        self.ablations = self.run_dir / "ablations"
        self.stages.mkdir(parents=True, exist_ok=True)
        self.ablations.mkdir(parents=True, exist_ok=True)

    def stage_dir(self, name: str) -> Path:
        d = self.stages / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write_json(self, path: Path, obj: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
        return path

    def read_json(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def write_npy(self, path: Path, arr: np.ndarray) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)
        return path

    def read_npy(self, path: Path) -> np.ndarray:
        # allow_pickle=True: segment id arrays are stored as object dtype
        return np.load(path, allow_pickle=True)

    def write_npz(self, path: Path, **arrays: np.ndarray) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return path

    def read_npz(self, path: Path) -> dict[str, np.ndarray]:
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}

    def write_pickle(self, path: Path, obj: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    def read_pickle(self, path: Path) -> Any:
        with path.open("rb") as f:
            return pickle.load(f)

    def freeze_recipe(self, recipe_dict: dict[str, Any]) -> Path:
        return self.write_json(self.run_dir / "recipe.frozen.json", recipe_dict)

    def write_stage_meta(self, stage: str, meta: dict[str, Any]) -> Path:
        return self.write_json(self.stage_dir(stage) / "meta.json", meta)

    def list_stages(self) -> list[str]:
        if not self.stages.exists():
            return []
        return sorted(p.name for p in self.stages.iterdir() if p.is_dir() or p.suffix == ".json")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Not JSON serializable: {type(obj)}")
