"""Paths + config for the classical ML audio branch."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.paper.protocol import Paths, default_config, resolve_paths, set_seed

CLASSES = ("ambient", "leaf", "twig", "trunk")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}


FEATURE_TYPES_PROBE = ("fft", "stft", "mfcc", "mfcc_stft")
FEATURES_READY_NAME = "FEATURES_READY.json"


@dataclass
class MLPaths:
    """Writable ML tree + shared paper Paths (data + segment splits)."""

    paper: Paths
    work_root: Path
    output_dir: Path
    features_dir: Path
    runs_dir: Path
    tables_dir: Path
    figures_dir: Path
    logs_dir: Path
    # where features were discovered (None = same session / local default)
    features_source: Path | None = None

    def ensure(self) -> None:
        self.paper.ensure()
        for p in (
            self.output_dir,
            # only create features_dir when writable (not kaggle input)
            self.features_dir,
            self.runs_dir,
            self.tables_dir,
            self.figures_dir,
            self.logs_dir,
        ):
            s = str(p).replace("\\", "/")
            if s.startswith("/kaggle/input"):
                continue
            p.mkdir(parents=True, exist_ok=True)


def _is_writable_features_root(p: Path) -> bool:
    s = str(p).replace("\\", "/")
    return not s.startswith("/kaggle/input")


def looks_like_features_dir(p: Path) -> bool:
    """True if ``p`` has cached features (flag file or complete feature packs)."""
    if not p.is_dir():
        return False
    if (p / FEATURES_READY_NAME).is_file():
        return True
    # require all feature types used by model notebooks
    for feat in FEATURE_TYPES_PROBE:
        d = p / feat
        if not all((d / f"{s}.npz").is_file() for s in ("train", "val", "test")):
            return False
        if not (d / "meta.json").is_file():
            return False
    return True


def find_features_dir(local_features: Path) -> tuple[Path, Path | None]:
    """Resolve feature cache for this session.

    Priority:
    1. ``ML_FEATURES_DIR`` env
    2. Local writable ``.../ml_audio/features`` if already extracted
    3. Attached Kaggle notebook outputs (00_shared_ml_setup) under /kaggle/input
    4. Fall back to local path (may be empty — caller asserts features_ready)
    """
    env = os.environ.get("ML_FEATURES_DIR")
    if env:
        cand = Path(env)
        if looks_like_features_dir(cand):
            return cand, cand
        # also accept parent that contains features/
        if looks_like_features_dir(cand / "features"):
            return cand / "features", cand / "features"
        if looks_like_features_dir(cand / "ml_audio" / "features"):
            p = cand / "ml_audio" / "features"
            return p, p

    if looks_like_features_dir(local_features):
        return local_features, local_features

    candidates: list[Path] = []
    # common Kaggle notebook-output slugs (username varies)
    nb_slugs = (
        "00-shared-ml-setup",
        "00_shared_ml_setup",
        "shared-ml-setup",
        "shared_ml_setup",
        "00-shared-machine-learning-setup",
    )
    for name in nb_slugs:
        candidates.extend(
            [
                Path(f"/kaggle/input/{name}/ml_audio/features"),
                Path(f"/kaggle/input/{name}/features"),
                Path(f"/kaggle/input/{name}"),  # rare: features at root
            ]
        )

    kin = Path("/kaggle/input")
    if kin.is_dir():
        # /kaggle/input/notebooks/<any-user>/<slug>/ml_audio/features
        nb_root = kin / "notebooks"
        if nb_root.is_dir():
            try:
                for user_dir in nb_root.iterdir():
                    if not user_dir.is_dir():
                        continue
                    for name in nb_slugs:
                        candidates.extend(
                            [
                                user_dir / name / "ml_audio" / "features",
                                user_dir / name / "features",
                                user_dir / name,
                            ]
                        )
                    # any child that looks like our 00 setup output
                    try:
                        for child in user_dir.iterdir():
                            if not child.is_dir():
                                continue
                            candidates.extend(
                                [
                                    child / "ml_audio" / "features",
                                    child / "features",
                                ]
                            )
                    except OSError:
                        pass
            except OSError:
                pass

        # scan for FEATURES_READY.json under input
        try:
            for flag in kin.rglob(FEATURES_READY_NAME):
                parent = flag.parent
                if parent.name == "features" or looks_like_features_dir(parent):
                    candidates.append(parent)
        except OSError:
            pass

    seen: set[str] = set()
    for c in candidates:
        key = str(c.resolve()) if c.exists() else str(c)
        if key in seen:
            continue
        seen.add(key)
        try:
            if looks_like_features_dir(c):
                return c, c
        except OSError:
            continue

    return local_features, None


def resolve_ml_paths() -> MLPaths:
    paper = resolve_paths()
    if Path("/kaggle/working").is_dir():
        work_root = Path("/kaggle/working")
    else:
        # local: next to paper output
        work_root = paper.work_root
    output_dir = work_root / "ml_audio"
    local_features = output_dir / "features"
    features_dir, features_source = find_features_dir(local_features)
    return MLPaths(
        paper=paper,
        work_root=work_root,
        output_dir=output_dir,
        features_dir=features_dir,
        runs_dir=output_dir / "runs",
        tables_dir=output_dir / "tables",
        figures_dir=output_dir / "figures",
        logs_dir=output_dir / "logs",
        features_source=features_source,
    )


@dataclass
class MLConfig:
    """Shared ML protocol (fair across model notebooks)."""

    seed: int = 42
    sample_rate: int = 16000
    audio_seconds: float = 0.8

    # feature dim random-search bounds
    n_dims_min: int = 80
    n_dims_max: int = 240
    n_search_iter: int = 40
    # score used to pick best trial
    primary_metric: str = "val_multiclass_f1"

    # feature extraction hyperparams (fixed, not searched)
    stft_n_fft: int = 512
    stft_hop: int = 256
    n_mfcc: int = 40

    # train behavior
    force_rerun: bool = False
    smoke: bool = False
    smoke_n_train: int = 200
    smoke_n_val: int = 50
    smoke_n_test: int = 50
    n_search_iter_smoke: int = 3
    n_jobs: int = -1
    verbose: int = 1

    def apply_env_overrides(self) -> None:
        if os.environ.get("ML_SMOKE", "0") == "1" or os.environ.get("PAPER_SMOKE", "0") == "1":
            self.smoke = True
            self.n_search_iter = self.n_search_iter_smoke
        if os.environ.get("ML_FORCE_RERUN", "0") == "1" or os.environ.get(
            "PAPER_FORCE_RERUN", "0"
        ) == "1":
            self.force_rerun = True
        if os.environ.get("ML_N_SEARCH"):
            self.n_search_iter = int(os.environ["ML_N_SEARCH"])
        if os.environ.get("ML_SEED"):
            self.seed = int(os.environ["ML_SEED"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def default_ml_config() -> MLConfig:
    cfg = MLConfig()
    cfg.apply_env_overrides()
    return cfg


def set_ml_seed(seed: int) -> None:
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
