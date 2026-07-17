"""Shared paths, seed, and hyperparams — identical across all experiment notebooks."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # allow split-only tooling without torch
    torch = None  # type: ignore

CLASSES = ("ambient", "leaf", "twig", "trunk")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

# Kaggle notebook-output layout (user-confirmed)
KAGGLE_NB_00 = Path("/kaggle/input/notebooks/duyem54/00-shared-setup")
KAGGLE_NB_ROOT = Path("/kaggle/input/notebooks/duyem54")


def _default_device() -> str:
    if torch is None:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Paths:
    data_root: Path
    work_root: Path
    output_dir: Path
    splits_dir: Path  # where we READ splits from (may be input notebook)
    runs_dir: Path  # always under work_root (writable)
    figures_dir: Path
    probe_dir: Path
    robot_dir: Path
    # optional: source notebook input root (00-shared-setup)
    nb00_input: Path | None = None
    # writable splits location (for notebook 00 to create)
    splits_write_dir: Path | None = None

    def ensure(self) -> None:
        """Create writable dirs only (never under /kaggle/input)."""
        write_splits = self.splits_write_dir or self.splits_dir
        for p in (
            self.output_dir,
            write_splits,
            self.runs_dir,
            self.figures_dir,
            self.output_dir / "logs",
            self.output_dir / "tables",
        ):
            s = str(p).replace("\\", "/")
            if s.startswith("/kaggle/input"):
                continue
            p.mkdir(parents=True, exist_ok=True)


def _looks_like_dataset_root(p: Path) -> bool:
    return (p / "audio_visual_dataset_default").is_dir() and (
        p / "audio_visual_dataset_robo_default"
    ).is_dir()


def _looks_like_splits_dir(p: Path) -> bool:
    return (p / "SPLIT_READY.json").is_file() and (p / "train_samples.csv").is_file()


def find_nb00_input() -> Path | None:
    """Locate notebook-00 output/input tree on Kaggle."""
    env = os.environ.get("PAPER_NB00_INPUT")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            KAGGLE_NB_00,
            Path("/kaggle/input/00-shared-setup"),
            Path("/kaggle/input/00_shared_setup"),
            Path("/kaggle/input/notebooks/duyem54/00_shared_setup"),
            Path("/kaggle/input/notebooks/duyem54/00-shared-setup"),
        ]
    )
    if KAGGLE_NB_ROOT.is_dir():
        for child in sorted(KAGGLE_NB_ROOT.iterdir()):
            candidates.append(child)
    kin = Path("/kaggle/input")
    if kin.is_dir():
        for p in kin.rglob("SPLIT_READY.json"):
            # .../paper_impl/splits/SPLIT_READY.json or .../splits/SPLIT_READY.json
            candidates.append(p.parents[min(2, len(p.parents) - 1)])
            if p.parent.name == "splits":
                candidates.append(p.parents[1])  # paper_impl
                candidates.append(p.parents[2] if len(p.parents) > 2 else p.parents[1])

    seen: set[Path] = set()
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            continue
        if c in seen or not c.exists():
            continue
        seen.add(c)
        # accept if this is nb root or contains paper_impl/splits
        if _looks_like_splits_dir(c / "paper_impl" / "splits") or _looks_like_splits_dir(
            c / "splits"
        ):
            return c
        if (c / "src" / "paper").is_dir():
            return c
    return None


def find_splits_dir(work_output: Path, nb00: Path | None) -> Path:
    """Prefer local working splits; else notebook-00 input."""
    local = work_output / "splits"
    if _looks_like_splits_dir(local):
        return local
    if nb00 is not None:
        for cand in (
            nb00 / "paper_impl" / "splits",
            nb00 / "splits",
            nb00,
        ):
            if _looks_like_splits_dir(cand):
                return cand
    # scan kaggle input
    kin = Path("/kaggle/input")
    if kin.is_dir():
        for flag in kin.rglob("SPLIT_READY.json"):
            if _looks_like_splits_dir(flag.parent):
                return flag.parent
    return local  # default write target (may not exist yet)


def resolve_paths(
    kaggle_data: str = "/kaggle/input/datasets/duyem54/visual-audio/dataset",
    project_root: Path | None = None,
) -> Paths:
    """Kaggle first (several common layouts), then local project dataset/."""
    if project_root is None:
        # src/paper/protocol.py → project root
        project_root = Path(__file__).resolve().parents[2]

    nb00 = find_nb00_input()

    candidates: list[Path] = [
        Path(kaggle_data),
        Path("/kaggle/input/datasets/duyem54/visual-audio/dataset"),
        Path("/kaggle/input/visual-audio/dataset"),
        Path("/kaggle/input/visual-audio"),
        Path("/kaggle/input/duyem54-visual-audio/dataset"),
        Path("/kaggle/input/duyem54/visual-audio/dataset"),
    ]
    # dataset may also sit under notebook input tree
    if nb00 is not None:
        candidates.extend(
            [
                nb00 / "dataset",
                nb00 / "visual-audio" / "dataset",
                nb00,
            ]
        )
    candidates.extend(
        [
            project_root / "dataset",
            Path("dataset"),
            Path("../dataset"),
        ]
    )
    kin = Path("/kaggle/input")
    if kin.is_dir():
        for probe in kin.rglob("audio_visual_dataset_default"):
            parent = probe.parent
            if _looks_like_dataset_root(parent):
                candidates.append(parent)

    data_root: Path | None = None
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            continue
        if _looks_like_dataset_root(c):
            data_root = c
            break

    if data_root is None:
        tried = "\n  - ".join(str(c) for c in candidates[:12])
        raise FileNotFoundError(
            "Dataset not found. Expected a folder containing "
            "audio_visual_dataset_default/ and audio_visual_dataset_robo_default/.\n"
            f"Primary: {kaggle_data}\nTried (first ones):\n  - {tried}\n"
            f"nb00_input={nb00}"
        )

    if Path("/kaggle/working").is_dir():
        work_root = Path("/kaggle/working")
    else:
        work_root = project_root / "output"

    output_dir = work_root / "paper_impl"
    splits_write = output_dir / "splits"
    splits_dir = find_splits_dir(output_dir, nb00)

    paths = Paths(
        data_root=data_root,
        work_root=work_root,
        output_dir=output_dir,
        splits_dir=splits_dir,
        splits_write_dir=splits_write,
        runs_dir=output_dir / "runs",
        figures_dir=output_dir / "figures",
        probe_dir=data_root / "audio_visual_dataset_default",
        robot_dir=data_root / "audio_visual_dataset_robo_default",
        nb00_input=nb00,
    )
    return paths


@dataclass
class PaperConfig:
    """Single source of truth for fair comparison across notebooks."""

    seed: int = 42
    val_ratio: float = 0.20
    skip_missing_files: bool = True

    sample_rate: int = 16000  # AST / paper protocol
    # CLAP feature extractor (laion/clap-htsat-fused) hard-requires 48 kHz;
    # dataset resamples CLAP audio to clap_sample_rate independently.
    clap_sample_rate: int = 48000
    audio_seconds: float = 0.8
    image_size: int = 224

    epochs: int = 50
    batch_size: int = 4
    # Default 0: multi-worker + CLAP/HF feature extractors is unstable on Kaggle.
    num_workers: int = 0
    lr: float = 1e-4
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.0

    d_model: int = 256
    nhead: int = 4
    num_fusion_layers: int = 2
    dim_feedforward: int = 512
    fusion_dropout: float = 0.1
    mlp_hidden: int = 256

    ast_model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    clap_model_id: str = "laion/clap-htsat-fused"
    vit_model_id: str = "google/vit-base-patch16-224"

    amp: bool = True
    log_every: int = 50
    early_stop_patience: int | None = 10
    force_rerun: bool = False
    run_smoke_batches: int = 0

    device: str = field(default_factory=_default_device)

    def apply_env_overrides(self) -> None:
        if os.environ.get("PAPER_SMOKE", "0") == "1":
            self.epochs = 1
            self.run_smoke_batches = 20
            self.early_stop_patience = None
        if os.environ.get("PAPER_FORCE_RERUN", "0") == "1":
            self.force_rerun = True
        if os.environ.get("PAPER_EPOCHS"):
            self.epochs = int(os.environ["PAPER_EPOCHS"])
        if os.environ.get("PAPER_BATCH_SIZE"):
            self.batch_size = int(os.environ["PAPER_BATCH_SIZE"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def default_config() -> PaperConfig:
    cfg = PaperConfig()
    cfg.apply_env_overrides()
    return cfg
