"""Experiment registry matching paper Table I / II rows.

Grouping (for multi-GPU, not too fine-grained):
  01 image_vit   → image_vit_scratch, image_vit_pretrained
  02 audio_ast   → audio_ast_scratch, audio_ast_pretrained
  03 audio_clap  → audio_clap_scratch, audio_clap_pretrained
  04 audio_dual  → audio_dual_scratch, audio_dual_pretrained
  05 av_fusion   → av_dual_scratch, av_dual_pretrained

Each notebook runs its 2 variants sequentially on one GPU.
Launch notebooks 01–05 in parallel on 5 GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Modality = Literal["image", "audio_ast", "audio_clap", "audio_dual", "av_dual"]


@dataclass(frozen=True)
class Experiment:
    exp_id: str
    group: str
    modality_label: str  # paper Table "Modality" column
    pretrained: bool
    modalities: tuple[str, ...]  # subset of {"ast", "clap", "vit"}
    # paper table row order (multiclass table)
    table_order: int


EXPERIMENTS: list[Experiment] = [
    Experiment(
        "image_vit_scratch",
        "01_image_vit",
        "Image-only ViT",
        False,
        ("vit",),
        0,
    ),
    Experiment(
        "image_vit_pretrained",
        "01_image_vit",
        "Image-only ViT",
        True,
        ("vit",),
        1,
    ),
    Experiment(
        "audio_ast_scratch",
        "02_audio_ast",
        "Audio-only AST",
        False,
        ("ast",),
        2,
    ),
    Experiment(
        "audio_ast_pretrained",
        "02_audio_ast",
        "Audio-only AST",
        True,
        ("ast",),
        3,
    ),
    Experiment(
        "audio_clap_scratch",
        "03_audio_clap",
        "Audio-only CLAP",
        False,
        ("clap",),
        4,
    ),
    Experiment(
        "audio_clap_pretrained",
        "03_audio_clap",
        "Audio-only CLAP",
        True,
        ("clap",),
        5,
    ),
    Experiment(
        "audio_dual_scratch",
        "04_audio_dual",
        "Audio-only DualAudio",
        False,
        ("ast", "clap"),
        6,
    ),
    Experiment(
        "audio_dual_pretrained",
        "04_audio_dual",
        "Audio-only DualAudio",
        True,
        ("ast", "clap"),
        7,
    ),
    Experiment(
        "av_dual_scratch",
        "05_av_fusion",
        "Audio-image DualAudio",
        False,
        ("ast", "clap", "vit"),
        8,
    ),
    Experiment(
        "av_dual_pretrained",
        "05_av_fusion",
        "Audio-image DualAudio",
        True,
        ("ast", "clap", "vit"),
        9,
    ),
]

GROUP_TO_EXPERIMENTS: dict[str, list[Experiment]] = {}
for e in EXPERIMENTS:
    GROUP_TO_EXPERIMENTS.setdefault(e.group, []).append(e)

# Paper reference numbers (Table I multiclass / Table II binary)
PAPER_TABLE_I = {
    ("Image-only ViT", False): {"f1": 0.21, "precision": 0.19, "recall": 0.25},
    ("Image-only ViT", True): {"f1": 0.35, "precision": 0.45, "recall": 0.37},
    ("Audio-only AST", False): {"f1": 0.49, "precision": 0.50, "recall": 0.51},
    ("Audio-only AST", True): {"f1": 0.52, "precision": 0.59, "recall": 0.56},
    ("Audio-only CLAP", False): {"f1": 0.17, "precision": 0.18, "recall": 0.19},
    ("Audio-only CLAP", True): {"f1": 0.35, "precision": 0.34, "recall": 0.36},
    ("Audio-only DualAudio", False): {"f1": 0.46, "precision": 0.52, "recall": 0.48},
    ("Audio-only DualAudio", True): {"f1": 0.53, "precision": 0.50, "recall": 0.49},
    ("Audio-image DualAudio", False): {"f1": 0.52, "precision": 0.51, "recall": 0.53},
    ("Audio-image DualAudio", True): {"f1": 0.74, "precision": 0.75, "recall": 0.73},
}

PAPER_TABLE_II = {
    ("Image-only ViT", False): {"f1": 0.57, "precision": 0.58, "recall": 0.57},
    ("Image-only ViT", True): {"f1": 0.77, "precision": 0.78, "recall": 0.79},
    ("Audio-only AST", False): {"f1": 0.86, "precision": 0.86, "recall": 0.85},
    ("Audio-only AST", True): {"f1": 0.92, "precision": 0.94, "recall": 0.92},
    ("Audio-only CLAP", False): {"f1": 0.30, "precision": 0.31, "recall": 0.31},
    ("Audio-only CLAP", True): {"f1": 0.58, "precision": 0.57, "recall": 0.59},
    ("Audio-only DualAudio", False): {"f1": 0.83, "precision": 0.83, "recall": 0.83},
    ("Audio-only DualAudio", True): {"f1": 0.80, "precision": 0.79, "recall": 0.81},
    ("Audio-image DualAudio", False): {"f1": 0.89, "precision": 0.88, "recall": 0.90},
    ("Audio-image DualAudio", True): {"f1": 0.90, "precision": 0.89, "recall": 0.91},
}


def get_experiments_for_group(group: str) -> list[Experiment]:
    if group not in GROUP_TO_EXPERIMENTS:
        raise KeyError(f"Unknown group {group!r}. Choose from {list(GROUP_TO_EXPERIMENTS)}")
    return list(GROUP_TO_EXPERIMENTS[group])


def get_experiment(exp_id: str) -> Experiment:
    for e in EXPERIMENTS:
        if e.exp_id == exp_id:
            return e
    raise KeyError(exp_id)
