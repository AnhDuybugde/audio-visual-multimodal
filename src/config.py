"""Paths and constants for the audio-visual contact dataset."""

from __future__ import annotations

from pathlib import Path

# Project root = parent of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Official public splits (paper: hand-held probe = train, robot probe = test)
SPLIT_DIRS = {
    "train": DATASET_ROOT / "audio_visual_dataset_default",
    "test": DATASET_ROOT / "audio_visual_dataset_robo_default",
}

CSV_NAME = "dataset.csv"

# Four contact classes (paper Sec. IV / abstract)
CLASSES = ("ambient", "leaf", "twig", "trunk")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

# Filename window-label tokens (contact event vs no-contact interval)
WINDOW_LABELS = ("ambient", "contact")
