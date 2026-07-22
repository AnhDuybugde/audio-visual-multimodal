"""Path resolution for general-pipeline (no hard-coded machine paths)."""
from __future__ import annotations

import os
from pathlib import Path


def pipeline_root() -> Path:
    """general-pipeline/ directory."""
    return Path(__file__).resolve().parents[1]


def project_root() -> Path:
    """Parent of general-pipeline/ (audio_fusion_v2_only bundle)."""
    env = os.environ.get("TREE_BUNDLE_ROOT") or os.environ.get("AFV2_BUNDLE_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return pipeline_root().parent


def resolve_path(path_str: str | Path, *, base: Path | None = None) -> Path:
    """Resolve relative paths against project_root (or explicit base)."""
    p = Path(path_str)
    if p.is_absolute():
        return p.resolve()
    root = base or project_root()
    return (root / p).resolve()


def default_run_dir(recipe_id: str) -> Path:
    return pipeline_root() / "artifacts" / "runs" / recipe_id
