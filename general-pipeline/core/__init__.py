"""General multimodal pipeline core (schema-agnostic)."""

from .artifacts import ArtifactStore
from .fusion_spec import FusionSpec
from .metrics import metrics_from_y_pred
from .paths import pipeline_root, project_root, resolve_path
from .schema import DatasetSchema, SplitProtocol, load_recipe

__all__ = [
    "ArtifactStore",
    "DatasetSchema",
    "FusionSpec",
    "SplitProtocol",
    "load_recipe",
    "metrics_from_y_pred",
    "pipeline_root",
    "project_root",
    "resolve_path",
]
