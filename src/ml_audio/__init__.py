"""Classical ML pipeline on audio-only features (FFT / STFT / MFCC / MFCC+STFT).

Uses the same dataset and segment-level splits as the paper reimplementation.
"""

__all__ = [
    "FEATURE_TYPES",
    "MODEL_SPECS",
    "MLConfig",
    "resolve_ml_paths",
    "run_model_notebook",
]


def __getattr__(name: str):
    if name in {"MLConfig", "resolve_ml_paths"}:
        from . import protocol as _p

        return getattr(_p, name)
    if name == "FEATURE_TYPES":
        from .features import FEATURE_TYPES

        return FEATURE_TYPES
    if name == "MODEL_SPECS":
        from .models import MODEL_SPECS

        return MODEL_SPECS
    if name == "run_model_notebook":
        from .train import run_model_notebook

        return run_model_notebook
    raise AttributeError(name)
