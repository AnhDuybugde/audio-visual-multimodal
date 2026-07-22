"""Segment / group pooling utilities."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def group_keys(files: pd.Series | np.ndarray, strip_regex: str) -> np.ndarray:
    s = pd.Series(files).astype(str)
    return s.str.replace(strip_regex, "", regex=True).to_numpy()


def pool_mean(
    keys: np.ndarray,
    x: np.ndarray,
    y: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Mean-pool rows that share the same key.

    Returns
    -------
    unique_keys, inverse, X_pooled, y_pooled
        inverse maps each original row → pooled index.
    """
    u, inv = np.unique(keys, return_inverse=True)
    px = np.vstack([x[inv == i].mean(0) for i in range(len(u))]).astype(np.float32)
    py = None
    if y is not None:
        y = np.asarray(y)
        py = np.array([y[inv == i][0] for i in range(len(u))], dtype=np.int64)
    return u, inv, px, py


def expand_to_rows(pooled: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    """Broadcast segment-level pred/proba back to window rows."""
    return pooled[inverse]
