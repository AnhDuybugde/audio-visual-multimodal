"""Shared paper-reproduction protocol (fair multi-notebook runs).

Import submodules directly, e.g.::

    from src.paper.protocol import resolve_paths
    from src.paper.train_loop import run_group

Keep this package init lightweight (no heavy deps) so bootstrap can import safely.
"""

__all__ = [
    "EXPERIMENTS",
    "GROUP_TO_EXPERIMENTS",
    "get_experiments_for_group",
    "PaperConfig",
    "resolve_paths",
    "set_seed",
]


def __getattr__(name: str):
    # lazy re-exports
    if name in {"PaperConfig", "resolve_paths", "set_seed"}:
        from . import protocol as _protocol

        return getattr(_protocol, name)
    if name in {"EXPERIMENTS", "GROUP_TO_EXPERIMENTS", "get_experiments_for_group"}:
        from . import experiments as _experiments

        return getattr(_experiments, name)
    raise AttributeError(name)
