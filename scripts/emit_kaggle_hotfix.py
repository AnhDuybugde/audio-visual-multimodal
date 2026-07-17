#!/usr/bin/env python3
"""Emit a single pasteable Kaggle cell that overwrites critical paper modules."""

from __future__ import annotations

import base64
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "notebook" / "reimplement" / "KAGGLE_HOTFIX_paste_this_cell.py"
FILES = [
    "src/paper/dataset.py",
    "src/paper/train_loop.py",
    "src/paper/models.py",
    "src/paper/protocol.py",
]


def main() -> None:
    mapping: dict[str, str] = {}
    for rel in FILES:
        mapping[rel] = base64.b64encode((PROJECT / rel).read_bytes()).decode("ascii")

    lines = [
        "# === KAGGLE HOTFIX: CLAP 48kHz + num_workers=0 ===",
        "# Paste into a new cell and run BEFORE training (03/04/05).",
        "from __future__ import annotations",
        "import base64",
        "import importlib",
        "import sys",
        "from pathlib import Path",
        "",
        f"_FILES = {mapping!r}",
        "",
        "ROOT = (",
        "    Path('/kaggle/working/_av_paper_repo')",
        "    if Path('/kaggle/working').is_dir()",
        "    else Path.cwd() / '_av_paper_repo'",
        ")",
        "ROOT.mkdir(parents=True, exist_ok=True)",
        "for rel, b64 in _FILES.items():",
        "    path = ROOT / rel",
        "    path.parent.mkdir(parents=True, exist_ok=True)",
        "    path.write_bytes(base64.b64decode(b64))",
        "    print('wrote', path, path.stat().st_size)",
        "",
        "for k in list(sys.modules):",
        "    if k == 'src' or k.startswith('src.'):",
        "        del sys.modules[k]",
        "sys.path = [p for p in sys.path if p and '_av_paper_repo' not in str(p)]",
        "sys.path.insert(0, str(ROOT))",
        "importlib.invalidate_caches()",
        "",
        "from src.paper.dataset import PAPER_DATASET_VERSION",
        "from src.paper.protocol import default_config",
        "print('HOTFIX OK dataset_ver=', PAPER_DATASET_VERSION)",
        "print('default num_workers=', default_config().num_workers)",
        "assert 'clap48k' in PAPER_DATASET_VERSION and 'workers0' in PAPER_DATASET_VERSION",
        "print('Next: re-run paths/cfg setup cell, then run_group.')",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT, "bytes=", OUT.stat().st_size)


if __name__ == "__main__":
    main()
