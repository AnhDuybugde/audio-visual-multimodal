#!/usr/bin/env python3
"""Generate numbered paper-reproduction notebooks (00–06).

Bootstrap embeds src/paper into each notebook so Kaggle runs without
manually attaching the git repo.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT / "src" / "paper"


def md(s: str) -> dict:
    lines = s.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(s: str) -> dict:
    lines = s.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": lines,
    }


def nb(cells: list) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


def collect_package_b64() -> dict[str, str]:
    """Relative path (posix) -> base64 content for all paper package modules."""
    files: dict[str, str] = {}
    # minimal src package marker
    src_init = PROJECT / "src" / "__init__.py"
    if src_init.is_file():
        files["src/__init__.py"] = base64.b64encode(src_init.read_bytes()).decode("ascii")
    else:
        files["src/__init__.py"] = base64.b64encode(b'"""src package."""\n').decode("ascii")

    for path in sorted(PAPER_DIR.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PROJECT).as_posix()
        files[rel] = base64.b64encode(path.read_bytes()).decode("ascii")
    if len(files) < 5:
        raise RuntimeError(f"Expected paper package files, got {list(files)}")
    return files


def build_bootstrap() -> str:
    pkg = collect_package_b64()
    # compact JSON for embedding
    pkg_json = json.dumps(pkg, separators=(",", ":"))
    # fingerprint so we can detect stale packages on disk
    import hashlib

    pkg_hash = hashlib.sha256(pkg_json.encode("utf-8")).hexdigest()[:12]
    return f'''
# --- bootstrap: always materialize THIS notebook's embedded src/paper ---
# Wipe stale /kaggle/working/_av_paper_repo so CLAP/worker fixes always apply.
from __future__ import annotations

import base64
import importlib
import json
import shutil
import sys
from pathlib import Path

# Embedded package (auto-generated from repo at notebook build time).
_EMBEDDED_PKG = json.loads({pkg_json!r})
_EMBEDDED_HASH = {pkg_hash!r}
_EXPECTED_DATASET_VERSION = "2026-03-22-clap48k-workers0-v2"


def _has_paper(root: Path) -> bool:
    return (root / "src" / "paper" / "protocol.py").is_file()


def _materialize_embedded(dest: Path) -> Path:
    dest = dest.resolve()
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    for rel, b64 in _EMBEDDED_PKG.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(b64))
    marker = dest / "src" / "paper" / ".embed_hash"
    marker.write_text(_EMBEDDED_HASH + "\\n", encoding="utf-8")
    if not _has_paper(dest):
        raise RuntimeError(f"Failed to materialize package at {{dest}}")
    return dest


# Always write the package baked into THIS notebook (source of truth).
_dest = (
    Path("/kaggle/working/_av_paper_repo")
    if Path("/kaggle/working").is_dir()
    else Path.cwd() / "_av_paper_repo"
)
print(f"[bootstrap] WIPING + materializing src/paper (hash={{_EMBEDDED_HASH}}) -> {{_dest}}")
ROOT = _materialize_embedded(_dest)

# Drop any previously imported paper modules (stale session / old path).
for _k in list(sys.modules):
    if _k == "src" or _k.startswith("src."):
        del sys.modules[_k]

# Prefer this ROOT over any other path on sys.path
sys.path = [
    p
    for p in sys.path
    if p
    and p != str(ROOT)
    and "_av_paper_repo" not in str(p).replace("\\\\", "/")
]
sys.path.insert(0, str(ROOT))
importlib.invalidate_caches()

# verify package files (deps like numpy/torch load in later cells)
_required = [
    ROOT / "src" / "paper" / "__init__.py",
    ROOT / "src" / "paper" / "protocol.py",
    ROOT / "src" / "paper" / "splits.py",
    ROOT / "src" / "paper" / "train_loop.py",
    ROOT / "src" / "paper" / "dataset.py",
]
_missing = [str(p) for p in _required if not p.is_file()]
if _missing:
    raise FileNotFoundError("Package incomplete, missing: " + ", ".join(_missing))

# Sanity: Paths must expose splits_write_dir (catches bad reloads)
from src.paper.protocol import Paths as _PathsCheck
from src.paper.dataset import PAPER_DATASET_VERSION as _DS_VER
from src.paper.models import ContactClassifier as _CCCheck

if "splits_write_dir" not in getattr(_PathsCheck, "__dataclass_fields__", {{}}):
    raise RuntimeError(
        "Loaded Paths is stale (no splits_write_dir). "
        f"ROOT={{ROOT}} protocol={{ROOT / 'src' / 'paper' / 'protocol.py'}}"
    )
if _DS_VER != _EXPECTED_DATASET_VERSION:
    raise RuntimeError(
        f"Stale dataset.py: got PAPER_DATASET_VERSION={{_DS_VER!r}}, "
        f"expected {{_EXPECTED_DATASET_VERSION!r}}. Re-upload notebooks from notebook/reimplement/."
    )
# transformers v5 CLAP returns BaseModelOutputWithPooling; need unwrap helper
if not hasattr(_CCCheck, "_as_embedding"):
    raise RuntimeError(
        "Stale models.py (missing ContactClassifier._as_embedding). "
        "Re-upload notebook/reimplement/*.ipynb or run KAGGLE_HOTFIX_paste_this_cell.py, "
        "then Restart session."
    )

print("PROJECT_ROOT =", ROOT)
print("sys.path[0]  =", sys.path[0])
print("src/paper   =", ROOT / "src" / "paper")
print("embed_hash  =", _EMBEDDED_HASH)
print("dataset_ver =", _DS_VER)
print("models_fix = _as_embedding OK (CLAP v4/v5)")
'''


SETUP_COMMON = r'''
from src.paper.protocol import default_config, resolve_paths, set_seed
from src.paper.dataset import PAPER_DATASET_VERSION

paths = resolve_paths()
paths.ensure()
cfg = default_config()
# HARD override: multi-worker DataLoader + CLAP crashes on Kaggle ("worker process 0")
cfg.num_workers = 0
set_seed(cfg.seed)
print("DATA_ROOT   :", paths.data_root)
print("OUTPUT_DIR  :", paths.output_dir)
print("SPLITS_DIR  :", paths.splits_dir)
print("SPLITS_WRITE:", getattr(paths, "splits_write_dir", paths.splits_dir))
print("NB00_INPUT  :", getattr(paths, "nb00_input", None))
print("DEVICE      :", cfg.device)
print("num_workers :", cfg.num_workers, "(must be 0)")
print("dataset_ver :", PAPER_DATASET_VERSION)
print("force_rerun :", cfg.force_rerun, "| smoke_batches:", cfg.run_smoke_batches)
cfg.save(paths.output_dir / "shared_config.json")
'''


def write(path: Path, cells: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(nb(cells), f, ensure_ascii=False, indent=1)
    print("wrote", path, "cells=", len(cells), "bytes=", path.stat().st_size)


def make_00(out: Path, bootstrap: str) -> None:
    cells = [
        md(
            """# 00 — Shared setup (run **once**, before 01–05)

Creates **fixed** segment-level train/val/test CSVs used by every experiment notebook.

| Output | Path |
| ------ | ---- |
| Splits | `paper_impl/splits/train_samples.csv` etc. |
| Issues | `paper_impl/splits/data_issues.csv` |
| Config | `paper_impl/shared_config.json` |
| Flag | `paper_impl/splits/SPLIT_READY.json` |

The first code cell **embeds `src/paper`** so this works on Kaggle even without attaching the git repo.
"""
        ),
        code(
            "# %pip install -q transformers librosa soundfile scikit-learn matplotlib seaborn tqdm pandas"
        ),
        code(bootstrap),
        code(SETUP_COMMON),
        code(
            r'''
from src.paper.splits import create_fixed_splits, splits_ready, load_splits
import pandas as pd

if splits_ready(paths) and not cfg.force_rerun:
    print("Splits already exist — loading (set PAPER_FORCE_RERUN=1 to recreate).")
    meta_path = paths.splits_dir / "SPLIT_READY.json"
    print(meta_path.read_text(encoding="utf-8"))
else:
    meta = create_fixed_splits(paths, cfg)
    print("Created splits:", meta)

train_df, val_df, test_df = load_splits(paths)
print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
print(pd.read_csv(paths.splits_dir / "summary_samples_by_class.csv").to_string(index=False))
print(pd.read_csv(paths.splits_dir / "summary_segments_by_class.csv").to_string(index=False))
print("\nReady. Launch notebooks 01–05 in parallel on different GPUs.")
'''
        ),
    ]
    write(out / "00_shared_setup.ipynb", cells)


def make_groups(out: Path, bootstrap: str) -> None:
    specs = [
        (
            "01",
            "01_image_vit",
            "Image-only ViT (Table I/II rows)",
            "| `image_vit_scratch` | Pretrained ✗ |\n| `image_vit_pretrained` | Pretrained ✓ |",
        ),
        (
            "02",
            "02_audio_ast",
            "Audio-only AST",
            "| `audio_ast_scratch` | Pretrained ✗ |\n| `audio_ast_pretrained` | Pretrained ✓ |",
        ),
        (
            "03",
            "03_audio_clap",
            "Audio-only CLAP",
            "| `audio_clap_scratch` | Pretrained ✗ |\n| `audio_clap_pretrained` | Pretrained ✓ |",
        ),
        (
            "04",
            "04_audio_dual",
            "Audio-only DualAudio (AST+CLAP)",
            "| `audio_dual_scratch` | Pretrained ✗ |\n| `audio_dual_pretrained` | Pretrained ✓ |",
        ),
        (
            "05",
            "05_av_fusion",
            "Audio-image DualAudio fusion (main model)",
            "| `av_dual_scratch` | Pretrained ✗ |\n| `av_dual_pretrained` | Pretrained ✓ |",
        ),
    ]
    for num, group, title, desc in specs:
        fname = f"{group}.ipynb"
        cells = [
            md(
                f"""# {num} — {title}

**Group id:** `{group}`

| Experiment | Pretrained |
| ---------- | ---------- |
{desc}

**Prereq:** `00_shared_setup.ipynb` once (writes shared splits).

Bootstrap cell embeds `src/paper` if missing (Kaggle-safe).

**No duplicate:** completed runs under `paper_impl/runs/<exp_id>/` are skipped unless `PAPER_FORCE_RERUN=1`.
"""
            ),
            code(
                "# %pip install -q transformers librosa soundfile scikit-learn matplotlib seaborn tqdm pandas"
            ),
            code(bootstrap),
            code(SETUP_COMMON),
            code(
                r'''
# Guard: refuse stale code that still uses DataLoader workers (CLAP crash pattern)
from src.paper.dataset import PAPER_DATASET_VERSION
assert cfg.num_workers == 0, f"cfg.num_workers={cfg.num_workers} must be 0"
assert "clap48k" in PAPER_DATASET_VERSION and "workers0" in PAPER_DATASET_VERSION, (
    f"Stale dataset {PAPER_DATASET_VERSION!r}. "
    "Factory-reset Kaggle + re-upload notebook/reimplement, or paste "
    "KAGGLE_HOTFIX_paste_this_cell.py before training."
)
print("[guard] OK", PAPER_DATASET_VERSION, "num_workers=", cfg.num_workers)
'''
            ),
            code(
                f'''
from src.paper.splits import splits_ready
from src.paper.train_loop import run_group
from src.paper.experiments import get_experiments_for_group

assert splits_ready(paths), "Run 00_shared_setup.ipynb first!"

GROUP = "{group}"
exps = get_experiments_for_group(GROUP)
print("Will run:")
for e in exps:
    print(f"  - {{e.exp_id}}  pretrained={{e.pretrained}}  mods={{e.modalities}}")

results = run_group(GROUP, paths, cfg)
print("\\n=== Group summary ===")
for r in results:
    print(
        f"{{r.get('exp_id')}}: multi-F1={{r.get('test_multiclass_f1')}} "
        f"bin-F1={{r.get('test_binary_f1')}} status={{r.get('status', 'OK')}}"
    )
'''
            ),
        ]
        write(out / fname, cells)


def make_06(out: Path, bootstrap: str) -> None:
    cells = [
        md(
            """# 06 — Aggregate Table I & Table II

Run **after** notebooks 01–05 finish (partial OK — missing rows marked).

Outputs:
- `paper_impl/tables/table_I_multiclass.csv`
- `paper_impl/tables/table_II_binary.csv`
- `paper_impl/tables/tables_report.md`
- `paper_impl/tables/all_runs_raw.csv`
"""
        ),
        code(bootstrap),
        code(SETUP_COMMON),
        code(
            r'''
from src.paper.aggregate import build_tables

df, t1, t2 = build_tables(paths)
print("=== Table I Multiclass (ours vs paper) ===")
print(t1.to_string(index=False))
print("\n=== Table II Binary (ours vs paper) ===")
print(t2.to_string(index=False))
print("\nSaved under", paths.output_dir / "tables")

miss = []
for _, r in df.iterrows():
    if r.get("status") == "MISSING" or r.get("test_multiclass_f1") is None:
        miss.append(r.get("exp_id"))
print(f"\nMissing / incomplete runs: {len(miss)}")
for m in miss:
    print(" -", m)
'''
        ),
    ]
    write(out / "06_aggregate_tables.ipynb", cells)


def make_readme(out: Path) -> None:
    text = """# Paper reproduction notebooks (parallel-friendly)

## Kaggle path fix

Each notebook **embeds** `src/paper` and auto-writes it to:

`/kaggle/working/_av_paper_repo`

if the repo is not already on disk. You do **not** need to attach the GitHub repo
just to import code (you still need the **audio-visual dataset** input).

## Layout (5 GPUs ideal)

| Notebook | GPU | What it trains |
| -------- | --- | -------------- |
| `00_shared_setup.ipynb` | CPU | Fixed segment splits (once) |
| `01_image_vit.ipynb` | GPU0 | Image ViT scratch + pretrained |
| `02_audio_ast.ipynb` | GPU1 | AST scratch + pretrained |
| `03_audio_clap.ipynb` | GPU2 | CLAP scratch + pretrained |
| `04_audio_dual.ipynb` | GPU3 | DualAudio scratch + pretrained |
| `05_av_fusion.ipynb` | GPU4 | AV fusion scratch + pretrained |
| `06_aggregate_tables.ipynb` | CPU | Table I + II |

## Order

1. Run `00_shared_setup.ipynb`
2. Run `01`–`05` in parallel (different GPU sessions)
3. Run `06_aggregate_tables.ipynb`

## Env

```text
PAPER_SMOKE=1
PAPER_FORCE_RERUN=1
```

## Data path

`/kaggle/input/datasets/duyem54/visual-audio/dataset`
"""
    (out / "README.md").write_text(text, encoding="utf-8")
    print("wrote", out / "README.md")


def main() -> None:
    out = PROJECT / "notebook" / "reimplement"
    bootstrap = build_bootstrap()
    # quick sanity: bootstrap size
    print(f"bootstrap chars ≈ {len(bootstrap)}")
    make_00(out, bootstrap)
    make_groups(out, bootstrap)
    make_06(out, bootstrap)
    make_readme(out)


if __name__ == "__main__":
    main()
