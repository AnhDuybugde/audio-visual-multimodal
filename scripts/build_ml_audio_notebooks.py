#!/usr/bin/env python3
"""Generate machine-learning-audio notebooks (00 shared ML setup + per-model + aggregate).

Embeds src/paper (splits) + src/ml_audio so Kaggle runs without cloning the repo.

Notebook 00 is named ``00_shared_ml_setup.ipynb`` (not reimplement's ``00_shared_setup``).
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "notebook" / "machine-learning-audio"

MODEL_NOTEBOOKS = [
    ("01", "lr", "Logistic Regression"),
    ("02", "svm", "SVM"),
    ("03", "et", "Extra Trees"),
    ("04", "rf", "Random Forest"),
    ("05", "xgb", "XGBoost"),
    ("06", "knn", "KNN"),
    ("07", "lgbm", "LightGBM"),
]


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


def write(path: Path, cells: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(nb(cells), f, ensure_ascii=False, indent=1)
    print("wrote", path, "cells=", len(cells), "bytes=", path.stat().st_size)


def collect_package_b64() -> dict[str, str]:
    files: dict[str, str] = {}
    src_init = PROJECT / "src" / "__init__.py"
    if src_init.is_file():
        files["src/__init__.py"] = base64.b64encode(src_init.read_bytes()).decode("ascii")
    else:
        files["src/__init__.py"] = base64.b64encode(b'"""src package."""\n').decode("ascii")

    for sub in ("paper", "ml_audio"):
        root = PROJECT / "src" / sub
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(PROJECT).as_posix()
            files[rel] = base64.b64encode(path.read_bytes()).decode("ascii")
    if len(files) < 10:
        raise RuntimeError(f"Expected many package files, got {list(files)}")
    return files


def build_bootstrap() -> str:
    pkg = collect_package_b64()
    pkg_json = json.dumps(pkg, separators=(",", ":"))
    pkg_hash = hashlib.sha256(pkg_json.encode("utf-8")).hexdigest()[:12]
    return f'''
# --- bootstrap: always materialize embedded src/paper + src/ml_audio ---
from __future__ import annotations

import base64
import importlib
import json
import sys
from pathlib import Path

_EMBEDDED_PKG = json.loads({pkg_json!r})
_EMBEDDED_HASH = {pkg_hash!r}


def _has_pkg(root: Path) -> bool:
    return (root / "src" / "ml_audio" / "protocol.py").is_file() and (
        root / "src" / "paper" / "splits.py"
    ).is_file()


def _materialize(dest: Path) -> Path:
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for rel, b64 in _EMBEDDED_PKG.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(b64))
    (dest / "src" / "ml_audio" / ".embed_hash").write_text(
        _EMBEDDED_HASH + "\\n", encoding="utf-8"
    )
    if not _has_pkg(dest):
        raise RuntimeError(f"Failed to materialize package at {{dest}}")
    return dest


_dest = (
    Path("/kaggle/working/_av_paper_repo")
    if Path("/kaggle/working").is_dir()
    else Path.cwd() / "_av_paper_repo"
)
print(f"[bootstrap] materializing paper+ml_audio (hash={{_EMBEDDED_HASH}}) -> {{_dest}}")
ROOT = _materialize(_dest)

for _k in list(sys.modules):
    if _k == "src" or _k.startswith("src."):
        del sys.modules[_k]

if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
importlib.invalidate_caches()

print("PROJECT_ROOT =", ROOT)
print("embed_hash  =", _EMBEDDED_HASH)
'''


SETUP = r'''
from src.ml_audio.protocol import default_ml_config, resolve_ml_paths, set_ml_seed
from src.ml_audio.features import features_ready

paths = resolve_ml_paths()
paths.ensure()
cfg = default_ml_config()
set_ml_seed(cfg.seed)

print("DATA_ROOT   :", paths.paper.data_root)
print("PAPER_SPLITS:", paths.paper.splits_dir)
print("ML_OUTPUT   :", paths.output_dir)
print("FEATURES    :", paths.features_dir)
print("FEAT_SOURCE :", paths.features_source)
print("FEATURES_OK :", features_ready(paths))
print("RUNS        :", paths.runs_dir)
print("NB00_INPUT  :", getattr(paths.paper, "nb00_input", None))
print("seed        :", cfg.seed, "| n_search_iter:", cfg.n_search_iter)
print("n_dims      :", f"[{cfg.n_dims_min}, {cfg.n_dims_max}]")
print("force_rerun :", cfg.force_rerun, "| smoke:", cfg.smoke)
if not features_ready(paths):
    print(
        "[hint] Feature cache not found. On Kaggle: run 00_shared_ml_setup fully, "
        "then Add Input → Notebook Output of that 00 run into this notebook."
    )
cfg.save(paths.output_dir / "shared_ml_config.json")
'''


# Distinct from notebook/reimplement/00_shared_setup.ipynb
SHARED_ML_SETUP = "00_shared_ml_setup.ipynb"


def make_00(bootstrap: str) -> None:
    cells = [
        md(
            f"""# 00 — Shared Machine Learning setup

**Branch:** classical ML audio (`machine-learning-audio/`), **not** paper reimplement.  
**Data:** same Kaggle dataset as paper reimplement.  
**Splits:** same segment-level protocol (`src.paper.splits`, seed=42, val=20%, robot=test).  
**This notebook:** create/reuse splits + extract audio features once.

| Feature | Description |
| ------- | ----------- |
| `fft` | log magnitude of real FFT |
| `stft` | log STFT mean/std/max over time |
| `mfcc` | MFCC + Δ + ΔΔ (mean/std/max) |
| `mfcc_stft` | concat MFCC and STFT |

Outputs under `ml_audio/features/<type>/{{train,val,test}}.npz`.

Then run model notebooks `01`–`07` in parallel (CPU is enough).

File: `{SHARED_ML_SETUP}`
"""
        ),
        code(
            "# %pip install -q librosa soundfile scikit-learn matplotlib seaborn tqdm pandas xgboost lightgbm"
        ),
        code(bootstrap),
        code(SETUP),
        code(
            r'''
from src.paper.splits import create_fixed_splits, splits_ready, load_splits
from src.paper.protocol import default_config as paper_default_config
from src.ml_audio.features import extract_and_cache_features, features_ready, FEATURE_TYPES
import pandas as pd

# --- same splits as reimplement ---
paper_cfg = paper_default_config()
paper_cfg.seed = cfg.seed
if splits_ready(paths.paper) and not cfg.force_rerun:
    print("Splits already exist — reusing.")
    print((paths.paper.splits_dir / "SPLIT_READY.json").read_text(encoding="utf-8")[:800])
else:
    meta = create_fixed_splits(paths.paper, paper_cfg)
    print("Created splits:", meta)

train_df, val_df, test_df = load_splits(paths.paper)
print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
print(pd.read_csv(paths.paper.splits_dir / "summary_samples_by_class.csv").to_string(index=False))

# --- extract all audio features once ---
summary = extract_and_cache_features(
    paths, cfg, train_df, val_df, test_df,
    feature_types=FEATURE_TYPES,
    force=cfg.force_rerun,
)
print("\nFeature readiness:", {f: features_ready(paths, f) for f in FEATURE_TYPES})
print("\nReady. Launch model notebooks 01–07 (LR/SVM/ET/RF/XGB/KNN/LGBM).")
'''
        ),
    ]
    write(OUT / SHARED_ML_SETUP, cells)
    # remove old name if present (rename migration)
    old = OUT / "00_shared_setup.ipynb"
    if old.is_file():
        old.unlink()
        print("removed old", old)


def make_model(num: str, model_id: str, title: str, bootstrap: str) -> None:
    cells = [
        md(
            f"""# {num} — {title} (`{model_id}`)

Audio-only classical ML. For each feature type (`fft`, `stft`, `mfcc`, `mfcc_stft`):

1. **Random search** (~40 trials): PCA dim ∈ **[80, 240]** + model hyperparameters  
2. Select by **val macro multiclass F1**  
3. Evaluate train / val / **robot test** (multiclass + ambient-vs-contact binary)  
4. Save search history, confusion matrices, predictions, best config

**Prereq:** `{SHARED_ML_SETUP}` (splits + feature cache).

Env:
```text
ML_SMOKE=1          # tiny subset + 3 search trials
ML_FORCE_RERUN=1    # redo even if DONE
ML_N_SEARCH=20      # override search budget
```
"""
        ),
        code(
            "# %pip install -q librosa soundfile scikit-learn matplotlib seaborn tqdm pandas xgboost lightgbm"
        ),
        code(bootstrap),
        code(SETUP),
        code(
            f'''
from src.ml_audio.features import features_ready, features_missing_hint
from src.ml_audio.train import run_model_notebook

assert features_ready(paths), features_missing_hint(paths)

MODEL_ID = "{model_id}"
results = run_model_notebook(MODEL_ID, paths, cfg)
print("\\nFinished", MODEL_ID, "n_results=", len(results))
'''
        ),
    ]
    write(OUT / f"{num}_{model_id}.ipynb", cells)


def make_08(bootstrap: str) -> None:
    cells = [
        md(
            """# 08 — Aggregate ML audio tables

Run after model notebooks finish (partial OK — missing rows marked).

Writes under `ml_audio/tables/`:
- `all_runs_raw.csv`
- `table_multiclass_f1.csv`
- `table_binary_f1.csv`
- `best_per_model.csv`
- `report.md`
"""
        ),
        code(bootstrap),
        code(SETUP),
        code(
            r'''
from src.ml_audio.aggregate import build_tables

df, t_multi, t_bin = build_tables(paths)
print("=== Test multiclass macro-F1 ===")
print(t_multi.to_string(index=False) if len(t_multi) else "(empty)")
print("\n=== Test binary F1 ===")
print(t_bin.to_string(index=False) if len(t_bin) else "(empty)")
print("\nSaved under", paths.tables_dir)
'''
        ),
    ]
    write(OUT / "08_aggregate.ipynb", cells)


def make_readme() -> None:
    text = """# Machine-learning audio (classical)

Audio-only classical ML branch. Same **dataset** and **segment-level splits** as
`notebook/reimplement/` (paper DL tables).

## Layout

| Notebook | Model |
| -------- | ----- |
| `00_shared_ml_setup.ipynb` | **Shared ML setup** — splits + feature cache (FFT/STFT/MFCC/MFCC+STFT) |
| `01_lr.ipynb` | Logistic Regression |
| `02_svm.ipynb` | SVM |
| `03_et.ipynb` | Extra Trees |
| `04_rf.ipynb` | Random Forest |
| `05_xgb.ipynb` | XGBoost |
| `06_knn.ipynb` | KNN |
| `07_lgbm.ipynb` | LightGBM |
| `08_aggregate.ipynb` | Tables + report |

> Note: this is **not** `notebook/reimplement/00_shared_setup.ipynb` (paper DL splits only).

## Protocol

- Train/val: hand-held probe, **segment-level** stratified split (seed=42, 20% val)
- Test: robot (zero-shot domain)
- Audio: 16 kHz, 0.8 s windows
- Dim search: **random search** PCA `n_components ∈ [80, 240]` + model HPs
- Selection metric: val macro multiclass F1
- Metrics: multiclass macro P/R/F1 + binary ambient-vs-contact

## Kaggle

**Important:** each notebook session has its own `/kaggle/working`.  
Features written by `00` live only in **that** session unless you attach the output.

1. Attach dataset `duyem54/visual-audio` (or your path)
2. Run `00_shared_ml_setup` **to the end** (must print `FEATURES_READY -> ...`)
3. In each of `01`–`07`:
   - **Add Input → Notebook Output** → select the finished `00_shared_ml_setup` run  
   - Then run bootstrap → setup → train  
   - Setup should print `FEATURES_OK : True` and `FEATURES : /kaggle/input/.../features`
4. Run `08_aggregate` (attach model notebook outputs if runs are not local)

Optional: attach reimplement `00-shared-setup` so **splits** are reused  
(`/kaggle/input/notebooks/duyem54/00-shared-setup`).  
That alone does **not** provide ML features — still need `00_shared_ml_setup` output.

## Env

```text
ML_SMOKE=1
ML_FORCE_RERUN=1
ML_N_SEARCH=40
```

## Outputs

```text
/kaggle/working/ml_audio/
  features/<fft|stft|mfcc|mfcc_stft>/{train,val,test}.npz
  runs/<model>/<feat>/
    search_history.csv
    best_config.json
    *_metrics.json
    *_predictions.csv
    *_cm_*.png
    model.joblib
    DONE.json
  tables/
```

Regenerate notebooks:

```bash
python scripts/build_ml_audio_notebooks.py
```
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")
    print("wrote", OUT / "README.md")


def main() -> None:
    bootstrap = build_bootstrap()
    print(f"bootstrap chars ≈ {len(bootstrap)}")
    make_00(bootstrap)
    for num, mid, title in MODEL_NOTEBOOKS:
        make_model(num, mid, title, bootstrap)
    make_08(bootstrap)
    make_readme()
    # top-level notebook index
    index = PROJECT / "notebook" / "README.md"
    index.write_text(
        """# Notebooks

| Folder | Purpose |
| ------ | ------- |
| [`reimplement/`](reimplement/) | Paper DL reproduction (Table I/II), notebooks 00–06 |
| [`machine-learning-audio/`](machine-learning-audio/) | Classical audio ML (FFT/STFT/MFCC + LR/SVM/ET/RF/XGB/KNN/LGBM) |

Both branches share the **same dataset** and **segment-level split protocol**.
""",
        encoding="utf-8",
    )
    print("wrote", index)


if __name__ == "__main__":
    main()
