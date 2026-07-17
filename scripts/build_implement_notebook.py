#!/usr/bin/env python3
"""Generate notebook/implement-paper.ipynb (stdlib only)."""

from __future__ import annotations

import json
from pathlib import Path


def md(source: str) -> dict:
    lines = source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(source: str) -> dict:
    lines = source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": lines,
    }


def main() -> None:
    cells: list[dict] = []

    cells.append(
        md(
            """# Implement Paper: Audio-Visual Tree Contact Classification

**Paper:** Spears, Lee, Kantor, Kroemer — *Audio-Visual Contact Classification for Tree Structures in Agriculture* (arXiv:2505.12665)

**Goal:** Re-implement the paper pipeline for Kaggle with:
- correct **segment-level** train/val split (no leakage from overlapping audio windows / related frames)
- robot split as **zero-shot cross-domain test**
- skip missing media paths
- **full diagnostic outputs** for debug & reporting

**Kaggle dataset path:** `/kaggle/input/datasets/duyem54/visual-audio/dataset`
"""
        )
    )

    cells.append(
        md(
            """## 0. Paper vs `summary_paper.md` — validation notes

| Topic | `summary_paper.md` | Paper (exact text / tables) | Verdict for this notebook |
| ----- | ------------------ | --------------------------- | ------------------------- |
| Train/val/test roles | 80% hand-held / 20% hand-held / 100% robot zero-shot | Same protocol (Sec. IV-C, VI) | **Follow summary** |
| Sample counts | ~5840 / ~1460 / ~1200 | Sec. IV-C: **≈7300** train pool, **≈1200** eval; Sec. V: *"trained on approximately **3,500** samples"* (self-contradiction) | Use **all complete public pairs**; report real counts (local release is larger: ~10.6k probe / ~2.2k robot) |
| Optimizer / Loss / Epochs / BS | AdamW / CE / 50 / 4 | Matches Sec. V | **Follow** |
| Audio window / SR / Mel / Image | 0.8s, 16kHz, 128×1024, 224×224 | Matches; also says each interaction "lasting **one second**" in dataset-gen wording | **0.8s + 128×1024** (model section / ablation Fig.10) |
| Backbones | AST + CLAP + ViT-B/16 frozen; train fusion+MLP | Matches Sec. V; AST→768, CLAP(HTSAT/LAION-630K)→512, ViT CLS→768 | **Follow** |
| Target F1 | (not listed) | Abstract/Fig.8: multiclass **0.82**, binary **0.94**; **Table I/II**: multimodal pretrained **0.74** / **0.90** | Report full metrics; treat 0.74/0.90 as table numbers, 0.82/0.94 as abstract/fig |
| Missing in summary | — | Spectral gating; pitch/noise/motor-noise aug; 2 workers; LR **not specified**; fusion depth/heads **not specified** | Document assumptions in CONFIG |
| Split unit | implied sample-level numbers | Not explicit; critical for leakage | **Segment-level stratified 80/20** (validated against data structure) |

### Internal paper inconsistencies (not summary bugs)
1. **≈7300 vs ≈3500** training samples in different sections.
2. **Multiclass F1 0.82 (abstract/Fig.8) vs 0.74 (Table I)** for the fused pretrained model.
3. **Binary F1 0.94 (Fig.8) vs 0.90 (Table II)**.
4. **1.0s** interaction wording vs **0.8s** optimal window.

We implement the **protocol that is consistent across Sec. IV–V and the summary**, with explicit assumptions where the paper is silent.
"""
        )
    )

    cells.append(md("## 1. Environment & configuration"))

    cells.append(
        code(
            r'''# Optional: uncomment on a clean Kaggle session if packages are missing
# %pip install -q transformers timm librosa soundfile scikit-learn matplotlib seaborn tqdm

from __future__ import annotations

import os
import re
import csv
import json
import time
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import librosa
import soundfile as sf
from PIL import Image
from tqdm.auto import tqdm

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Paths: Kaggle first, local fallback
# -----------------------------
KAGGLE_DATA_ROOT = Path("/kaggle/input/datasets/duyem54/visual-audio/dataset")
LOCAL_DATA_ROOT = Path("../dataset")  # when notebook/ is next to project root

if KAGGLE_DATA_ROOT.is_dir():
    DATA_ROOT = KAGGLE_DATA_ROOT
    WORK_ROOT = Path("/kaggle/working")
elif Path("dataset").is_dir():
    DATA_ROOT = Path("dataset").resolve()
    WORK_ROOT = Path("output").resolve()
elif LOCAL_DATA_ROOT.is_dir():
    DATA_ROOT = LOCAL_DATA_ROOT.resolve()
    WORK_ROOT = (Path("..") / "output").resolve()
else:
    raise FileNotFoundError(
        "Cannot find dataset. Expected Kaggle path "
        f"{KAGGLE_DATA_ROOT} or local ./dataset"
    )

OUTPUT_DIR = WORK_ROOT / "paper_impl"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(exist_ok=True)
(OUTPUT_DIR / "checkpoints").mkdir(exist_ok=True)
(OUTPUT_DIR / "predictions").mkdir(exist_ok=True)
(OUTPUT_DIR / "logs").mkdir(exist_ok=True)

SPLIT_DIRS = {
    "probe": DATA_ROOT / "audio_visual_dataset_default",      # hand-held → train/val pool
    "robot": DATA_ROOT / "audio_visual_dataset_robo_default", # zero-shot test
}

CLASSES = ("ambient", "leaf", "twig", "trunk")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

# -----------------------------
# Hyperparameters (paper + explicit assumptions)
# -----------------------------
CONFIG = {
    # data / split
    "seed": 42,
    "val_ratio": 0.20,                 # paper 80:20
    "split_unit": "segment",           # CRITICAL: not sample/window
    "stratify_by": "class",
    "skip_missing_files": True,

    # audio / image (paper Sec. IV–V)
    "sample_rate": 16000,
    "audio_seconds": 0.8,              # 12_800 samples
    "n_mels": 128,
    "target_mel_frames": 1024,         # AST-style 1024 x 128
    "image_size": 224,

    # training (paper Sec. V)
    "epochs": 50,
    "batch_size": 4,
    "num_workers": 2,
    "optimizer": "AdamW",
    "lr": 1e-4,                        # NOT specified in paper — documented assumption
    "weight_decay": 1e-2,
    "max_grad_norm": 1.0,
    "label_smoothing": 0.0,

    # model
    "freeze_backbones": True,
    "d_model": 256,                    # fusion width (not specified in paper)
    "nhead": 4,
    "num_fusion_layers": 2,
    "dim_feedforward": 512,
    "fusion_dropout": 0.1,
    "mlp_hidden": 256,

    # HF model ids (public pretrained weights)
    "ast_model_id": "MIT/ast-finetuned-audioset-10-10-0.4593",
    "clap_model_id": "laion/clap-htsat-fused",
    "vit_model_id": "google/vit-base-patch16-224",

    # runtime
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "amp": True,
    "log_every": 50,
    "early_stop_patience": 10,         # paper does not specify; set None to disable
    "run_smoke_batches": 0,            # set >0 for quick pipeline test
}

# Optional quick smoke: set env PAPER_SMOKE=1
if os.environ.get("PAPER_SMOKE", "0") == "1":
    CONFIG["epochs"] = 1
    CONFIG["run_smoke_batches"] = 20
    CONFIG["early_stop_patience"] = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(CONFIG["seed"])

print("DATA_ROOT :", DATA_ROOT)
print("OUTPUT_DIR:", OUTPUT_DIR)
print("DEVICE    :", CONFIG["device"])
print(
    "CUDA      :",
    torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
)

with open(OUTPUT_DIR / "config.json", "w", encoding="utf-8") as f:
    json.dump(CONFIG, f, indent=2)
print("Wrote", OUTPUT_DIR / "config.json")
'''
        )
    )

    cells.append(md("## 2. Parse filenames & load CSV (skip missing media)"))

    cells.append(
        code(
            r'''FILENAME_RE = re.compile(
    r"^(?P<prefix>.+)"
    r"_segment_(?P<segment_id>\d+)"
    r"_window_(?P<window_id>\d+)"
    r"_(?P<window_label>ambient|contact)"
    r"\.(?P<ext>wav|jpg|jpeg|png)$",
    re.IGNORECASE,
)


@dataclass
class SampleRow:
    domain: str                 # probe | robot
    audio_rel: str
    image_rel: str
    category: str
    prefix: str
    segment_id: int
    window_id: int
    window_label: str
    root: Path
    audio_exists: bool
    image_exists: bool

    @property
    def segment_key(self) -> str:
        return f"{self.domain}::{self.prefix}::segment_{self.segment_id}"

    @property
    def audio_path(self) -> Path:
        return self.root / self.audio_rel

    @property
    def image_path(self) -> Path:
        return self.root / self.image_rel

    @property
    def is_complete(self) -> bool:
        return self.audio_exists and self.image_exists


def parse_name(path_like: str) -> dict:
    name = Path(path_like).name
    m = FILENAME_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognized filename: {name}")
    return {
        "prefix": m.group("prefix"),
        "segment_id": int(m.group("segment_id")),
        "window_id": int(m.group("window_id")),
        "window_label": m.group("window_label").lower(),
    }


def load_domain_csv(domain: str, root: Path) -> Tuple[List[SampleRow], List[dict]]:
    csv_path = root / "dataset.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    rows: List[SampleRow] = []
    issues: List[dict] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"audio_file", "image_file", "category"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Bad columns in {csv_path}: {reader.fieldnames}")
        for i, r in enumerate(reader):
            cat = r["category"].strip().lower()
            if cat not in CLASS_TO_IDX:
                issues.append(
                    {
                        "domain": domain,
                        "row": i,
                        "issue": "unknown_category",
                        "category": cat,
                    }
                )
                continue
            try:
                meta_a = parse_name(r["audio_file"])
                meta_i = parse_name(r["image_file"])
            except ValueError as e:
                issues.append(
                    {
                        "domain": domain,
                        "row": i,
                        "issue": "parse_fail",
                        "detail": str(e),
                    }
                )
                continue
            if (
                meta_a["prefix"] != meta_i["prefix"]
                or meta_a["segment_id"] != meta_i["segment_id"]
                or meta_a["window_id"] != meta_i["window_id"]
            ):
                issues.append(
                    {
                        "domain": domain,
                        "row": i,
                        "issue": "audio_image_name_mismatch",
                        "audio": r["audio_file"],
                        "image": r["image_file"],
                    }
                )
            audio_rel = r["audio_file"].replace("\\", "/")
            image_rel = r["image_file"].replace("\\", "/")
            a_ok = (root / audio_rel).is_file()
            i_ok = (root / image_rel).is_file()
            sample = SampleRow(
                domain=domain,
                audio_rel=audio_rel,
                image_rel=image_rel,
                category=cat,
                prefix=meta_a["prefix"],
                segment_id=meta_a["segment_id"],
                window_id=meta_a["window_id"],
                window_label=meta_a["window_label"],
                root=root,
                audio_exists=a_ok,
                image_exists=i_ok,
            )
            if not sample.is_complete:
                issues.append(
                    {
                        "domain": domain,
                        "row": i,
                        "issue": "missing_file",
                        "category": cat,
                        "segment_key": sample.segment_key,
                        "window_id": sample.window_id,
                        "audio_file": audio_rel,
                        "image_file": image_rel,
                        "audio_exists": int(a_ok),
                        "image_exists": int(i_ok),
                    }
                )
            rows.append(sample)
    return rows, issues


probe_rows, probe_issues = load_domain_csv("probe", SPLIT_DIRS["probe"])
robot_rows, robot_issues = load_domain_csv("robot", SPLIT_DIRS["robot"])

all_issues = probe_issues + robot_issues
issues_df = pd.DataFrame(all_issues)
issues_path = OUTPUT_DIR / "data_issues.csv"
issues_df.to_csv(issues_path, index=False)


def summarize_rows(name: str, rows: List[SampleRow]) -> dict:
    complete = [r for r in rows if r.is_complete]
    incomplete = [r for r in rows if not r.is_complete]
    segs = {(r.prefix, r.segment_id) for r in complete}
    by_cls = Counter(r.category for r in complete)
    seg_cls = {}
    for r in complete:
        seg_cls[(r.prefix, r.segment_id)] = r.category
    seg_by_cls = Counter(seg_cls.values())
    return {
        "domain": name,
        "n_csv_rows": len(rows),
        "n_complete_samples": len(complete),
        "n_incomplete_samples": len(incomplete),
        "n_segments": len(segs),
        **{f"samples_{c}": by_cls.get(c, 0) for c in CLASSES},
        **{f"segments_{c}": seg_by_cls.get(c, 0) for c in CLASSES},
    }


summary_rows = [
    summarize_rows("probe", probe_rows),
    summarize_rows("robot", robot_rows),
]
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUTPUT_DIR / "01_raw_data_summary.csv", index=False)

print(summary_df.to_string(index=False))
print(f"\nIssues logged: {len(issues_df)} -> {issues_path}")
if len(issues_df):
    print(issues_df["issue"].value_counts().to_string())
    print(issues_df.head(10).to_string(index=False))
'''
        )
    )

    cells.append(
        md(
            """## 3. Segment-level stratified train / val (probe) + robot test

**Why segment?** Windows of the same `prefix + segment_id` share one physical contact interval. Audio windows can **overlap**; images are different frames of the **same interaction**. Sample-level random split would leak.
"""
        )
    )

    cells.append(
        code(
            r'''@dataclass
class SegmentUnit:
    domain: str
    prefix: str
    segment_id: int
    category: str
    samples: List[SampleRow] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.domain}::{self.prefix}::segment_{self.segment_id}"

    @property
    def n_windows(self) -> int:
        return len(self.samples)


def group_segments(
    rows: List[SampleRow], require_complete: bool = True
) -> List[SegmentUnit]:
    buckets: Dict[Tuple[str, str, int], List[SampleRow]] = defaultdict(list)
    for r in rows:
        if require_complete and not r.is_complete:
            continue
        buckets[(r.domain, r.prefix, r.segment_id)].append(r)
    segments: List[SegmentUnit] = []
    for (domain, prefix, sid), group in sorted(
        buckets.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])
    ):
        group = sorted(group, key=lambda s: s.window_id)
        cats = {s.category for s in group}
        if len(cats) != 1:
            raise ValueError(f"Mixed categories in segment {prefix}::{sid}: {cats}")
        segments.append(
            SegmentUnit(domain, prefix, sid, next(iter(cats)), group)
        )
    return segments


probe_segments = group_segments(
    probe_rows, require_complete=CONFIG["skip_missing_files"]
)
robot_segments = group_segments(
    robot_rows, require_complete=CONFIG["skip_missing_files"]
)

seg_df = pd.DataFrame(
    [
        {
            "segment_key": s.key,
            "domain": s.domain,
            "prefix": s.prefix,
            "segment_id": s.segment_id,
            "class": s.category,
            "n_windows": s.n_windows,
        }
        for s in probe_segments
    ]
)

train_seg_df, val_seg_df = train_test_split(
    seg_df,
    test_size=CONFIG["val_ratio"],
    random_state=CONFIG["seed"],
    stratify=seg_df["class"],
)

train_keys = set(train_seg_df["segment_key"])
val_keys = set(val_seg_df["segment_key"])
assert train_keys.isdisjoint(val_keys)

seg_lookup = {s.key: s for s in probe_segments}
train_segments = [seg_lookup[k] for k in train_seg_df["segment_key"]]
val_segments = [seg_lookup[k] for k in val_seg_df["segment_key"]]
test_segments = robot_segments


def expand(segments: List[SegmentUnit], split_name: str) -> pd.DataFrame:
    recs = []
    for seg in segments:
        for s in seg.samples:
            recs.append(
                {
                    "split": split_name,
                    "domain": s.domain,
                    "class": s.category,
                    "label_idx": CLASS_TO_IDX[s.category],
                    "segment_key": seg.key,
                    "prefix": s.prefix,
                    "segment_id": s.segment_id,
                    "window_id": s.window_id,
                    "window_label": s.window_label,
                    "audio_path": str(s.audio_path),
                    "image_path": str(s.image_path),
                    "audio_rel": s.audio_rel,
                    "image_rel": s.image_rel,
                }
            )
    return pd.DataFrame(recs)


train_df = expand(train_segments, "train")
val_df = expand(val_segments, "val")
test_df = expand(test_segments, "test")

for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    df.to_csv(OUTPUT_DIR / f"02_split_{name}_samples.csv", index=False)

seg_catalog = pd.concat(
    [
        train_seg_df.assign(split="train"),
        val_seg_df.assign(split="val"),
        pd.DataFrame(
            [
                {
                    "segment_key": s.key,
                    "domain": s.domain,
                    "prefix": s.prefix,
                    "segment_id": s.segment_id,
                    "class": s.category,
                    "n_windows": s.n_windows,
                    "split": "test",
                }
                for s in test_segments
            ]
        ),
    ],
    ignore_index=True,
)
seg_catalog.to_csv(OUTPUT_DIR / "02_split_segments_catalog.csv", index=False)


def split_summary(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    if unit == "sample":
        g = df.groupby(["split", "class"]).size().unstack(fill_value=0)
    else:
        g = (
            df.drop_duplicates("segment_key")
            .groupby(["split", "class"])
            .size()
            .unstack(fill_value=0)
        )
    for c in CLASSES:
        if c not in g.columns:
            g[c] = 0
    g = g[list(CLASSES)]
    g["TOTAL"] = g.sum(axis=1)
    return g.reset_index()


all_samples = pd.concat([train_df, val_df, test_df], ignore_index=True)
sample_sum = split_summary(all_samples, "sample")
segment_sum = split_summary(all_samples, "segment")
sample_sum.to_csv(OUTPUT_DIR / "03_split_summary_samples_by_class.csv", index=False)
segment_sum.to_csv(
    OUTPUT_DIR / "03_split_summary_segments_by_class.csv", index=False
)

print("=== SAMPLE counts ===")
print(sample_sum.to_string(index=False))
print("\n=== SEGMENT counts ===")
print(segment_sum.to_string(index=False))
print("\nLeak check: train∩val segments =", len(train_keys & val_keys))
print("Saved split CSVs under", OUTPUT_DIR)
'''
        )
    )

    cells.append(
        md("## 4. Dataset / collate — audio (0.8s @ 16kHz) + image 224")
    )

    cells.append(
        code(
            r'''from transformers import (
    ASTFeatureExtractor,
    ASTModel,
    ClapModel,
    ClapProcessor,
    ViTImageProcessor,
    ViTModel,
)

ast_fe = ASTFeatureExtractor.from_pretrained(CONFIG["ast_model_id"])
clap_processor = ClapProcessor.from_pretrained(CONFIG["clap_model_id"])
vit_processor = ViTImageProcessor.from_pretrained(CONFIG["vit_model_id"])

TARGET_LEN = int(CONFIG["sample_rate"] * CONFIG["audio_seconds"])  # 12800


def load_audio_mono(path: str, sr: int = 16000) -> np.ndarray:
    try:
        wav, file_sr = sf.read(path, always_2d=False)
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if file_sr != sr:
            wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    except Exception:
        wav, _ = librosa.load(path, sr=sr, mono=True)
        wav = wav.astype(np.float32)
    if len(wav) < TARGET_LEN:
        wav = np.pad(wav, (0, TARGET_LEN - len(wav)))
    elif len(wav) > TARGET_LEN:
        wav = wav[:TARGET_LEN]
    return wav


def load_image_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class AVContactDataset(Dataset):
    def __init__(self, df: pd.DataFrame, training: bool = False):
        self.df = df.reset_index(drop=True)
        self.training = training

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        wav = load_audio_mono(row["audio_path"], CONFIG["sample_rate"])
        image = load_image_rgb(row["image_path"])

        if self.training and random.random() < 0.5:
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)

        # Paper: pitch / noise aug (motor-noise reference not shipped in public set)
        if self.training:
            if random.random() < 0.3:
                wav = wav + np.random.randn(*wav.shape).astype(np.float32) * 0.005
            if random.random() < 0.2:
                rate = random.uniform(0.95, 1.05)
                wav_rs = librosa.effects.time_stretch(wav, rate=rate)
                if len(wav_rs) < TARGET_LEN:
                    wav_rs = np.pad(wav_rs, (0, TARGET_LEN - len(wav_rs)))
                wav = wav_rs[:TARGET_LEN].astype(np.float32)

        ast_inputs = ast_fe(
            wav,
            sampling_rate=CONFIG["sample_rate"],
            padding="max_length",
            return_tensors="pt",
        )
        clap_inputs = clap_processor(
            audios=wav,
            sampling_rate=CONFIG["sample_rate"],
            return_tensors="pt",
        )
        vit_inputs = vit_processor(images=image, return_tensors="pt")

        item = {
            "label": int(row["label_idx"]),
            "class_name": row["class"],
            "segment_key": row["segment_key"],
            "split": row["split"],
            "audio_path": row["audio_path"],
            "image_path": row["image_path"],
            "ast_input_values": ast_inputs["input_values"].squeeze(0),
            "vit_pixel_values": vit_inputs["pixel_values"].squeeze(0),
        }
        for k, v in clap_inputs.items():
            if torch.is_tensor(v):
                item[f"clap_{k}"] = (
                    v.squeeze(0) if v.dim() > 0 and v.shape[0] == 1 else v
                )
        return item


def collate_av(batch: List[dict]) -> dict:
    out: Dict[str, Any] = {}
    out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    out["class_names"] = [b["class_name"] for b in batch]
    out["segment_keys"] = [b["segment_key"] for b in batch]
    out["audio_paths"] = [b["audio_path"] for b in batch]
    out["image_paths"] = [b["image_path"] for b in batch]
    out["ast_input_values"] = torch.stack(
        [b["ast_input_values"] for b in batch], dim=0
    )
    out["vit_pixel_values"] = torch.stack(
        [b["vit_pixel_values"] for b in batch], dim=0
    )
    clap_keys = [k for k in batch[0].keys() if k.startswith("clap_")]
    for k in clap_keys:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


train_ds = AVContactDataset(train_df, training=True)
val_ds = AVContactDataset(val_df, training=False)
test_ds = AVContactDataset(test_df, training=False)

loader_kwargs = dict(
    num_workers=CONFIG["num_workers"],
    pin_memory=CONFIG["device"] == "cuda",
    collate_fn=collate_av,
)
if os.name == "nt":
    loader_kwargs["num_workers"] = 0

train_loader = DataLoader(
    train_ds, batch_size=CONFIG["batch_size"], shuffle=True, **loader_kwargs
)
val_loader = DataLoader(
    val_ds, batch_size=CONFIG["batch_size"], shuffle=False, **loader_kwargs
)
test_loader = DataLoader(
    test_ds, batch_size=CONFIG["batch_size"], shuffle=False, **loader_kwargs
)

print(f"Datasets: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
print(
    f"Loaders:  train={len(train_loader)} val={len(val_loader)} "
    f"test={len(test_loader)} batches"
)

_batch = next(
    iter(
        DataLoader(
            val_ds,
            batch_size=2,
            shuffle=False,
            collate_fn=collate_av,
            num_workers=0,
        )
    )
)
print("Batch keys:", sorted(_batch.keys()))
print(
    "AST",
    tuple(_batch["ast_input_values"].shape),
    "ViT",
    tuple(_batch["vit_pixel_values"].shape),
    "y",
    tuple(_batch["labels"].shape),
)
for k, v in _batch.items():
    if k.startswith("clap_") and torch.is_tensor(v):
        print(k, tuple(v.shape))
'''
        )
    )

    cells.append(
        md(
            """## 5. Model — frozen AST + CLAP + ViT, train fusion Transformer + MLP

Paper Sec. V: concatenate embeddings → lightweight transformer encoder → MLP head. Encoders frozen.
"""
        )
    )

    cells.append(
        code(
            r'''class MultimodalContactClassifier(nn.Module):
    """AST (768) + CLAP (512) + ViT (768) → token fusion transformer → MLP (4 classes)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.ast = ASTModel.from_pretrained(cfg["ast_model_id"])
        self.clap = ClapModel.from_pretrained(cfg["clap_model_id"])
        self.vit = ViTModel.from_pretrained(cfg["vit_model_id"])

        ast_dim = self.ast.config.hidden_size
        if hasattr(self.clap.config, "projection_dim"):
            clap_dim = self.clap.config.projection_dim
        else:
            clap_dim = 512
        vit_dim = self.vit.config.hidden_size

        d = cfg["d_model"]
        self.ast_proj = nn.Linear(ast_dim, d)
        self.clap_proj = nn.Linear(clap_dim, d)
        self.vit_proj = nn.Linear(vit_dim, d)
        self.modality_emb = nn.Parameter(torch.randn(3, d) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg["nhead"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["fusion_dropout"],
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(
            enc_layer, num_layers=cfg["num_fusion_layers"]
        )
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d, cfg["mlp_hidden"]),
            nn.GELU(),
            nn.Dropout(cfg["fusion_dropout"]),
            nn.Linear(cfg["mlp_hidden"], len(CLASSES)),
        )

        if cfg["freeze_backbones"]:
            for m in (self.ast, self.clap, self.vit):
                for p in m.parameters():
                    p.requires_grad = False
            self.ast.eval()
            self.clap.eval()
            self.vit.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg["freeze_backbones"]:
            self.ast.eval()
            self.clap.eval()
            self.vit.eval()
        return self

    def _encode_ast(self, input_values: torch.Tensor) -> torch.Tensor:
        out = self.ast(input_values=input_values)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out.last_hidden_state[:, 0]

    def _encode_clap(self, batch: dict) -> torch.Tensor:
        kwargs = {}
        if "clap_input_features" in batch:
            kwargs["input_features"] = batch["clap_input_features"]
        if "clap_is_longer" in batch:
            kwargs["is_longer"] = batch["clap_is_longer"]
        try:
            emb = self.clap.get_audio_features(**kwargs)
        except Exception:
            out = self.clap.audio_model(**kwargs)
            emb = (
                out.pooler_output
                if hasattr(out, "pooler_output")
                else out.last_hidden_state.mean(1)
            )
            if hasattr(self.clap, "audio_projection"):
                emb = self.clap.audio_projection(emb)
        return emb

    def _encode_vit(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vit(pixel_values=pixel_values)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out.last_hidden_state[:, 0]

    def forward(self, batch: dict) -> torch.Tensor:
        if self.cfg["freeze_backbones"]:
            with torch.no_grad():
                z_ast = self._encode_ast(batch["ast_input_values"])
                z_clap = self._encode_clap(batch)
                z_vit = self._encode_vit(batch["vit_pixel_values"])
        else:
            z_ast = self._encode_ast(batch["ast_input_values"])
            z_clap = self._encode_clap(batch)
            z_vit = self._encode_vit(batch["vit_pixel_values"])

        t_ast = self.ast_proj(z_ast.float()) + self.modality_emb[0]
        t_clap = self.clap_proj(z_clap.float()) + self.modality_emb[1]
        t_vit = self.vit_proj(z_vit.float()) + self.modality_emb[2]
        tokens = torch.stack([t_ast, t_clap, t_vit], dim=1)  # (B, 3, d)
        fused = self.fusion(tokens)
        pooled = self.norm(fused.mean(dim=1))
        return self.head(pooled)


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


device = torch.device(CONFIG["device"])
model = MultimodalContactClassifier(CONFIG).to(device)
param_stats = count_params(model)
print("Params:", param_stats)
with open(OUTPUT_DIR / "model_param_stats.json", "w") as f:
    json.dump(param_stats, f, indent=2)

trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
pd.DataFrame({"trainable_param": trainable_names}).to_csv(
    OUTPUT_DIR / "model_trainable_parameters.csv", index=False
)
print("Trainable tensors:", len(trainable_names))
print(trainable_names[:20], "...")
'''
        )
    )

    cells.append(md("## 6. Metrics helpers (multiclass + binary) & evaluation"))

    cells.append(
        code(
            r'''def to_binary(y: np.ndarray) -> np.ndarray:
    # ambient (idx 0) -> 0; leaf/twig/trunk -> 1
    return (y != CLASS_TO_IDX["ambient"]).astype(np.int64)


@torch.no_grad()
def run_eval(
    model: nn.Module, loader: DataLoader, max_batches: Optional[int] = None
) -> dict:
    model.eval()
    all_logits, all_labels = [], []
    all_segments, all_audio, all_image = [], [], []
    n_batches = 0
    for batch in tqdm(loader, desc="eval", leave=False):
        labels = batch["labels"].to(device)
        model_batch = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
            if k
            not in {
                "labels",
                "class_names",
                "segment_keys",
                "audio_paths",
                "image_paths",
            }
        }
        logits = model(model_batch)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels.cpu())
        all_segments.extend(batch["segment_keys"])
        all_audio.extend(batch["audio_paths"])
        all_image.extend(batch["image_paths"])
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    logits_t = torch.cat(all_logits, dim=0)
    labels_t = torch.cat(all_labels, dim=0)
    probs = torch.softmax(logits_t, dim=-1).numpy()
    preds = logits_t.argmax(dim=-1).numpy()
    y_true = labels_t.numpy()

    acc = accuracy_score(y_true, preds)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, preds, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, preds, average="weighted", zero_division=0
    )
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(
        y_true,
        preds,
        labels=list(range(len(CLASSES))),
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, preds, labels=list(range(len(CLASSES))))

    yb, pb = to_binary(y_true), to_binary(preds)
    p_bin, r_bin, f_bin, _ = precision_recall_fscore_support(
        yb, pb, average="binary", zero_division=0
    )
    acc_bin = accuracy_score(yb, pb)
    cm_bin = confusion_matrix(yb, pb, labels=[0, 1])
    report = classification_report(
        y_true, preds, target_names=list(CLASSES), digits=4, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "class": list(CLASSES),
            "precision": p_c,
            "recall": r_c,
            "f1": f_c,
            "support": s_c,
        }
    )
    pred_df = pd.DataFrame(
        {
            "segment_key": all_segments,
            "audio_path": all_audio,
            "image_path": all_image,
            "y_true_idx": y_true,
            "y_pred_idx": preds,
            "y_true": [IDX_TO_CLASS[int(i)] for i in y_true],
            "y_pred": [IDX_TO_CLASS[int(i)] for i in preds],
            "correct": (y_true == preds).astype(int),
            **{f"prob_{c}": probs[:, i] for i, c in enumerate(CLASSES)},
        }
    )
    metrics = {
        "n_samples": int(len(y_true)),
        "multiclass_accuracy": float(acc),
        "multiclass_precision_macro": float(p_macro),
        "multiclass_recall_macro": float(r_macro),
        "multiclass_f1_macro": float(f_macro),
        "multiclass_precision_weighted": float(p_w),
        "multiclass_recall_weighted": float(r_w),
        "multiclass_f1_weighted": float(f_w),
        "binary_accuracy": float(acc_bin),
        "binary_precision": float(p_bin),
        "binary_recall": float(r_bin),
        "binary_f1": float(f_bin),
        "confusion_matrix_multiclass": cm.tolist(),
        "confusion_matrix_binary": cm_bin.tolist(),
        "classification_report": report,
    }
    return {
        "metrics": metrics,
        "per_class": per_class,
        "pred_df": pred_df,
        "cm": cm,
        "cm_bin": cm_bin,
    }


def plot_cm(cm: np.ndarray, labels: List[str], title: str, path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_eval_bundle(tag: str, result: dict) -> None:
    m = result["metrics"]
    flat = {k: v for k, v in m.items() if not isinstance(v, (list, dict, str))}
    flat["tag"] = tag
    pd.DataFrame([flat]).to_csv(OUTPUT_DIR / f"metrics_{tag}.csv", index=False)
    result["per_class"].to_csv(
        OUTPUT_DIR / f"metrics_{tag}_per_class.csv", index=False
    )
    result["pred_df"].to_csv(
        OUTPUT_DIR / "predictions" / f"preds_{tag}.csv", index=False
    )
    with open(OUTPUT_DIR / f"metrics_{tag}_full.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    plot_cm(
        np.array(result["cm"]),
        list(CLASSES),
        f"{tag} multiclass CM",
        OUTPUT_DIR / "figures" / f"cm_multiclass_{tag}.png",
    )
    plot_cm(
        np.array(result["cm_bin"]),
        ["ambient", "contact"],
        f"{tag} binary CM",
        OUTPUT_DIR / "figures" / f"cm_binary_{tag}.png",
    )
    print(
        f"[{tag}] macro-F1={m['multiclass_f1_macro']:.4f}  "
        f"binary-F1={m['binary_f1']:.4f}  n={m['n_samples']}"
    )
    print(m["classification_report"])


print("Metric helpers ready.")
'''
        )
    )

    cells.append(
        md(
            """## 7. Train loop (AdamW, CE, batch=4, up to 50 epochs)

Paper: ~3h on RTX 4070; log every epoch on **val (probe)** and finally evaluate **test (robot zero-shot)**.
"""
        )
    )

    cells.append(
        code(
            r'''trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(
    trainable_params,
    lr=CONFIG["lr"],
    weight_decay=CONFIG["weight_decay"],
)
criterion = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
scaler = torch.cuda.amp.GradScaler(
    enabled=(CONFIG["amp"] and device.type == "cuda")
)

history = []
best_val_f1 = -1.0
best_epoch = -1
epochs_no_improve = 0
history_path = OUTPUT_DIR / "logs" / "train_history.csv"


def train_one_epoch(epoch: int, max_batches: Optional[int] = None) -> dict:
    model.train()
    total_loss = 0.0
    n_seen = 0
    correct = 0
    t0 = time.time()
    pbar = tqdm(train_loader, desc=f"train ep{epoch}")
    for step, batch in enumerate(pbar):
        labels = batch["labels"].to(device)
        model_batch = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
            if k
            not in {
                "labels",
                "class_names",
                "segment_keys",
                "audio_paths",
                "image_paths",
            }
        }
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(
            enabled=(CONFIG["amp"] and device.type == "cuda")
        ):
            logits = model(model_batch)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        if CONFIG["max_grad_norm"]:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                trainable_params, CONFIG["max_grad_norm"]
            )
        scaler.step(optimizer)
        scaler.update()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        n_seen += bs
        correct += (logits.argmax(1) == labels).sum().item()
        if step % CONFIG["log_every"] == 0:
            pbar.set_postfix(
                loss=total_loss / max(n_seen, 1), acc=correct / max(n_seen, 1)
            )
        if max_batches is not None and (step + 1) >= max_batches:
            break
    return {
        "epoch": epoch,
        "train_loss": total_loss / max(n_seen, 1),
        "train_acc": correct / max(n_seen, 1),
        "seconds": time.time() - t0,
        "n_samples_seen": n_seen,
    }


print("Starting training...")
print(
    json.dumps(
        {
            k: CONFIG[k]
            for k in [
                "epochs",
                "batch_size",
                "lr",
                "weight_decay",
                "num_workers",
                "audio_seconds",
                "freeze_backbones",
                "d_model",
                "num_fusion_layers",
                "early_stop_patience",
            ]
        },
        indent=2,
    )
)

max_batches = CONFIG["run_smoke_batches"] or None
for epoch in range(1, CONFIG["epochs"] + 1):
    train_stats = train_one_epoch(epoch, max_batches=max_batches)
    val_res = run_eval(model, val_loader, max_batches=max_batches)
    vm = val_res["metrics"]
    row = {
        **train_stats,
        "val_acc": vm["multiclass_accuracy"],
        "val_f1_macro": vm["multiclass_f1_macro"],
        "val_f1_weighted": vm["multiclass_f1_weighted"],
        "val_binary_f1": vm["binary_f1"],
        "lr": optimizer.param_groups[0]["lr"],
    }
    history.append(row)
    pd.DataFrame(history).to_csv(history_path, index=False)

    print(
        f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
        f"train_loss={row['train_loss']:.4f} acc={row['train_acc']:.4f} | "
        f"val_f1_macro={row['val_f1_macro']:.4f} "
        f"val_bin_f1={row['val_binary_f1']:.4f} | "
        f"{row['seconds']:.1f}s"
    )

    # Save trainable / full state
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "config": CONFIG,
            "val_f1_macro": row["val_f1_macro"],
            "classes": CLASSES,
        },
        OUTPUT_DIR / "checkpoints" / "last.pt",
    )

    if row["val_f1_macro"] > best_val_f1:
        best_val_f1 = row["val_f1_macro"]
        best_epoch = epoch
        epochs_no_improve = 0
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "config": CONFIG,
                "val_f1_macro": best_val_f1,
                "classes": CLASSES,
            },
            OUTPUT_DIR / "checkpoints" / "best.pt",
        )
        save_eval_bundle("val_best", val_res)
        print(f"  ✓ new best val macro-F1={best_val_f1:.4f} @ epoch {epoch}")
    else:
        epochs_no_improve += 1
        if (
            CONFIG["early_stop_patience"] is not None
            and epochs_no_improve >= CONFIG["early_stop_patience"]
        ):
            print(
                f"Early stop at epoch {epoch} "
                f"(patience={CONFIG['early_stop_patience']})"
            )
            break

print(f"Best epoch={best_epoch} val_macro_F1={best_val_f1:.4f}")
pd.DataFrame(history).to_csv(history_path, index=False)

hist_df = pd.DataFrame(history)
if len(hist_df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist_df["epoch"], hist_df["train_loss"], label="train_loss")
    ax[0].set_xlabel("epoch")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(hist_df["epoch"], hist_df["train_acc"], label="train_acc")
    ax[1].plot(hist_df["epoch"], hist_df["val_f1_macro"], label="val_f1_macro")
    ax[1].plot(
        hist_df["epoch"], hist_df["val_binary_f1"], label="val_binary_f1"
    )
    ax[1].set_xlabel("epoch")
    ax[1].set_title("Accuracy / F1")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "train_curves.png", dpi=150)
    plt.show()
'''
        )
    )

    cells.append(
        md("## 8. Final test — robot zero-shot (paper primary evaluation)")
    )

    cells.append(
        code(
            r'''best_path = OUTPUT_DIR / "checkpoints" / "best.pt"
if best_path.is_file():
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    print(
        f"Loaded best.pt epoch={ckpt.get('epoch')} "
        f"val_f1={ckpt.get('val_f1_macro')}"
    )
else:
    print("WARNING: best.pt missing — evaluating current weights")

max_batches = CONFIG["run_smoke_batches"] or None

print("\n=== VAL (probe hold-out) ===")
val_final = run_eval(model, val_loader, max_batches=max_batches)
save_eval_bundle("val_final", val_final)

print("\n=== TEST (robot zero-shot) ===")
test_final = run_eval(model, test_loader, max_batches=max_batches)
save_eval_bundle("test_robot_zeroshot", test_final)

paper_ref = pd.DataFrame(
    [
        {
            "source": "paper_table_I_multimodal_pretrained",
            "task": "multiclass",
            "f1": 0.74,
            "precision": 0.75,
            "recall": 0.73,
        },
        {
            "source": "paper_table_II_multimodal_pretrained",
            "task": "binary",
            "f1": 0.90,
            "precision": 0.89,
            "recall": 0.91,
        },
        {
            "source": "paper_abstract_fig8",
            "task": "multiclass",
            "f1": 0.82,
            "precision": None,
            "recall": None,
        },
        {
            "source": "paper_abstract_fig8",
            "task": "binary",
            "f1": 0.94,
            "precision": None,
            "recall": None,
        },
        {
            "source": "this_run_test",
            "task": "multiclass",
            "f1": test_final["metrics"]["multiclass_f1_macro"],
            "precision": test_final["metrics"]["multiclass_precision_macro"],
            "recall": test_final["metrics"]["multiclass_recall_macro"],
        },
        {
            "source": "this_run_test",
            "task": "binary",
            "f1": test_final["metrics"]["binary_f1"],
            "precision": test_final["metrics"]["binary_precision"],
            "recall": test_final["metrics"]["binary_recall"],
        },
    ]
)
paper_ref.to_csv(OUTPUT_DIR / "04_compare_to_paper.csv", index=False)
print(paper_ref.to_string(index=False))
'''
        )
    )

    cells.append(md("## 9. Error analysis exports (debug / report)"))

    cells.append(
        code(
            r'''pred_path = OUTPUT_DIR / "predictions" / "preds_test_robot_zeroshot.csv"
pred = pd.read_csv(pred_path)

err = pred[pred["correct"] == 0].copy()
err.to_csv(
    OUTPUT_DIR / "predictions" / "errors_test_robot_zeroshot.csv", index=False
)

pair = (
    err.groupby(["y_true", "y_pred"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)
pair.to_csv(
    OUTPUT_DIR / "predictions" / "error_confusion_pairs_test.csv", index=False
)

seg_acc = (
    pred.groupby(["segment_key", "y_true"])
    .agg(n=("correct", "size"), n_correct=("correct", "sum"))
    .reset_index()
)
seg_acc["accuracy"] = seg_acc["n_correct"] / seg_acc["n"]
seg_acc = seg_acc.sort_values(["accuracy", "n"])
seg_acc.to_csv(
    OUTPUT_DIR / "predictions" / "segment_accuracy_test.csv", index=False
)

print("Top error pairs:")
print(pair.head(15).to_string(index=False))
print(
    f"\nErrors: {len(err)} / {len(pred)} ({100 * len(err) / max(len(pred), 1):.2f}%)"
)
print("Worst segments:")
print(seg_acc.head(10).to_string(index=False))

manifest = []
for p in sorted(OUTPUT_DIR.rglob("*")):
    if p.is_file():
        manifest.append(
            {
                "path": str(p.relative_to(OUTPUT_DIR)),
                "bytes": p.stat().st_size,
                "suffix": p.suffix,
            }
        )
man_df = pd.DataFrame(manifest)
man_df.to_csv(OUTPUT_DIR / "00_output_manifest.csv", index=False)
print(f"\nWrote {len(man_df)} artifacts under {OUTPUT_DIR}")
print(man_df.to_string(index=False))
'''
        )
    )

    cells.append(
        md(
            """## 10. Output catalog (what to use for report)

| File | Purpose |
| ---- | ------- |
| `config.json` | Full run hyperparams + assumptions |
| `01_raw_data_summary.csv` | Complete vs incomplete sample/segment counts |
| `data_issues.csv` | Missing files / parse issues |
| `02_split_*_samples.csv` | Exact sample membership train/val/test |
| `02_split_segments_catalog.csv` | Segment-level split audit |
| `03_split_summary_*_by_class.csv` | Class balance tables |
| `logs/train_history.csv` | Per-epoch train/val metrics |
| `figures/train_curves.png` | Loss / F1 curves |
| `figures/cm_*.png` | Confusion matrices |
| `metrics_test_robot_zeroshot*.csv/json` | Primary zero-shot numbers |
| `04_compare_to_paper.csv` | Side-by-side vs Table I/II & abstract |
| `predictions/preds_*.csv` | Per-sample probs + correctness |
| `predictions/errors_*.csv` | Only mistakes for qualitative debug |
| `predictions/segment_accuracy_test.csv` | Segment-level reliability |
| `checkpoints/best.pt` | Best val checkpoint |

### Paper targets (reference)
- Table I multimodal pretrained multiclass F1 **0.74**
- Table II binary F1 **0.90**
- Abstract/Fig.8 also report **0.82 / 0.94** (inconsistent within paper)

### Runtime tips (Kaggle)
- GPU recommended (AST+CLAP+ViT frozen still heavy for feature extract).
- Quick smoke: set environment variable `PAPER_SMOKE=1` before running (1 epoch, 20 batches).
- Internet-on is required once to download HF weights (or attach a model dataset).
"""
        )
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
        "cells": cells,
    }

    out = Path(__file__).resolve().parent.parent / "notebook" / "implement-paper.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
