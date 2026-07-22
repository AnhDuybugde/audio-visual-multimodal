"""Multiclass + binary metrics (identical for every experiment)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .protocol import CLASS_TO_IDX, CLASSES, IDX_TO_CLASS


def to_binary(y: np.ndarray) -> np.ndarray:
    return (y != CLASS_TO_IDX["ambient"]).astype(np.int64)


@torch.no_grad()
def run_eval(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> dict:
    model.eval()
    all_logits, all_labels = [], []
    all_segments, all_audio, all_image = [], [], []
    n_batches = 0
    meta_keys = {
        "labels",
        "class_names",
        "segment_keys",
        "audio_paths",
        "image_paths",
    }
    for batch in tqdm(loader, desc="eval", leave=False):
        labels = batch["labels"].to(device)
        model_batch = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
            if k not in meta_keys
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
    cm_bin = confusion_matrix(yb, pb, labels=[0, 1])
    report = classification_report(
        y_true,
        preds,
        labels=list(range(len(CLASSES))),
        target_names=list(CLASSES),
        digits=4,
        zero_division=0,
    )

    metrics = {
        "n_samples": int(len(y_true)),
        "multiclass_accuracy": float(accuracy_score(y_true, preds)),
        "multiclass_precision_macro": float(p_macro),
        "multiclass_recall_macro": float(r_macro),
        "multiclass_f1_macro": float(f_macro),
        "multiclass_precision_weighted": float(p_w),
        "multiclass_recall_weighted": float(r_w),
        "multiclass_f1_weighted": float(f_w),
        "binary_accuracy": float(accuracy_score(yb, pb)),
        "binary_precision": float(p_bin),
        "binary_recall": float(r_bin),
        "binary_f1": float(f_bin),
        "confusion_matrix_multiclass": cm.tolist(),
        "confusion_matrix_binary": cm_bin.tolist(),
        "classification_report": report,
    }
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
    return {
        "metrics": metrics,
        "per_class": per_class,
        "pred_df": pred_df,
        "cm": cm,
        "cm_bin": cm_bin,
    }


def plot_cm(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
    )
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_eval_bundle(run_dir: Path, tag: str, result: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    m = result["metrics"]
    flat = {k: v for k, v in m.items() if not isinstance(v, (list, dict, str))}
    flat["tag"] = tag
    pd.DataFrame([flat]).to_csv(run_dir / f"metrics_{tag}.csv", index=False)
    result["per_class"].to_csv(run_dir / f"metrics_{tag}_per_class.csv", index=False)
    result["pred_df"].to_csv(run_dir / "predictions" / f"preds_{tag}.csv", index=False)
    with (run_dir / f"metrics_{tag}_full.json").open("w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    plot_cm(
        np.array(result["cm"]),
        list(CLASSES),
        f"{tag} multiclass",
        run_dir / "figures" / f"cm_multiclass_{tag}.png",
    )
    plot_cm(
        np.array(result["cm_bin"]),
        ["ambient", "contact"],
        f"{tag} binary",
        run_dir / "figures" / f"cm_binary_{tag}.png",
    )
