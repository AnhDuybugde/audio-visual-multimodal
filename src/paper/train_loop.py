"""Train + evaluate one experiment; skip if already done (no duplicate rerun)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .dataset import build_loaders, load_processors
from .experiments import Experiment
from .metrics import run_eval, save_eval_bundle
from .models import ContactClassifier, count_params
from .protocol import PaperConfig, Paths, set_seed
from .splits import load_splits


def run_dir_for(paths: Paths, exp: Experiment) -> Path:
    return paths.runs_dir / exp.exp_id


def is_complete(run_dir: Path) -> bool:
    """Done when robot zero-shot metrics exist (primary paper number)."""
    return (run_dir / "metrics_test_robot_zeroshot.csv").is_file() and (
        run_dir / "result_row.json"
    ).is_file()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    cfg: PaperConfig,
    scaler: torch.cuda.amp.GradScaler,
    max_batches: Optional[int],
    epoch: int,
) -> dict:
    model.train()
    total_loss = 0.0
    n_seen = 0
    correct = 0
    t0 = time.time()
    trainable = [p for p in model.parameters() if p.requires_grad]
    meta_keys = {
        "labels",
        "class_names",
        "segment_keys",
        "audio_paths",
        "image_paths",
    }
    pbar = tqdm(loader, desc=f"train ep{epoch}", leave=False)
    for step, batch in enumerate(pbar):
        labels = batch["labels"].to(device)
        model_batch = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
            if k not in meta_keys
        }
        optimizer.zero_grad(set_to_none=True)
        try:
            autocast_ctx = torch.amp.autocast(
                "cuda", enabled=(cfg.amp and device.type == "cuda")
            )
        except Exception:
            autocast_ctx = torch.cuda.amp.autocast(
                enabled=(cfg.amp and device.type == "cuda")
            )
        with autocast_ctx:
            logits = model(model_batch)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        if cfg.max_grad_norm:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        bs = labels.size(0)
        total_loss += loss.item() * bs
        n_seen += bs
        correct += (logits.argmax(1) == labels).sum().item()
        if step % cfg.log_every == 0:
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


def run_experiment(
    exp: Experiment,
    paths: Paths,
    cfg: PaperConfig,
) -> dict:
    """Full train/eval for one Table row. Skips if complete unless force_rerun."""
    set_seed(cfg.seed)
    run_dir = run_dir_for(paths, exp)
    run_dir.mkdir(parents=True, exist_ok=True)

    if is_complete(run_dir) and not cfg.force_rerun:
        print(f"[SKIP] {exp.exp_id} already complete → {run_dir}")
        with (run_dir / "result_row.json").open(encoding="utf-8") as f:
            return json.load(f)

    print(f"[RUN] {exp.exp_id} | pretrained={exp.pretrained} | mods={exp.modalities}")
    train_df, val_df, test_df = load_splits(paths)
    processors = load_processors(exp.modalities, cfg)
    # Force single-process loader (cfg may be stale from older shared_config)
    cfg.num_workers = 0
    train_loader, val_loader, test_loader = build_loaders(
        train_df, val_df, test_df, cfg, exp.modalities, processors
    )
    if train_loader.num_workers != 0:
        raise RuntimeError(
            f"train_loader.num_workers={train_loader.num_workers} — stale code. "
            "Factory-reset Kaggle session and re-upload notebook/reimplement/*."
        )

    device = torch.device(cfg.device)
    model = ContactClassifier(cfg, exp.modalities, exp.pretrained).to(device)
    params = count_params(model)
    with (run_dir / "param_stats.json").open("w") as f:
        json.dump(params, f, indent=2)
    print("params:", params)

    # Fail fast with a clear message if DataLoader / CLAP preprocessing is broken
    try:
        _probe = next(iter(train_loader))
        _shapes = {
            k: tuple(v.shape)
            for k, v in _probe.items()
            if torch.is_tensor(v)
        }
        print("[probe] first train batch tensor shapes:", _shapes)
        with torch.no_grad():
            _mb = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in _probe.items()
                if k
                not in {
                    "labels",
                    "class_names",
                    "segment_keys",
                    "audio_paths",
                    "image_paths",
                }
            }
            _logits = model(_mb)
        print("[probe] forward OK logits=", tuple(_logits.shape))
        del _probe, _mb, _logits
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:
        hint = (
            "CLAP sampling-rate (need 48 kHz), bad audio paths, "
            "or tensor shape mismatch in collate."
        )
        err_s = f"{type(e).__name__}: {e}"
        if "BaseModelOutputWithPooling" in err_s or "has no attribute 'float'" in err_s:
            hint = (
                "transformers v5 CLAP returns BaseModelOutputWithPooling "
                "(not a Tensor). Need models.py with ContactClassifier._as_embedding. "
                "Re-upload notebook/reimplement/*.ipynb or run "
                "KAGGLE_HOTFIX_paste_this_cell.py, then Restart & re-run bootstrap."
            )
        raise RuntimeError(
            f"First-batch probe failed for {exp.exp_id} mods={exp.modalities}. "
            f"This is usually {hint}\n"
            f"Root: {err_s}"
        ) from e

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    # Prefer new torch.amp API when available (removes FutureWarning on Kaggle)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and device.type == "cuda"))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type == "cuda"))
    max_batches = cfg.run_smoke_batches or None

    history = []
    best_val_f1 = -1.0
    best_epoch = -1
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            cfg,
            scaler,
            max_batches,
            epoch,
        )
        val_res = run_eval(model, val_loader, device, max_batches=max_batches)
        vm = val_res["metrics"]
        row = {
            **tr,
            "val_acc": vm["multiclass_accuracy"],
            "val_f1_macro": vm["multiclass_f1_macro"],
            "val_binary_f1": vm["binary_f1"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "train_history.csv", index=False)
        print(
            f"  ep{epoch:02d} loss={row['train_loss']:.4f} "
            f"val_f1={row['val_f1_macro']:.4f} bin_f1={row['val_binary_f1']:.4f}"
        )

        torch.save(
            {"epoch": epoch, "model_state": model.state_dict(), "config": cfg.to_dict()},
            run_dir / "last.pt",
        )
        if row["val_f1_macro"] > best_val_f1:
            best_val_f1 = row["val_f1_macro"]
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "config": cfg.to_dict(),
                    "val_f1_macro": best_val_f1,
                },
                run_dir / "best.pt",
            )
            save_eval_bundle(run_dir, "val_best", val_res)
        else:
            no_improve += 1
            if (
                cfg.early_stop_patience is not None
                and no_improve >= cfg.early_stop_patience
            ):
                print(f"  early stop @ {epoch}")
                break

    # load best for test
    best_path = run_dir / "best.pt"
    if best_path.is_file():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"], strict=False)

    test_res = run_eval(model, test_loader, device, max_batches=max_batches)
    save_eval_bundle(run_dir, "test_robot_zeroshot", test_res)
    val_final = run_eval(model, val_loader, device, max_batches=max_batches)
    save_eval_bundle(run_dir, "val_final", val_final)

    tm = test_res["metrics"]
    result_row = {
        "exp_id": exp.exp_id,
        "group": exp.group,
        "modality": exp.modality_label,
        "pretrained": exp.pretrained,
        "table_order": exp.table_order,
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_val_f1,
        "test_multiclass_f1": tm["multiclass_f1_macro"],
        "test_multiclass_precision": tm["multiclass_precision_macro"],
        "test_multiclass_recall": tm["multiclass_recall_macro"],
        "test_binary_f1": tm["binary_f1"],
        "test_binary_precision": tm["binary_precision"],
        "test_binary_recall": tm["binary_recall"],
        "test_n_samples": tm["n_samples"],
        "params_trainable": params["trainable"],
        "params_total": params["total"],
    }
    with (run_dir / "result_row.json").open("w", encoding="utf-8") as f:
        json.dump(result_row, f, indent=2)
    pd.DataFrame([result_row]).to_csv(run_dir / "result_row.csv", index=False)
    print(f"[DONE] {exp.exp_id} test macro-F1={tm['multiclass_f1_macro']:.4f}")
    return result_row


def run_group(group: str, paths: Paths, cfg: PaperConfig) -> list[dict]:
    from .experiments import get_experiments_for_group

    results = []
    for exp in get_experiments_for_group(group):
        results.append(run_experiment(exp, paths, cfg))
    return results
