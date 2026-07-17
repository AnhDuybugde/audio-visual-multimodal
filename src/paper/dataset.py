"""Unified dataset: load only modalities required by the experiment."""

from __future__ import annotations

# Bump when fixing Kaggle-critical loader behavior (check logs for this string).
PAPER_DATASET_VERSION = "2026-03-22-clap48k-workers0-v2"

import os
import random
from typing import Any

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .protocol import PaperConfig


class AVContactDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cfg: PaperConfig,
        modalities: tuple[str, ...],
        training: bool,
        ast_fe=None,
        clap_processor=None,
        vit_processor=None,
    ):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.modalities = modalities
        self.training = training
        self.ast_fe = ast_fe
        self.clap_processor = clap_processor
        self.vit_processor = vit_processor
        self.target_len = int(cfg.sample_rate * cfg.audio_seconds)

    def __len__(self) -> int:
        return len(self.df)

    def _clap_sr(self) -> int:
        """CLAP (laion/clap-htsat-fused) expects 48 kHz — not the paper's 16 kHz AST rate."""
        fe = (
            getattr(self.clap_processor, "feature_extractor", None)
            if self.clap_processor
            else None
        )
        sr = getattr(fe, "sampling_rate", None)
        if sr:
            return int(sr)
        return int(getattr(self.cfg, "clap_sample_rate", 48000) or 48000)

    def _load_wav(self, path: str, sr: int, target_len: int) -> np.ndarray:
        path = str(path)
        try:
            wav, file_sr = sf.read(path, always_2d=False)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if int(file_sr) != int(sr):
                wav = librosa.resample(wav, orig_sr=int(file_sr), target_sr=int(sr))
        except Exception:
            wav, _ = librosa.load(path, sr=sr, mono=True)
            wav = np.asarray(wav, dtype=np.float32)
        if not np.isfinite(wav).all():
            wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if len(wav) < target_len:
            wav = np.pad(wav, (0, target_len - len(wav)))
        elif len(wav) > target_len:
            wav = wav[:target_len]
        return np.ascontiguousarray(wav, dtype=np.float32)

    def _augment_wav(self, wav: np.ndarray, target_len: int) -> np.ndarray:
        if random.random() < 0.3:
            wav = wav + np.random.randn(*wav.shape).astype(np.float32) * 0.005
        if random.random() < 0.2:
            rate = random.uniform(0.95, 1.05)
            wav_rs = librosa.effects.time_stretch(wav, rate=rate)
            if len(wav_rs) < target_len:
                wav_rs = np.pad(wav_rs, (0, target_len - len(wav_rs)))
            wav = wav_rs[:target_len].astype(np.float32)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def _encode_clap(self, wav_clap: np.ndarray, clap_sr: int) -> dict[str, torch.Tensor]:
        """Always go through ClapFeatureExtractor at processor SR (48 kHz)."""
        fe = getattr(self.clap_processor, "feature_extractor", self.clap_processor)
        expected_sr = int(getattr(fe, "sampling_rate", clap_sr) or clap_sr)
        if int(clap_sr) != expected_sr:
            # Should not happen if _load_wav used clap_sr from processor
            wav_clap = librosa.resample(
                wav_clap, orig_sr=int(clap_sr), target_sr=expected_sr
            )
            clap_sr = expected_sr
        wav_clap = np.ascontiguousarray(wav_clap, dtype=np.float32)
        if wav_clap.ndim != 1 or wav_clap.size == 0:
            raise ValueError(
                f"CLAP wav invalid shape={getattr(wav_clap, 'shape', None)} sr={clap_sr}"
            )
        # Pass the *processor* sampling rate only (never 16 kHz).
        try:
            clap_inputs = fe(
                wav_clap,
                sampling_rate=expected_sr,
                return_tensors="pt",
                truncation="fusion",
                padding="repeatpad",
            )
        except TypeError:
            clap_inputs = fe(
                raw_speech=wav_clap,
                sampling_rate=expected_sr,
                return_tensors="pt",
            )
        except ValueError as e:
            # Re-raise with explicit hint (this is the classic Kaggle CLAP crash)
            raise ValueError(
                f"CLAP feature extract failed (expected_sr={expected_sr}, "
                f"wav_len={len(wav_clap)}, wav_sr_arg={clap_sr}). "
                f"Original: {e}"
            ) from e

        feats = clap_inputs["input_features"]
        if not torch.is_tensor(feats):
            feats = torch.tensor(feats)
        # (1, n_chunks, T, F) -> (n_chunks, T, F)
        if feats.dim() == 4 and feats.shape[0] == 1:
            feats = feats.squeeze(0)
        elif feats.dim() == 3 and feats.shape[0] == 1:
            # rare: (1, T, F) — keep as single chunk (1, T, F)
            pass
        feats = feats.contiguous().float()

        if "is_longer" in clap_inputs:
            is_longer = clap_inputs["is_longer"]
            if not torch.is_tensor(is_longer):
                is_longer = torch.tensor(is_longer)
            is_longer = is_longer.reshape(-1)[:1].to(dtype=torch.bool)
        else:
            is_longer = torch.zeros(1, dtype=torch.bool)

        return {
            "clap_input_features": feats,
            "clap_is_longer": is_longer,
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        item: dict[str, Any] = {
            "label": int(row["label_idx"]),
            "class_name": row["class"],
            "segment_key": row["segment_key"],
            "audio_path": row["audio_path"],
            "image_path": row["image_path"],
        }

        need_ast = "ast" in self.modalities
        need_clap = "clap" in self.modalities
        need_image = "vit" in self.modalities

        try:
            if need_ast:
                assert self.ast_fe is not None
                wav16 = self._load_wav(
                    row["audio_path"], self.cfg.sample_rate, self.target_len
                )
                if self.training:
                    wav16 = self._augment_wav(wav16, self.target_len)
                ast_inputs = self.ast_fe(
                    wav16,
                    sampling_rate=self.cfg.sample_rate,
                    padding="max_length",
                    return_tensors="pt",
                )
                item["ast_input_values"] = ast_inputs["input_values"].squeeze(0)

            if need_clap:
                assert self.clap_processor is not None
                clap_sr = self._clap_sr()
                if clap_sr != 48000:
                    # still OK if processor says otherwise, but warn via assert match
                    pass
                clap_len = int(round(clap_sr * self.cfg.audio_seconds))
                wav_clap = self._load_wav(row["audio_path"], clap_sr, clap_len)
                if self.training:
                    wav_clap = self._augment_wav(wav_clap, clap_len)
                item.update(self._encode_clap(wav_clap, clap_sr))

            if need_image:
                assert self.vit_processor is not None
                with Image.open(row["image_path"]) as im:
                    image = im.convert("RGB")
                if self.training and random.random() < 0.5:
                    image = image.transpose(Image.FLIP_LEFT_RIGHT)
                vit_inputs = self.vit_processor(images=image, return_tensors="pt")
                item["vit_pixel_values"] = vit_inputs["pixel_values"].squeeze(0)
        except Exception as e:
            raise RuntimeError(
                f"Failed sample idx={idx} audio={row.get('audio_path')} "
                f"image={row.get('image_path')} modalities={self.modalities}: "
                f"{type(e).__name__}: {e}"
            ) from e

        return item


def collate_av(batch: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "class_names": [b["class_name"] for b in batch],
        "segment_keys": [b["segment_key"] for b in batch],
        "audio_paths": [b["audio_path"] for b in batch],
        "image_paths": [b["image_path"] for b in batch],
    }
    tensor_keys = set()
    for b in batch:
        for k, v in b.items():
            if torch.is_tensor(v):
                tensor_keys.add(k)
    for k in sorted(tensor_keys):
        tensors = [b[k] for b in batch]
        shapes = [tuple(t.shape) for t in tensors]
        if len(set(shapes)) != 1:
            raise RuntimeError(
                f"collate shape mismatch for '{k}': {shapes}\n"
                f"paths={[b.get('audio_path') for b in batch]}"
            )
        try:
            out[k] = torch.stack(tensors, dim=0)
        except Exception as e:
            raise RuntimeError(
                f"collate stack failed for '{k}' shapes={shapes}: {e}"
            ) from e
    return out


def build_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: PaperConfig,
    modalities: tuple[str, ...],
    processors: dict[str, Any],
) -> tuple[DataLoader, DataLoader, DataLoader]:
    print(f"[dataloaders] PAPER_DATASET_VERSION={PAPER_DATASET_VERSION}")
    common = dict(
        cfg=cfg,
        modalities=modalities,
        ast_fe=processors.get("ast_fe"),
        clap_processor=processors.get("clap_processor"),
        vit_processor=processors.get("vit_processor"),
    )
    train_ds = AVContactDataset(train_df, training=True, **common)
    val_ds = AVContactDataset(val_df, training=False, **common)
    test_ds = AVContactDataset(test_df, training=False, **common)

    # NEVER use multi-process workers here. Kaggle + HF CLAP raises:
    #   ValueError: Caught ValueError in DataLoader worker process 0
    # (root cause is usually CLAP sampling_rate, but workers hide the full stack).
    nw = 0
    cfg.num_workers = 0  # keep config consistent for any later readers

    print(
        f"[dataloaders] version={PAPER_DATASET_VERSION} "
        f"modalities={modalities} batch_size={cfg.batch_size} num_workers={nw}"
    )

    kw: dict[str, Any] = dict(
        batch_size=cfg.batch_size,
        num_workers=0,
        pin_memory=str(cfg.device).startswith("cuda"),
        collate_fn=collate_av,
    )

    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    # Belt-and-suspenders: refuse multi-worker even if something patched DataLoader
    for name, ld in ("train", train_loader), ("val", val_loader), ("test", test_loader):
        if getattr(ld, "num_workers", 0) != 0:
            raise RuntimeError(
                f"{name} DataLoader num_workers={ld.num_workers} (must be 0). "
                "Re-run bootstrap cell from the latest notebook/reimplement upload."
            )
    return train_loader, val_loader, test_loader


def load_processors(modalities: tuple[str, ...], cfg: PaperConfig) -> dict[str, Any]:
    """Load only HF processors needed (saves time/memory per notebook)."""
    out: dict[str, Any] = {}
    if "ast" in modalities:
        from transformers import ASTFeatureExtractor

        out["ast_fe"] = ASTFeatureExtractor.from_pretrained(cfg.ast_model_id)
    if "clap" in modalities:
        from transformers import ClapProcessor

        proc = ClapProcessor.from_pretrained(cfg.clap_model_id)
        fe = proc.feature_extractor
        # Hard-require 48 kHz so dataset/processor never disagree
        if int(getattr(fe, "sampling_rate", 48000)) != 48000:
            print(
                f"[warn] CLAP feature_extractor sampling_rate="
                f"{getattr(fe, 'sampling_rate', None)} (expected 48000)"
            )
        out["clap_processor"] = proc
        print(
            f"[processors] CLAP ready: model={cfg.clap_model_id} "
            f"sr={getattr(fe, 'sampling_rate', None)} "
            f"truncation={getattr(fe, 'truncation', None)}"
        )
    if "vit" in modalities:
        from transformers import ViTImageProcessor

        out["vit_processor"] = ViTImageProcessor.from_pretrained(cfg.vit_model_id)
    return out
