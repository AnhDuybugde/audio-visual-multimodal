"""Audio-only feature extractors: FFT, STFT, MFCC, MFCC+STFT (+ cache)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm.auto import tqdm

from .protocol import MLConfig, MLPaths

FEATURE_TYPES = ("fft", "stft", "mfcc", "mfcc_stft")

FEATURES_READY = "FEATURES_READY.json"


def load_audio_mono(path: str | Path, sr: int, seconds: float) -> np.ndarray:
    path = Path(path)
    target = int(sr * seconds)
    try:
        wav, file_sr = sf.read(str(path), always_2d=False)
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if file_sr != sr:
            wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    except Exception:
        wav, _ = librosa.load(str(path), sr=sr, mono=True)
        wav = np.asarray(wav, dtype=np.float32)

    if len(wav) < target:
        wav = np.pad(wav, (0, target - len(wav)))
    elif len(wav) > target:
        wav = wav[:target]
    return wav.astype(np.float32)


def extract_fft(wav: np.ndarray, cfg: MLConfig) -> np.ndarray:
    mag = np.abs(np.fft.rfft(wav))
    return np.log1p(mag).astype(np.float32)


def extract_stft(wav: np.ndarray, cfg: MLConfig) -> np.ndarray:
    S = np.abs(
        librosa.stft(
            wav,
            n_fft=cfg.stft_n_fft,
            hop_length=cfg.stft_hop,
            win_length=cfg.stft_n_fft,
            center=True,
        )
    )
    logS = np.log1p(S)
    feat = np.concatenate(
        [logS.mean(axis=1), logS.std(axis=1), logS.max(axis=1)],
        axis=0,
    )
    return feat.astype(np.float32)


def extract_mfcc(wav: np.ndarray, cfg: MLConfig) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=wav, sr=cfg.sample_rate, n_mfcc=cfg.n_mfcc, n_fft=cfg.stft_n_fft, hop_length=cfg.stft_hop
    )
    delta = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    parts = []
    for mat in (mfcc, delta, d2):
        parts.extend([mat.mean(axis=1), mat.std(axis=1), mat.max(axis=1)])
    return np.concatenate(parts, axis=0).astype(np.float32)


def extract_mfcc_stft(wav: np.ndarray, cfg: MLConfig) -> np.ndarray:
    return np.concatenate([extract_mfcc(wav, cfg), extract_stft(wav, cfg)], axis=0)


EXTRACTORS: dict[str, Callable[[np.ndarray, MLConfig], np.ndarray]] = {
    "fft": extract_fft,
    "stft": extract_stft,
    "mfcc": extract_mfcc,
    "mfcc_stft": extract_mfcc_stft,
}


def feature_dir(paths: MLPaths, feat: str, *, create: bool = True) -> Path:
    d = paths.features_dir / feat
    if create:
        s = str(d).replace("\\", "/")
        # never mkdir under read-only Kaggle inputs
        if not s.startswith("/kaggle/input"):
            d.mkdir(parents=True, exist_ok=True)
    return d


def features_ready(paths: MLPaths, feat: str | None = None) -> bool:
    if feat is None:
        return all(features_ready(paths, f) for f in FEATURE_TYPES)
    d = feature_dir(paths, feat, create=False)
    needed = [d / f"{s}.npz" for s in ("train", "val", "test")] + [d / "meta.json"]
    return all(p.is_file() for p in needed)


def features_missing_hint(paths: MLPaths) -> str:
    """Human-readable message when feature cache is absent (esp. Kaggle multi-NB)."""
    return (
        f"Features missing under {paths.features_dir}.\n"
        "On Kaggle each notebook has its own /kaggle/working — model notebooks do NOT "
        "see features from 00 unless you attach that notebook's output as Input.\n"
        "Fix:\n"
        "  1) Run machine-learning-audio/00_shared_ml_setup.ipynb to the end "
        "(must print FEATURES_READY).\n"
        "  2) In 01–07: Add Input → Notebook Output → that 00 run "
        "(name often 00-shared-ml-setup / 00_shared_ml_setup).\n"
        "  3) Re-run bootstrap + setup cells (resolve_ml_paths will pick "
        "/kaggle/input/.../ml_audio/features).\n"
        "Or set env ML_FEATURES_DIR=/path/to/features.\n"
        f"features_source={paths.features_source!s}"
    )


def _extract_split(
    df: pd.DataFrame,
    extractor: Callable[[np.ndarray, MLConfig], np.ndarray],
    cfg: MLConfig,
    desc: str,
) -> dict[str, np.ndarray | list]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    paths_list: list[str] = []
    segs: list[str] = []
    classes: list[str] = []
    ok_mask: list[bool] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        ap = str(row["audio_path"])
        try:
            wav = load_audio_mono(ap, cfg.sample_rate, cfg.audio_seconds)
            feat = extractor(wav, cfg)
            xs.append(feat)
            ys.append(int(row["label_idx"]))
            paths_list.append(ap)
            segs.append(str(row["segment_key"]))
            classes.append(str(row["class"]))
            ok_mask.append(True)
        except Exception as e:
            # keep alignment optional — skip bad files
            ok_mask.append(False)
            if cfg.verbose:
                print(f"[warn] feature fail {ap}: {e}")

    if not xs:
        raise RuntimeError(f"No features extracted for {desc}")

    # pad to same dim if any length mismatch (should not happen)
    dims = {x.shape[0] for x in xs}
    if len(dims) > 1:
        m = max(dims)
        xs = [
            np.pad(x, (0, m - x.shape[0])) if x.shape[0] < m else x[:m]
            for x in xs
        ]

    return {
        "X": np.stack(xs, axis=0).astype(np.float32),
        "y": np.asarray(ys, dtype=np.int64),
        "audio_paths": np.asarray(paths_list),
        "segment_keys": np.asarray(segs),
        "classes": np.asarray(classes),
        "raw_dim": np.int32(xs[0].shape[0]),
        "n_skipped": np.int32(sum(1 for o in ok_mask if not o)),
    }


def extract_and_cache_features(
    paths: MLPaths,
    cfg: MLConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_types: Iterable[str] = FEATURE_TYPES,
    force: bool = False,
) -> dict:
    """Extract all feature types once; write npz under ml_audio/features/<type>/."""
    paths.ensure()
    summary: dict = {"features": {}, "cfg": cfg.to_dict()}

    if cfg.smoke:
        train_df = train_df.sample(n=min(cfg.smoke_n_train, len(train_df)), random_state=cfg.seed)
        val_df = val_df.sample(n=min(cfg.smoke_n_val, len(val_df)), random_state=cfg.seed)
        test_df = test_df.sample(n=min(cfg.smoke_n_test, len(test_df)), random_state=cfg.seed)
        print(
            f"[smoke] feature extract on train={len(train_df)} val={len(val_df)} test={len(test_df)}"
        )

    for feat in feature_types:
        if feat not in EXTRACTORS:
            raise ValueError(f"Unknown feature type: {feat}")
        d = feature_dir(paths, feat)
        if features_ready(paths, feat) and not force and not cfg.force_rerun:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            print(f"[skip] features ready: {feat} raw_dim={meta.get('raw_dim')}")
            summary["features"][feat] = meta
            continue

        extractor = EXTRACTORS[feat]
        print(f"\n=== Extracting {feat} ===")
        packs = {}
        for split_name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
            packs[split_name] = _extract_split(df, extractor, cfg, desc=f"{feat}/{split_name}")
            out = d / f"{split_name}.npz"
            np.savez_compressed(
                out,
                X=packs[split_name]["X"],
                y=packs[split_name]["y"],
                audio_paths=packs[split_name]["audio_paths"],
                segment_keys=packs[split_name]["segment_keys"],
                classes=packs[split_name]["classes"],
            )
            print(
                f"  {split_name}: X={packs[split_name]['X'].shape} "
                f"skipped={int(packs[split_name]['n_skipped'])} -> {out}"
            )

        meta = {
            "feature_type": feat,
            "raw_dim": int(packs["train"]["raw_dim"]),
            "n_train": int(packs["train"]["X"].shape[0]),
            "n_val": int(packs["val"]["X"].shape[0]),
            "n_test": int(packs["test"]["X"].shape[0]),
            "sample_rate": cfg.sample_rate,
            "audio_seconds": cfg.audio_seconds,
            "stft_n_fft": cfg.stft_n_fft,
            "stft_hop": cfg.stft_hop,
            "n_mfcc": cfg.n_mfcc,
            "smoke": cfg.smoke,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary["features"][feat] = meta

    flag = paths.features_dir / FEATURES_READY
    flag.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFEATURES_READY ->", flag)
    return summary


def load_feature_split(paths: MLPaths, feat: str, split: str) -> dict[str, np.ndarray]:
    d = feature_dir(paths, feat, create=False)
    path = d / f"{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}.\n{features_missing_hint(paths)}")
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}
