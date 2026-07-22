#!/usr/bin/env python3
"""Show real no-robo (probe) vs robo samples per class — domain shift inspection.

Uses the paper dataset pipeline (``src.paper.splits`` + ``src.paper.dataset``):
loads both domains, picks a few complete samples per class, prints acoustic /
image stats from the actual files, and writes an **audio-only** comparison
figure (waveform + STFT, shared amp/dB scale per class).

Nothing is AI-generated: all panels come from dataset audio files.

Usage (from project root)::

    python scripts/show_domain_shift_samples.py
    python scripts/show_domain_shift_samples.py --n-per-class 2 --seed 0
    python scripts/show_domain_shift_samples.py --no-figure
    python scripts/show_domain_shift_samples.py --out-dir output/paper_impl/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paper.dataset import AVContactDataset  # noqa: E402
from src.paper.protocol import CLASSES, PaperConfig, resolve_paths  # noqa: E402
from src.paper.splits import _load_domain  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Print a few real samples per class for probe (no-robo) vs robot "
            "to inspect domain shift (stats + optional figure)."
        )
    )
    p.add_argument(
        "--n-per-class",
        type=int,
        default=2,
        help="Number of samples to draw per class per domain (default: 2)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for sampling (default: 42)",
    )
    p.add_argument(
        "--sr",
        type=int,
        default=16000,
        help="Sample rate used for stats / STFT (default: 16000, same as paper AST)",
    )
    p.add_argument(
        "--audio-seconds",
        type=float,
        default=0.8,
        help="Clip length in seconds (default: 0.8, same as PaperConfig)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for figure output (default: output/paper_impl/figures)",
    )
    p.add_argument(
        "--no-figure",
        action="store_true",
        help="Only print console stats; do not write the comparison figure",
    )
    p.add_argument(
        "--prefer-contact",
        action="store_true",
        default=True,
        help="Prefer contact-phase windows for leaf/twig/trunk (default: on)",
    )
    p.add_argument(
        "--no-prefer-contact",
        action="store_true",
        help="Sample randomly among all windows (ignore contact preference)",
    )
    return p


def domain_to_df(domain: str, root: Path, skip_missing: bool = True) -> pd.DataFrame:
    rows, _issues = _load_domain(domain, root)
    df = pd.DataFrame(rows)
    if skip_missing and len(df):
        df = df[df["is_complete"]].reset_index(drop=True)
    return df


def pick_samples(
    df: pd.DataFrame,
    cls: str,
    n: int,
    rng: np.random.Generator,
    prefer_contact: bool,
) -> pd.DataFrame:
    sub = df[df["class"] == cls]
    if sub.empty:
        return sub
    if prefer_contact and cls != "ambient" and "window_label" in sub.columns:
        contact = sub[sub["window_label"] == "contact"]
        if len(contact) >= n:
            sub = contact
    if len(sub) <= n:
        return sub.reset_index(drop=True)
    idx = rng.choice(sub.index.to_numpy(), size=n, replace=False)
    return sub.loc[idx].reset_index(drop=True)


def load_wav_mono(path: str | Path, sr: int, target_len: int) -> np.ndarray:
    """Same trim/pad policy as AVContactDataset._load_wav (no augmentation)."""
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


def audio_stats(wav: np.ndarray, sr: int) -> dict[str, float]:
    peak = float(np.max(np.abs(wav)) + 1e-12)
    rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    zcr = float(librosa.feature.zero_crossing_rate(wav, frame_length=512, hop_length=128).mean())
    sc = float(
        librosa.feature.spectral_centroid(y=wav, sr=sr, n_fft=512, hop_length=128).mean()
    )
    # rough band energies (low / mid / high of 0–8 kHz)
    S = np.abs(librosa.stft(wav, n_fft=512, hop_length=128)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)

    def band(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(S[m].sum())

    total = band(0, sr / 2)
    if total < 1e-18:
        # near-silence: band ratios undefined → report zeros
        e_low = e_mid = e_high = 0.0
        sc = 0.0
        zcr = 0.0
    else:
        e_low = band(0, 500) / total
        e_mid = band(500, 2000) / total
        e_high = band(2000, min(8000, sr / 2)) / total
    return {
        "duration_s": len(wav) / float(sr),
        "peak": peak,
        "rms": rms,
        "rms_db": 20.0 * np.log10(max(rms, 1e-12)),
        "zcr": zcr,
        "spectral_centroid_hz": sc,
        "energy_low_0_500": e_low,
        "energy_mid_500_2k": e_mid,
        "energy_high_2k_8k": e_high,
    }


def image_stats(path: str | Path) -> dict[str, Any]:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    # luminance approx
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return {
        "size": f"{rgb.shape[1]}x{rgb.shape[0]}",
        "mean_rgb": tuple(float(x) for x in rgb.mean(axis=(0, 1))),
        "mean_luma": float(gray.mean()),
        "std_luma": float(gray.std()),
        "contrast_p95_p5": float(np.percentile(gray, 95) - np.percentile(gray, 5)),
    }


def print_domain_summary(name: str, df: pd.DataFrame) -> None:
    print(f"\n=== Domain: {name}  (n={len(df)} complete samples) ===")
    if df.empty:
        print("  (empty)")
        return
    counts = df["class"].value_counts().reindex(list(CLASSES), fill_value=0)
    for c in CLASSES:
        print(f"  {c:10s}: {int(counts[c]):5d}")
    if "window_label" in df.columns:
        wl = df.groupby(["class", "window_label"]).size().unstack(fill_value=0)
        print("  window_label breakdown:")
        print(wl.to_string(index=True))


def print_sample_block(
    domain: str,
    cls: str,
    i: int,
    row: pd.Series,
    a_stats: dict[str, float],
    i_stats: dict[str, Any],
) -> None:
    print(f"\n--- [{domain}] class={cls} sample#{i + 1} ---")
    print(f"  segment_key : {row.get('segment_key')}")
    print(f"  window      : id={row.get('window_id')} label={row.get('window_label')}")
    print(f"  audio_path  : {row.get('audio_path')}")
    print(f"  image_path  : {row.get('image_path')}")
    print(
        "  audio       : "
        f"dur={a_stats['duration_s']:.3f}s  "
        f"peak={a_stats['peak']:.4f}  "
        f"rms={a_stats['rms']:.5f} ({a_stats['rms_db']:+.1f} dB)  "
        f"zcr={a_stats['zcr']:.4f}  "
        f"centroid={a_stats['spectral_centroid_hz']:.0f} Hz"
    )
    print(
        "  energy bands: "
        f"low0-500={a_stats['energy_low_0_500']:.3f}  "
        f"mid500-2k={a_stats['energy_mid_500_2k']:.3f}  "
        f"high2k-8k={a_stats['energy_high_2k_8k']:.3f}"
    )
    mr, mg, mb = i_stats["mean_rgb"]
    print(
        "  image       : "
        f"size={i_stats['size']}  "
        f"mean_rgb=({mr:.1f},{mg:.1f},{mb:.1f})  "
        f"luma_mean={i_stats['mean_luma']:.1f}  "
        f"luma_std={i_stats['std_luma']:.1f}  "
        f"contrast(p95-p5)={i_stats['contrast_p95_p5']:.1f}"
    )


def _stft_db(wav: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Magnitude STFT in dB (absolute ref=1.0 so quieter clips stay dark)."""
    S = np.abs(librosa.stft(wav, n_fft=512, hop_length=128))
    # ref=1.0 keeps absolute level; silence/weak robot contact won't auto-normalize
    S_db = librosa.amplitude_to_db(S, ref=1.0, amin=1e-10, top_db=None)
    peak = float(np.max(np.abs(wav)) + 1e-12)
    return S_db, peak


def make_figure(
    picks: dict[str, dict[str, list[tuple[pd.Series, np.ndarray, Path]]]],
    sr: int,
    out_path: Path,
) -> Path:
    """Audio-only grid: rows=classes, cols=
    probe waveform | probe STFT | robot waveform | robot STFT.

    Shared y-lim (waveform) and shared color scale (STFT dB) **per class** so
    amplitude / energy domain shift is visible (not auto-normalized per panel).
    Uses the first sample of each class/domain.
    """
    domains = ("probe", "robot")
    n_cls = len(CLASSES)
    fig, axes = plt.subplots(
        n_cls, 4, figsize=(13.2, 2.7 * n_cls), constrained_layout=True
    )
    if n_cls == 1:
        axes = np.asarray([axes])

    col_titles = (
        "probe (no-robo) waveform",
        "probe STFT (dB, abs)",
        "robot waveform",
        "robot STFT (dB, abs)",
    )
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=10)

    fmax = min(8000.0, sr / 2.0)

    for i, cls in enumerate(CLASSES):
        # Precompute first sample + STFT for shared scales
        packed: dict[str, tuple[pd.Series, np.ndarray, np.ndarray] | None] = {}
        peaks: list[float] = []
        db_vals: list[np.ndarray] = []
        for domain in domains:
            items = picks.get(domain, {}).get(cls, [])
            if not items:
                packed[domain] = None
                continue
            row, wav, _img = items[0]
            S_db, peak = _stft_db(wav, sr)
            packed[domain] = (row, wav, S_db)
            peaks.append(peak)
            db_vals.append(S_db)

        y_lim = max(peaks) * 1.15 if peaks else 1e-3
        y_lim = max(y_lim, 1e-4)
        if db_vals:
            # Shared color scale: p2–p98 across both domains of this class
            all_db = np.concatenate([d.ravel() for d in db_vals])
            vmin = float(np.percentile(all_db, 2))
            vmax = float(np.percentile(all_db, 98))
            if vmax - vmin < 1.0:
                vmax = vmin + 1.0
        else:
            vmin, vmax = -80.0, 0.0

        for d_idx, domain in enumerate(domains):
            wav_ax = axes[i, d_idx * 2]
            stft_ax = axes[i, d_idx * 2 + 1]
            data = packed[domain]
            if data is None:
                wav_ax.set_axis_off()
                stft_ax.set_axis_off()
                wav_ax.text(
                    0.5,
                    0.5,
                    "no sample",
                    ha="center",
                    va="center",
                    transform=wav_ax.transAxes,
                )
                continue

            row, wav, S_db = data
            t = np.arange(len(wav), dtype=np.float32) / float(sr)
            rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
            rms_db = 20.0 * np.log10(max(rms, 1e-12))
            peak = float(np.max(np.abs(wav)))

            wav_ax.plot(t, wav, color="#1f4e79" if domain == "probe" else "#a31f34", lw=0.7)
            wav_ax.axhline(0.0, color="#888888", lw=0.4, alpha=0.6)
            wav_ax.set_xlim(0, t[-1] if len(t) else 0.8)
            wav_ax.set_ylim(-y_lim, y_lim)
            wav_ax.tick_params(labelsize=6)
            wav_ax.grid(True, alpha=0.25)
            stem = Path(str(row["audio_path"])).name
            short = stem[:36] + ("…" if len(stem) > 36 else "")
            wav_ax.set_title(
                f"{domain} | peak={peak:.3f} rms={rms_db:+.1f} dB",
                fontsize=8,
                pad=2,
            )
            if i == n_cls - 1:
                wav_ax.set_xlabel("s", fontsize=7)
            else:
                wav_ax.set_xlabel("")
            wav_ax.set_ylabel("amp", fontsize=7)
            wav_ax.text(
                0.01,
                0.02,
                short,
                transform=wav_ax.transAxes,
                fontsize=5.5,
                color="#333333",
                va="bottom",
                ha="left",
                alpha=0.85,
            )

            im = stft_ax.imshow(
                S_db,
                origin="lower",
                aspect="auto",
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
                extent=[0, len(wav) / sr, 0, sr / 2],
            )
            stft_ax.set_ylim(0, fmax)
            stft_ax.tick_params(labelsize=6)
            if i == n_cls - 1:
                stft_ax.set_xlabel("s", fontsize=7)
            stft_ax.set_ylabel("Hz", fontsize=7)
            if d_idx == 1:
                # colorbar once per row on robot STFT
                cbar = fig.colorbar(im, ax=stft_ax, fraction=0.046, pad=0.02)
                cbar.ax.tick_params(labelsize=5)
                cbar.set_label("dB", fontsize=6)

        axes[i, 0].annotate(
            cls,
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-0.22, 0.5),
            textcoords="axes fraction",
            fontsize=12,
            fontweight="bold",
            ha="right",
            va="center",
        )

    fig.suptitle(
        "Domain shift (audio only): no-robo vs robot — waveform + STFT "
        "(shared amp/dB scale per class → level differences stay visible)",
        fontsize=11,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_aggregate_shift(
    stats_table: list[dict[str, Any]],
) -> None:
    """Mean audio/image stats per class × domain to highlight shift."""
    if not stats_table:
        return
    df = pd.DataFrame(stats_table)
    metric_cols = [
        "rms",
        "rms_db",
        "spectral_centroid_hz",
        "zcr",
        "energy_high_2k_8k",
        "mean_luma",
        "std_luma",
        "contrast_p95_p5",
    ]
    print("\n=== Aggregate stats (mean over printed samples) — domain shift snapshot ===")
    g = df.groupby(["domain", "class"], sort=False)[metric_cols].mean()
    # pretty reorder: class then domain comparison
    for cls in CLASSES:
        print(f"\n  class = {cls}")
        for domain in ("probe", "robot"):
            if (domain, cls) not in g.index:
                print(f"    {domain:6s}: (no samples)")
                continue
            row = g.loc[(domain, cls)]
            print(
                f"    {domain:6s}: "
                f"rms_db={row['rms_db']:+6.1f}  "
                f"centroid={row['spectral_centroid_hz']:6.0f} Hz  "
                f"zcr={row['zcr']:.4f}  "
                f"high_band={row['energy_high_2k_8k']:.3f}  "
                f"luma={row['mean_luma']:5.1f}  "
                f"luma_std={row['std_luma']:5.1f}  "
                f"contrast={row['contrast_p95_p5']:5.1f}"
            )
        if ("probe", cls) in g.index and ("robot", cls) in g.index:
            p, r = g.loc[("probe", cls)], g.loc[("robot", cls)]
            print(
                "    delta (robot - probe): "
                f"Δrms_db={r['rms_db'] - p['rms_db']:+.1f}  "
                f"Δcentroid={r['spectral_centroid_hz'] - p['spectral_centroid_hz']:+.0f} Hz  "
                f"Δhigh_band={r['energy_high_2k_8k'] - p['energy_high_2k_8k']:+.3f}  "
                f"Δluma={r['mean_luma'] - p['mean_luma']:+.1f}"
            )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prefer_contact = args.prefer_contact and not args.no_prefer_contact
    cfg = PaperConfig(seed=args.seed, audio_seconds=args.audio_seconds, sample_rate=args.sr)
    paths = resolve_paths(project_root=PROJECT_ROOT)
    target_len = int(cfg.sample_rate * cfg.audio_seconds)
    rng = np.random.default_rng(args.seed)

    print(f"project_root : {PROJECT_ROOT}")
    print(f"data_root    : {paths.data_root}")
    print(f"probe_dir    : {paths.probe_dir}  (no-robo / hand-held)")
    print(f"robot_dir    : {paths.robot_dir}  (robo / domain-shift test)")
    print(f"cfg          : sr={cfg.sample_rate} audio_seconds={cfg.audio_seconds} seed={cfg.seed}")
    print(f"n_per_class  : {args.n_per_class}  prefer_contact={prefer_contact}")

    probe_df = domain_to_df("probe", paths.probe_dir, skip_missing=cfg.skip_missing_files)
    robot_df = domain_to_df("robot", paths.robot_dir, skip_missing=cfg.skip_missing_files)

    # Wrap with AVContactDataset (metadata path only — no HF processors).
    # Confirms the same DataFrame schema dataset.py expects.
    probe_ds = AVContactDataset(probe_df, cfg, modalities=(), training=False)
    robot_ds = AVContactDataset(robot_df, cfg, modalities=(), training=False)
    print(f"\nAVContactDataset sizes: probe={len(probe_ds)}  robot={len(robot_ds)}")
    if len(probe_ds):
        demo = probe_ds[0]
        print(f"  sample keys from dataset.__getitem__: {sorted(demo.keys())}")

    print_domain_summary("probe (no-robo)", probe_df)
    print_domain_summary("robot (robo)", robot_df)

    domains = {
        "probe": probe_df,
        "robot": robot_df,
    }
    picks: dict[str, dict[str, list[tuple[pd.Series, np.ndarray, Path]]]] = {
        "probe": {},
        "robot": {},
    }
    stats_table: list[dict[str, Any]] = []

    for domain, df in domains.items():
        for cls in CLASSES:
            chosen = pick_samples(df, cls, args.n_per_class, rng, prefer_contact)
            picks[domain][cls] = []
            if chosen.empty:
                print(f"\n[warn] no samples for domain={domain} class={cls}")
                continue
            for i, (_, row) in enumerate(chosen.iterrows()):
                wav = load_wav_mono(row["audio_path"], cfg.sample_rate, target_len)
                a_st = audio_stats(wav, cfg.sample_rate)
                i_st = image_stats(row["image_path"])
                print_sample_block(domain, cls, i, row, a_st, i_st)
                picks[domain][cls].append((row, wav, Path(row["image_path"])))
                stats_table.append(
                    {
                        "domain": domain,
                        "class": cls,
                        **a_st,
                        "mean_luma": i_st["mean_luma"],
                        "std_luma": i_st["std_luma"],
                        "contrast_p95_p5": i_st["contrast_p95_p5"],
                    }
                )

    print_aggregate_shift(stats_table)

    if not args.no_figure:
        out_dir = args.out_dir
        if out_dir is None:
            out_dir = paths.figures_dir
        out_dir = Path(out_dir)
        out_path = out_dir / "domain_shift_audio.png"
        saved = make_figure(picks, cfg.sample_rate, out_path)
        print(f"\n[figure] wrote audio-only grid (waveform+STFT) → {saved}")
    else:
        print("\n[figure] skipped (--no-figure)")

    print(
        "\nTip: compare probe vs robot waveform amplitude (shared y-lim per class) "
        "and STFT brightness (shared absolute dB scale). "
        "Robot contact is often quieter / spectrally different than hand-held probe."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
