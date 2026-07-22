#!/usr/bin/env python3
"""Generate data-driven paper figures: classical features, pipeline placeholder,
ambient/contact same-specimen image pairs.

Run: python general-pipeline/paper_report/make_data_figures.py
"""

from __future__ import annotations

from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "dataset" / "audio_visual_dataset_default" / "audio"
IMG = ROOT / "dataset" / "audio_visual_dataset_default" / "images"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# leaf/trunk/twig: true contact phase in filename; ambient: ambient phase
AUDIO_PICKS = {
    "ambient": "ambient_segment_1_window_0_ambient.wav",
    "leaf": "leaf1_1_segment_1_window_2_contact.wav",
    "trunk": "trunk1.6_1_segment_9_window_2_contact.wav",
    "twig": "twig7_segment_3_window_2_contact.wav",
}


def load_mono(path: Path, sr_target: int = 16000):
    y, sr = sf.read(str(path), always_2d=False)
    if getattr(y, "ndim", 1) > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    if sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
        sr = sr_target
    peak = float(np.max(np.abs(y))) + 1e-9
    return y / peak, sr


def plot_fft(ax, y, sr):
    n = len(y)
    spec = np.abs(np.fft.rfft(y * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = freqs <= 8000
    ax.plot(freqs[mask], 20 * np.log10(spec[mask] + 1e-10), color="#1f4e79", lw=0.8)
    ax.set_xlim(0, 8000)
    ax.set_ylabel("dB", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.25)


def plot_stft(ax, y, sr):
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=128))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    ax.imshow(
        S_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0, len(y) / sr, 0, sr / 2],
    )
    ax.set_ylim(0, 8000)
    ax.tick_params(labelsize=6)


def plot_mfcc(ax, y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=512, hop_length=128)
    ax.imshow(
        mfcc,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[0, len(y) / sr, 0, mfcc.shape[0]],
    )
    ax.tick_params(labelsize=6)


def make_features() -> Path:
    fig, axes = plt.subplots(4, 3, figsize=(9.4, 8.6), constrained_layout=True)
    for i, (cls, fname) in enumerate(AUDIO_PICKS.items()):
        path = AUD / fname
        if not path.is_file():
            raise FileNotFoundError(path)
        y, sr = load_mono(path)
        plot_fft(axes[i, 0], y, sr)
        plot_stft(axes[i, 1], y, sr)
        plot_mfcc(axes[i, 2], y, sr)
        phase = "contact" if "contact" in fname else "ambient"
        stem = path.stem.split("_window_")[0]
        axes[i, 0].set_ylabel(
            f"{cls}\n{stem}\n({phase})",
            fontsize=7,
            rotation=0,
            labelpad=46,
            va="center",
        )
        if i == 0:
            axes[i, 0].set_title("FFT (magnitude)", fontsize=9)
            axes[i, 1].set_title("STFT (dB)", fontsize=9)
            axes[i, 2].set_title("MFCC", fontsize=9)
        axes[i, 0].set_xlabel("Hz" if i == 3 else "", fontsize=7)
        axes[i, 1].set_xlabel("s" if i == 3 else "", fontsize=7)
        axes[i, 2].set_xlabel("s" if i == 3 else "", fontsize=7)

    fig.suptitle(
        "Classical views on real clips (leaf/trunk/twig: contact windows)",
        fontsize=11,
    )
    out = OUT / "fig_features_classical.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_pipeline_placeholder() -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linestyle("--")
        spine.set_linewidth(1.2)
        spine.set_color("#666666")
    ax.text(
        0.5,
        0.58,
        "Chỗ dành cho sơ đồ pipeline",
        ha="center",
        va="center",
        fontsize=13,
        color="#444444",
        fontstyle="italic",
    )
    ax.text(
        0.5,
        0.36,
        "Gợi ý khối: Audio → FFT / STFT / MFCC (+ aug) → classifiers\n"
        "→ hòa soft / group consensus → nhãn 4 lớp",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#666666",
    )
    ax.set_facecolor("#fafafa")
    out = OUT / "fig_pipeline_placeholder.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(OUT / "fig_pipeline_placeholder.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def resolve_pairs():
    pairs = [
        (
            "leaf",
            "leaf1.2_1_segment_1_window_0_ambient.jpg",
            "leaf1.2_1_segment_0_window_0_contact.jpg",
        ),
        (
            "trunk",
            "trunk1.6_1_segment_11_window_2_ambient.jpg",
            "trunk1.6_1_segment_9_window_0_contact.jpg",
        ),
        (
            "twig",
            "twig7_segment_0_window_0_ambient.jpg",
            "twig7_segment_3_window_0_contact.jpg",
        ),
    ]
    # fix twig ambient if missing
    amb = IMG / pairs[2][1]
    if not amb.is_file():
        cands = sorted(IMG.glob("twig7*_ambient.jpg"))
        if not cands:
            cands = sorted(IMG.glob("twig*_ambient.jpg"))
        if not cands:
            raise FileNotFoundError("no twig ambient image")
        pairs[2] = ("twig", cands[0].name, pairs[2][2])
    for cls, a, c in pairs:
        if not (IMG / a).is_file():
            raise FileNotFoundError(a)
        if not (IMG / c).is_file():
            raise FileNotFoundError(c)
    return pairs


def make_ambient_contact_pairs() -> Path:
    pairs = resolve_pairs()
    fig, axes = plt.subplots(3, 2, figsize=(7.6, 8.4))
    for i, (cls, a, c) in enumerate(pairs):
        for j, (name, title) in enumerate([(a, "ambient"), (c, "contact")]):
            im = Image.open(IMG / name).convert("RGB")
            w, h = im.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            im = im.crop((left, top, left + side, top + side))
            im = im.resize((480, 480), Image.Resampling.LANCZOS)
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            short = name.replace(".jpg", "")
            axes[i, j].set_title(f"{title}: {short}", fontsize=6.2)
            for spine in axes[i, j].spines.values():
                spine.set_linewidth(0.6)
        axes[i, 0].set_ylabel(
            cls, fontsize=11, fontweight="bold", rotation=0, labelpad=28, va="center"
        )

    fig.suptitle(
        "Same specimen: ambient vs contact windows (phase in filename)",
        fontsize=10,
        y=0.995,
    )
    plt.tight_layout()
    out = OUT / "fig_ambient_contact_pairs.jpg"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    print("features:", make_features())
    print("pipeline:", make_pipeline_placeholder())
    print("pairs:", make_ambient_contact_pairs())


if __name__ == "__main__":
    main()
