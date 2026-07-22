#!/usr/bin/env python3
"""Generate paper figures from locked symmetric-pipeline metrics.

Run from repo root or this folder:
  python general-pipeline/paper_report/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Locked robot target (n=2219), legacy equal-contact decode + accepted v2 soft
# Sources: memory.md, RESULTS_SYMMETRIC.md, symmetric_pair_summary_legacy_v2.json
AUDIO = {
    "macro": 0.7487,
    "binary": 0.9231,
    "acc": 0.8179,
    "contact_macro": 0.6881,
    "per_class": {"ambient": 0.9305, "leaf": 0.8510, "trunk": 0.5551, "twig": 0.6583},
}
FUSION = {
    "macro": 0.8102,
    "binary": 0.9896,
    "acc": 0.8716,
    "contact_macro": 0.7543,
    "per_class": {"ambient": 0.9898, "leaf": 0.8170, "trunk": 0.7838, "twig": 0.6502},
}
FAIR_FUSION = {"macro": 0.5103, "binary": 0.9743}
FAIR_AUDIO = {"macro": 0.4729, "binary": 0.8932}
PAPER_ASYM = {"macro": 0.8508, "binary": 0.9660}
BASE_ARGMAX = {"macro": 0.7528, "binary": 0.9083}

STORY = [
    ("Audio-only\n(full)", 0.7487, 0.9231),
    ("Argmax soft\nbackbone", 0.7528, 0.9083),
    ("Hai head\n(chỉ dual)", 0.7674, 0.9305),
    ("Residual mm\n(chỉ residual)", 0.7753, 0.9896),
    ("Dual +\nresidual", 0.7864, 0.9896),
    ("Full +\nblend SSL", 0.8102, 0.9896),
]

ABLATION = [
    ("Argmax soft\nđã blend", 0.7219, 0.9013),
    ("Chỉ dual-head", 0.7674, 0.9305),
    ("Chỉ residual", 0.7753, 0.9896),
    ("Không blend SSL", 0.7864, 0.9896),
    ("Ngưỡng 0.45", 0.7891, 0.9648),
    ("Full (τ=0.55)", 0.8102, 0.9896),
    ("Ngưỡng 0.65", 0.7901, 0.9729),
]

# Robot window-level confusion (fusion full)
CM_FUSION = np.array(
    [
        [1119, 0, 0, 13],
        [0, 259, 20, 14],
        [10, 0, 319, 132],
        [0, 82, 14, 237],
    ],
    dtype=float,
)
CLASSES = ["ambient", "leaf", "trunk", "twig"]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 160,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COLORS = {
    "macro": "#1f77b4",
    "binary": "#2ca02c",
    "audio": "#4c72b0",
    "fusion": "#dd8452",
    "fair": "#55a868",
    "paper": "#c44e52",
    "gray": "#8c8c8c",
}


def fig_headline_bars() -> None:
    labels = [
        "Audio-only\nequal-contact",
        "Fusion\nequal-contact",
        "Paper fusion\n(asymmetric)",
        "Fair fusion\n(soft sạch)",
        "Fair audio",
    ]
    macros = [AUDIO["macro"], FUSION["macro"], PAPER_ASYM["macro"], FAIR_FUSION["macro"], FAIR_AUDIO["macro"]]
    binaries = [AUDIO["binary"], FUSION["binary"], PAPER_ASYM["binary"], FAIR_FUSION["binary"], FAIR_AUDIO["binary"]]
    colors = [COLORS["audio"], COLORS["fusion"], COLORS["paper"], COLORS["fair"], COLORS["gray"]]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    b1 = ax.bar(x - width / 2, macros, width, label="Macro-F1 4 lớp", color=colors, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(
        x + width / 2,
        binaries,
        width,
        label="Binary F1 (ambient/contact)",
        color=[c for c in colors],
        alpha=0.4,
        edgecolor="0.3",
        linewidth=0.5,
        hatch="//",
    )
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("F1")
    ax.set_title("Robot target ($n{=}2219$): so sánh pipeline khóa")
    ax.axhline(0.9, color="#888", ls="--", lw=0.9)
    ax.text(len(labels) - 0.5, 0.91, "mục tiêu 0.9", fontsize=7.5, color="#666", ha="right")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = OUT / "fig_headline.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(OUT / "fig_headline.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def fig_story_steps() -> None:
    labels = [s[0] for s in STORY]
    macros = [s[1] for s in STORY]
    binaries = [s[2] for s in STORY]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.plot(x, macros, "o-", color=COLORS["macro"], lw=2, ms=7, label="Macro-F1 4 lớp")
    ax.plot(x, binaries, "s--", color=COLORS["binary"], lw=1.6, ms=6, label="Binary F1")
    for i, (m, b) in enumerate(zip(macros, binaries)):
        ax.annotate(f"{m:.3f}", (i, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.68, 1.03)
    ax.set_ylabel("F1")
    ax.set_title("Câu chuyện ablation: từ audio-only đến fusion đầy đủ")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    # highlight plateau
    ax.axhline(0.8102, color=COLORS["fusion"], ls=":", lw=1, alpha=0.7)
    fig.tight_layout()
    path = OUT / "fig_story.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(OUT / "fig_story.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def fig_ablation() -> None:
    labels = [a[0] for a in ABLATION]
    macros = [a[1] for a in ABLATION]
    binaries = [a[2] for a in ABLATION]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    colors_m = [COLORS["fusion"] if "Full" in lab else COLORS["macro"] for lab in labels]
    ax.bar(x - width / 2, macros, width, color=colors_m, label="Macro-F1", edgecolor="white")
    ax.bar(x + width / 2, binaries, width, color=COLORS["binary"], alpha=0.55, label="Binary F1", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0.65, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("Ablation fusion (cùng soft backbone, robot $n{=}2219$)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    for i, m in enumerate(macros):
        ax.text(i - width / 2, m + 0.008, f"{m:.3f}", ha="center", fontsize=6.5, rotation=0)
    fig.tight_layout()
    path = OUT / "fig_ablation.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(OUT / "fig_ablation.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def fig_per_class() -> None:
    classes = CLASSES
    a = [AUDIO["per_class"][c] for c in classes]
    f = [FUSION["per_class"][c] for c in classes]
    x = np.arange(len(classes))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(x - width / 2, a, width, label="Audio-only", color=COLORS["audio"], edgecolor="white")
    ax.bar(x + width / 2, f, width, label="Fusion", color=COLORS["fusion"], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 theo lớp")
    ax.set_title("F1 từng lớp: audio-only vs fusion (equal-contact)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    for i, (va, vf) in enumerate(zip(a, f)):
        ax.text(i - width / 2, va + 0.02, f"{va:.2f}", ha="center", fontsize=7)
        ax.text(i + width / 2, vf + 0.02, f"{vf:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    path = OUT / "fig_per_class.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(OUT / "fig_per_class.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def fig_confusion() -> None:
    cm = CM_FUSION
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, mat, title in [
        (axes[0], cm, "Số lượng (window)"),
        (axes[1], cm_norm, "Chuẩn hóa theo hàng (recall)"),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() if mat is cm else 1.0)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title(title, fontsize=10)
        for i in range(4):
            for j in range(4):
                val = mat[i, j]
                txt = f"{int(val)}" if mat is cm else f"{val:.2f}"
                color = "white" if val > (mat.max() * 0.55) else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Ma trận nhầm lẫn fusion equal-contact (robot)", y=1.02, fontsize=11)
    fig.tight_layout()
    path = OUT / "fig_confusion.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(OUT / "fig_confusion.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def fig_fair_vs_legacy() -> None:
    """Honesty panel: soft backbone fairness vs score."""
    labels = ["Legacy soft\n+ equal decode", "Fair soft\n+ equal decode"]
    macros = [FUSION["macro"], FAIR_FUSION["macro"]]
    bins_ = [FUSION["binary"], FAIR_FUSION["binary"]]
    leaf = [0.817, 0.193]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.bar(x - width, macros, width, label="Macro-F1", color=COLORS["macro"])
    ax.bar(x, bins_, width, label="Binary F1", color=COLORS["binary"], alpha=0.7)
    ax.bar(x + width, leaf, width, label="Leaf F1", color="#e377c2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1")
    ax.set_title("Disclosure: bỏ bias soft → rơi macro (~0.30), binary vẫn cao")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    for i in range(len(labels)):
        for dx, v in zip((-width, 0, width), (macros[i], bins_[i], leaf[i])):
            ax.text(i + dx, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    path = OUT / "fig_fair_vs_legacy.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(OUT / "fig_fair_vs_legacy.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def fig_error_budget() -> None:
    """Simple stacked conceptual bars: binary room vs material residual."""
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    # relative conceptual error composition for full fusion
    # binary ~0.99 so ambient/contact error small; material drives macro gap to 1.0
    cats = ["Audio-only", "Fusion full", "Oracle material\n(contact đúng)"]
    ambient_ok = [0.93, 0.99, 0.99]
    material_ok = [0.69, 0.75, 0.99]  # contact macro-ish / oracle
    overall = [0.75, 0.81, 0.99]

    x = np.arange(len(cats))
    ax.bar(x, overall, color=[COLORS["audio"], COLORS["fusion"], COLORS["fair"]], edgecolor="white", width=0.55)
    for i, v in enumerate(overall):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro-F1 (xấp xỉ)")
    ax.set_title("Ngân sách lỗi: binary gần bão hòa; headroom còn ở material soft")
    ax.axhline(0.9, color="#888", ls="--", lw=0.9)
    ax.text(2.35, 0.91, "0.9", fontsize=8, color="#666")
    note = (
        "Oracle: giữ binary hiện tại, sửa đúng mọi material\n"
        "khi cả pred+true đều contact → macro ≈ 0.99 (không ship)."
    )
    ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=7.5, color="#444", va="bottom")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = OUT / "fig_error_budget.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(OUT / "fig_error_budget.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    fig_headline_bars()
    fig_story_steps()
    fig_ablation()
    fig_per_class()
    fig_confusion()
    fig_fair_vs_legacy()
    fig_error_budget()
    print(f"\nAll figures in: {OUT}")


if __name__ == "__main__":
    main()
