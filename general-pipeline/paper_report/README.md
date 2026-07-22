# Paper report — two Springer-style Vietnamese drafts

## Manuscripts (≤10 pages each)

| File | PDF | Role |
|---|---|---|
| **`audio.tex`** | `audio.pdf` (7 pp) | Audio-only under hand→robot shift; FFT/STFT/MFCC diagnosis; augmentation vs DANN/CDAN; beats AST/CLAP |
| **`fusion.tex`** | `fusion.pdf` (7 pp) | Multimodal equal-contact fusion; single-frame vision risk; dataset exemplars; locked fusion results |
| `latex.tex` | (legacy) | Old single draft — superseded |

Style: Springer `svjour3` (class files in `./` and `springer/`). Tone modeled on Spears et al. arXiv:2505.12665 + standard robotics AV papers. **Not** based on `paper_draft_elsevier.pdf`.

## Build

```bash
cd general-pipeline/paper_report
# optional figures
python make_figures.py          # metric charts (legacy helper)
python -c "exec(open('..').read())"  # or regenerate exemplars via prior script

xelatex audio.tex
xelatex fusion.tex
```

Structural tests:

```bash
python general-pipeline/paper_report/test_papers_structure.py
```

## Key locked numbers (traceable)

**Audio paper (symmetric equal-contact audio-only locked):** macro **0.749** (0.7487), binary **0.923** (robot n=2219); Spears AST 0.52 / CLAP 0.35 / DualAudio 0.53. Older specimen-only path ~0.70 is superseded.

**Fusion paper (equal-contact general-pipeline):** fusion macro **0.810** / binary **0.990**; audio-only same policy **0.749** / **0.923**; fair soft fusion **0.510**.

Split table (user): train 10676 / 1964 seg; test 2218 / 264 seg.

## Figures

- `figures/fig_class_dist.*` — label distribution (audio)
- `figures/fig_audio_results.*` — baseline comparison (audio)
- `figures/fig_image_exemplars.jpg` — real `@dataset` samples hand+robot (fusion)
- `figures/fig_fusion_results.*` — fusion vs audio (fusion)
