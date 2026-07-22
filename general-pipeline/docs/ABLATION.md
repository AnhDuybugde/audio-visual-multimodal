# Ablation design

## Goal

Prove **each cascade step and modality contributes**. If we remove a sub-step, Macro F1 should drop (or at least not improve under the locked protocol).

## Two axes

### A. Cascade step knock-out

Reuse **same** stored base preds + detector scores; only toggle flags:

| Variant | base | amb-lift | secondary | material | What it tests |
|---|---|---|---|---|---|
| `full` | ✓ | ✓ | ✓ | ✓ | Claim system |
| `base_only` | ✓ | | | | Backbone alone |
| `no_amb_lift` | ✓ | | ✓ | ✓ | Need multimodal amb residual? |
| `no_secondary` | ✓ | ✓ | | ✓ | Need CLIP secondary? |
| `no_material` | ✓ | ✓ | ✓ | | Need leaf bias? |
| `no_base` | | ✓ | ✓ | ✓ | Detectors without backbone |
| `amb_only_on_base` | ✓ | ✓ | | | Amb-lift incremental |
| `sec_only_on_base` | ✓ | | ✓ | | Secondary incremental |

**Why this axis is fair:** inputs identical; only rule graph changes → delta attributes to that step.

### B. Modality drop (re-fit amb detectors)

Rebuild `X_amb` without a modality, re-fit `ts`/`cs` on source, re-score target:

| Variant | Dropped | What it tests |
|---|---|---|
| `no_wav2vec2` | audio SSL | SSL audio value under domain shift |
| `no_image_in_amb` | image in amb pack (+ zero image secondary scores) | Vision contribution |
| `no_audio_handcrafted_in_amb` | robot_mix / total240 | Handcrafted audio value |

**Why re-fit:** zeroing a slice of a joint linear model is not the same as never having that feature; re-fit is the honest leave-modality-out.

## How to run

```bash
# full E2E then ablation
python general-pipeline/runners/run_e2e.py
python general-pipeline/runners/run_ablation.py

# one-shot (ablation auto-runs E2E if missing)
python general-pipeline/runners/run_ablation.py --force-e2e
```

Outputs:

- `artifacts/runs/<id>/ablations/summary.json`
- `artifacts/runs/<id>/ablations/summary.csv`
- Per-variant preds under `stages/07_fusion/<name>/` and metrics under `stages/08_eval/<name>/`

## Interpreting results

```text
drop_vs_full = full_f1 - variant_f1
```

- **Large positive drop** → that step/modality matters for the claim.
- **≈ 0** → redundant *on this dataset* (still keep if protocol simplicity / other datasets need it).
- **Negative drop** (variant better) → re-check HP lock; may indicate over-specialization or noise.

## Expected pattern (tree paper, approximate)

From clear architecture notes (not a substitute for your local ablation table):

| Remove | Rough F1 region |
|---|---|
| full | ~0.85 |
| −amb-lift | ~0.82 |
| −secondary | ~0.84 |
| −material | ~0.83 |
| −wav2vec2 | ~0.73 |

Your `run_ablation.py` recomputes exact numbers from current artifacts.

## Adding a new ablation

Edit recipe `ablation.variants` or `ablation.modality_drop` in the JSON, then re-run `run_ablation.py` (no need to re-extract features if stages 03–06 exist).
