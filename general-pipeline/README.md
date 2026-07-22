# general-pipeline

Portable **audio + image** fusion framework (domain shift **or** IID), rebuilt as an 8-stage E2E pipeline with **disk artifacts** for cross-run and **ablation**.

Class interactions are **declarative** (named classes, gates, protect sets). Fine-tuned numbers may be **locked** in the recipe with explicit `*_meaning` fields — they are not magic literals in Python.

## Guarantee (short)

| Guaranteed | Not guaranteed |
|---|---|
| Stage contract, artifact I/O, **class-interaction program interpreter**, ablation | Tree numeric locks transferring to a new domain |
| Recipe can redefine `when_pred_in → set_pred_to` without code changes | Bit-match 0.8508 without tree sealed features |

Details: [`docs/PIPELINE.md`](docs/PIPELINE.md) · [`docs/CLASS_INTERACTIONS.md`](docs/CLASS_INTERACTIONS.md).

## Layout

```text
general-pipeline/
  configs/           # recipes (tree claim + generic template)
  core/              # schema, artifacts, metrics, pool, paths
  stages/            # 01..08
  pipelines/         # fusion_cascade + ablation orchestration
  runners/           # CLI entrypoints
  docs/              # PIPELINE / ABLATION / ADAPT_NEW_DATASET
  artifacts/runs/    # written at runtime
```

## Quick start

From **project root** (`audio_fusion_v2_only/`):

```bash
# A) Tree paper claim (asymmetric residual — higher F1, class favoritism)
python general-pipeline/runners/run_e2e.py
python general-pipeline/runners/run_ablation.py

# B) Symmetric general AUDIO-ONLY + FUSION (prefer contact group; equal leaf/trunk/twig)
python general-pipeline/runners/run_symmetric_pair.py
# caches features/OOF under artifacts/runs/symmetric_{audio_only,fusion}/
```

- Tree claim Macro F1 ≈ **0.8508** (asymmetric residual — not equal-contact).  
- Symmetric pair (robot target): see `artifacts/runs/symmetric_pair_summary.json`  
  (audio-only & fusion, contact-prefer logit boost). Details: [`docs/SYMMETRIC_CONTACT_PIPELINE.md`](docs/SYMMETRIC_CONTACT_PIPELINE.md).

## Outputs you care about

| Path | Content |
|---|---|
| `artifacts/runs/<recipe>/final_metrics.json` | Locked test metrics |
| `artifacts/runs/<recipe>/stages/03_features/` | Cached modality `X` |
| `artifacts/runs/<recipe>/stages/05_base_probs/` | Base soft/hard |
| `artifacts/runs/<recipe>/stages/06_detectors/` | Detector scores + pickles |
| `artifacts/runs/<recipe>/stages/07_fusion/full/` | Preds + score dumps |
| `artifacts/runs/<recipe>/ablations/summary.csv` | Ablation table |

## New dataset

1. Copy `configs/generic_multimodal_template.json`
2. Follow [`docs/ADAPT_NEW_DATASET.md`](docs/ADAPT_NEW_DATASET.md)
3. Re-select HPs on source; run E2E + ablation

## Pipelines registry

See `pipelines/registry.json` for stage list and entrypoints.
