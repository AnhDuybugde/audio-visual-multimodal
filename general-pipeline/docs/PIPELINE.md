# General Multimodal Pipeline

## Guarantee (what is portable vs what is not)

**Portable (framework):** The 8-stage contract, artifact layout, domain-shift protocol, cascade fusion *shape*, and ablation harness work for **any** audio+image classification dataset — with or without domain shift — as long as you provide:

1. CSV manifests (`audio_file`, `image_file`, `category`)
2. Feature matrices aligned row-wise with manifests
3. A base multi-class segment soft-score artifact (`segment_ids`, `pred_h`, `pred_m`, `p_meta`)
4. Hyperparameters **re-selected on the source/selection split** (not copied blindly from tree)

**Not auto-portable (must re-fit / re-select):**

| Piece | Why |
|---|---|
| `b_leaf`, thresholds | Tree-specific residual statistics |
| Detector `C` / feature mix | Domain gap differs |
| Base v2 segment stack | Task-specific OOF models |
| Class names / group regex | Dataset-specific |

**Bottom line:** the *pipeline design* generalizes; the *frozen tree numbers* do not. Use `configs/generic_multimodal_template.json` for a new domain.

---

## Big picture

```text
 raw media + CSV
       │
       ▼
 [01 schema] ── contract: classes, columns, domain rules
       │
       ▼
 [02 split] ── source (train/select) vs target (locked test)
       │
       ▼
 [03 features] ── audio / SSL / image X matrices (cached)
       │
       ▼
 [04 pool] ── window → segment mean (decision unit)
       │
       ▼
 [05 base probs] ── multi-class soft backbone
       │
       ▼
 [06 detectors] ── binary residual heads (source-only fit)
       │
       ▼
 [07 fusion] ── cascade: base → amb-lift → secondary → material
       │
       ▼
 [08 eval] ── single open of target + metrics + predictions
       │
       ▼
   ablation (reuse artifacts, knock out steps/modalities)
```

---

## Why each stage exists (and not another)

### 01 — Schema

| | |
|---|---|
| **Role** | Freeze class order, CSV columns, group-key regex, claim protocol. |
| **Why first** | Every array index and leak rule depends on this. |
| **Why not skip** | Silent label remap / group parse bugs. |
| **Why not “infer from filenames”** | Filename class tokens = leakage under domain shift. |

### 02 — Split

| | |
|---|---|
| **Role** | Materialize source vs target tables + labels + segment keys. |
| **Domain shift** | Source only for fitting/HP; target never in selection. |
| **IID** | Same schema, still a locked holdout test after selection. |
| **Why not random mix each run** | Non-reproducible claims; test peeking. |

### 03 — Features

| | |
|---|---|
| **Role** | Load (or extract once) modality embeddings: handcrafted audio, SSL audio, image. |
| **Why cache** | Reuse across fusion trials and ablations without re-encoding media. |
| **Why not end-to-end fine-tune here** | E2E DL is optional upstream; this pipeline is **late/cascade fusion** over frozen embeds + base OOF. |
| **Why multiple modalities** | Different failure modes (contact vs material vs domain noise). |

### 04 — Pool

| | |
|---|---|
| **Role** | Mean-pool windows → segment (or other group). |
| **Why mean not max** | Max is brittle to one noisy window; mean matches soft-score pooling. |
| **Why not fuse at window only** | Base artifact and claim metrics are segment-consistent; windows inherit segment pred. |

### 05 — Base probabilities

| | |
|---|---|
| **Role** | Multi-class backbone soft/hard predictions. |
| **Why needed** | Binary lifts cannot invent full leaf/twig/trunk structure alone. |
| **Why not retrain every E2E** | OOF stack is expensive; sealed npz is the interface. Retrain offline → rewrite npz. |
| **Why not skip base** | Ablation `no_base` / `base_only` quantifies backbone value. |

### 06 — Detectors

| | |
|---|---|
| **Role** | Source-only logistic residual heads: trunk score, contact score, image trunk, image contact. |
| **Why binary residual** | Domain-shift errors often collapse to “false ambient”; binary fix is sample-efficient. |
| **Why not full multi-class early fusion** | Higher capacity overfits source domain; harder to lock honestly. |
| **Why source-only fit** | Target fit = test leakage under domain_shift protocol. |

### 07 — Fusion cascade

| | |
|---|---|
| **Role** | Ordered rules: start base → lift false ambient (multi-modal) → secondary image lift → material leaf bias with trunk protected. |
| **Why cascade ≠ flat blend** | Blend mixes incompatible error modes; cascade applies fixes **only where base failed** (ambient). |
| **Why order fixed** | Earlier stages define which rows later stages may touch (protect trunk). |
| **Why material last** | Only redecode leaf/twig; never overwrite confident trunk. |

### 08 — Lock + eval

| | |
|---|---|
| **Role** | One open of target; write metrics + `predictions.csv`. |
| **Why single open** | Multiple peeks ≈ implicit HP search on test. |
| **Why store everything** | Downstream ablation/compare without re-touching media. |

---

## Artifact layout (for cross-run)

```text
general-pipeline/artifacts/runs/<recipe_id>/
  recipe.frozen.json
  stages/
    01_schema/schema.json
    02_split/{source,target}_manifest.csv  *_y.npy  *_segment_keys.npy
    03_features/{mod}_{source,target}_X.npy  feature_index.json
    04_pooled/{mod}_*_X_pooled.npy  *inverse.npy  *y_pooled.npy
    05_base_probs/target_pred_base.npy  target_p_meta.npy  ...
    06_detectors/detector_*.pkl  target_{ts,cs,bin,tr}.npy  X_amb_*.npy
    07_fusion/<variant>/{pred_rows,pred_segment,scores_*,soft_meta,snap_*}.npy
    08_eval/<variant>/{metrics.json,predictions.csv}
  ablations/summary.json  summary.csv
  final_metrics.json
```

Any stage can be re-read to start mid-pipeline (e.g. re-run fusion only).

---

## Mapping to this repo’s tree recipes

| General stage | Tree paper path |
|---|---|
| Features | total240 + wav2vec2 + CLIP |
| Base | `segment_rule_stack_v2_base_segment_outputs.npz` |
| Cascade | clear_pipeline / paper_claim_v2 |
| Expected F1 | Macro F1 ≈ **0.8508** on robot (n=2219) |

Audio-only late-blend (F1 ≈ 0.70) is a **different recipe** (probability blend of audio sources only). Same stage skeleton, different stage-05/07 implementations — not required for multimodal guarantee.
