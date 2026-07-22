# Symmetric contact / non-contact pipeline (no material-class favoritism)

## Policy (goal)

- **Allowed:** prefer **contact** over **non-contact** (binary structure).
- **Forbidden:** prefer leaf over trunk over twig (or any subset of contact).
- If a rule touches material classes, it must apply **identically to all 3**.

## Shipped runners

```bash
# both audio-only + fusion (caches features / OOF / scores under artifacts/runs/)
python general-pipeline/runners/run_symmetric_pair.py
python general-pipeline/runners/run_symmetric_pair.py --force-retrain

# single
python general-pipeline/runners/run_symmetric_pair.py --only audio
python general-pipeline/runners/run_symmetric_pair.py --only fusion
```

Recipes:

- `configs/symmetric_audio_only.json` — audio features only (+ optional audio v2 soft backbone + logit_boost)
- `configs/symmetric_fusion.json` — audio + image; **dual-head group lift** + **mm residual contact** + optional **SSL soft blend** (source-selected τ, w)

### Fusion decode (improved)

```text
primary soft = v2 p_meta (audio multi-head backbone on target)
aux soft     = multiclass(audio_ssl) on pooled SSL features (source-fit)
soft = w · primary + (1−w) · aux     # equal-contact ensemble; w from source
optional dual_head:
  if pred_m == ambient and pred_h ∈ contact:
      pred ← argmax_{contact} p_h     # equal among leaf/trunk/twig
residual:
  if pred == ambient and P(contact|mm) ≥ τ:
      pred ← argmax_{contact} soft    # equal among leaf/trunk/twig
Selection (source only):
  1) thr / score_mode on primary audio-OOF proxy
  2) freeze thr; pick blend weight w on primary×aux OOF
```

## Assumptions (what we know / do not know)

| Known a priori | Unknown (must not bake into rules) |
|---|---|
| 4 labels; partition **non-contact** vs **contact** | Which of leaf / trunk / twig is “easier”, “safer”, or should be preferred |
| Contact group size ≥ 2 (here 3) | Per-class residual thresholds, one-class protect, one-class lift target |
| Domain shift or IID protocol | Tree paper HPs (`b_leaf`, ambient→trunk, …) |

## Design laws

1. Detectors are **binary contact** only (`positive = full {leaf,trunk,twig}`).
2. Decode **logit_boost**:  
   `logit[c] += γ · contact_score` for **every** contact class `c` (same γ).  
   Then `pred = argmax logit`.  
   → prefers contact as a **group**; never prefers one material class.
3. Optional residual mode: ambient + high contact_score → `argmax` over **full** contact group.
4. γ (or thr) selected on **source OOF only**; target opened once.
5. Soft backbone may be learned and/or domain-strong audio segment soft (`v2`) — still decoded symmetrically.

---

## E2E pipeline (cached stages)

```text
01 schema     class_groups + equal-contact policy
02 split      source / target manifests + y
03 features   modality X caches + stacked_X  (skip re-extract if present)
04 pool       segment mean pool
05 base       multi-class OOF soft (+ optional v2 soft for target)
06 detectors  binary contact OOF/full (mm; fusion also image; score = max)
07 fusion     logit_boost / residual / hierarchical (source-selected γ or thr)
08 eval       target metrics + ablations (γ=0 baseline, etc.)
```

Artifacts: `general-pipeline/artifacts/runs/<recipe_id>/stages/...`

### Why this is not the paper tree cascade

| Tree claim (biased) | Symmetric general |
|---|---|
| ambient → **trunk** | ambient → **argmax among all contact** |
| protect **trunk** only | protect **none** or **all contact** |
| `b_leaf = -1.3` | all contact biases **equal** (0) |
| detectors trunk-vs-rest | detectors **contact-vs-rest** only |
| prefer hier trunk head | **argmax soft** |

---

## Recipe file

`configs/symmetric_contact4_general.json`

### Minimal mental model of the recipe

```yaml
class_groups:
  non_contact: [ambient]
  contact: [leaf, trunk, twig]    # treated as one exchangeable set

base_decode: argmax_soft

detectors:                        # only binary contact
  - contact_score_mm
  - contact_score_image

cascade:
  - lift_to_group_argmax (mm)
  - lift_to_group_argmax (image)

material:
  apply_when: all contact
  protect: []
  bias: {leaf:0, trunk:0, twig:0}
```

### What you are allowed to tune (without breaking symmetry)

| Knob | Role |
|---|---|
| `τ_mm`, `τ_img` | When non-contact may become contact |
| detector `C` | Regularization of **binary** heads |
| feature packs | Which modalities feed binary contact |
| base model OOF | Soft multi-class quality (still decoded by argmax) |
| temperature (shared) | Same for all contact classes |

### What you must not add

- `set_pred_to: trunk` (or leaf/twig)  
- `positive_class: trunk` residual head  
- `protect_classes: [trunk]`  
- unequal `logit_bias`  
- `prefer_class_from_head` with a contact class  

---

## End-to-end process (how to run on a *new* dataset)

1. **Define schema**  
   `class_names`, `class_groups.contact` / `non_contact`.

2. **Split protocol**  
   domain_shift or iid; freeze target.

3. **Extract features**  
   same packs for all rows; no class token from filenames.

4. **Train base multi-class on source (OOF)**  
   export `p_meta` (N×C). No class-prior hacks in decode.

5. **Fit binary contact detectors on source only**  
   `y_contact = 1[y ∈ contact]`.

6. **Select BINARY thresholds on source (group CV)**  
   maximize source macro-F1 / cascade gain **without** reading target.  
   Do **not** grid per-class biases unless you drop `equal_contact`.

7. **Lock recipe** (`locked: true`) → one target open.

8. **Ablation**  
   drop contact_lift steps, material, modalities — still no class-specific axis.

```bash
python general-pipeline/runners/run_e2e.py \
  --recipe general-pipeline/configs/symmetric_contact4_general.json

python general-pipeline/runners/run_ablation.py \
  --recipe general-pipeline/configs/symmetric_contact4_general.json
```

---

## Honest performance note

On the **tree** sealed features this recipe is a **fair baseline**, not the paper claim (~0.85).  
Paper performance used **asymmetric** residual structure (ambient→trunk, protect trunk, leaf bias).  
Symmetric design trades that inductive bias for **transferability / honesty** when you do not know which contact class to favor.
