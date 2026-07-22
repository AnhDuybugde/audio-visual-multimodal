# Adapt to another multimodal dataset

## Checklist

1. **CSV format** with columns for audio path, image path, label (rename via schema).
2. **Splits**
   - Domain shift: `source_csv` / `target_csv` different domains.
   - IID: same domain file, but carve a locked test (two CSVs) before any selection.
3. **Extract features** (outside or plug into stage 03):
   - `audio_handcrafted`: any fixed-dim audio vector (row = CSV row)
   - `audio_ssl`: wav2vec2/HuBERT mean‖std or similar
   - `image`: CLIP / timm embedding
4. **Train base multi-class OOF** on source; export NPZ:

```python
np.savez(
    "base_segment_outputs.npz",
    segment_ids=segment_ids.astype(str),  # group keys
    pred_h=pred_h.astype(np.int64),
    pred_m=pred_m.astype(np.int64),
    p_meta=p_meta.astype(np.float64),    # (N_seg, C)
)
```

5. **Copy** `configs/generic_multimodal_template.json` → `configs/my_task.json` and fill paths.
6. **Select HPs on source only** (group CV): thresholds + `b_leaf` (or disable material if C=2).
7. **Run**

```bash
python general-pipeline/runners/run_e2e.py --recipe general-pipeline/configs/my_task.json
python general-pipeline/runners/run_ablation.py --recipe general-pipeline/configs/my_task.json
```

8. **Report** `final_metrics.json` + ablation `summary.csv`.

## Domain shift vs no domain shift

| Mode | `protocol.mode` | Fit detectors on | Open target |
|---|---|---|---|
| Domain shift | `domain_shift` | source only | once after lock |
| Same domain | `iid` | train fold only | locked holdout once |

The code path is the same; honesty rules live in the recipe protocol + your selection script (HP search must not read target labels).

## Minimal class / binary tasks

- If only 2 classes: set `class_names` length 2; material leaf bias may be disabled (`use_material=false` in ablation/full flags).
- If no windows: set `group_strip_regex` so each file is its own group (e.g. a regex that never matches).

## What you should *not* copy from tree

- Exact `b_leaf=-1.3`, `ts_th=0.5`, …
- Assumption that “ambient → trunk” is the residual (your residual class may differ — edit cascade rules in `s07` if needed).
