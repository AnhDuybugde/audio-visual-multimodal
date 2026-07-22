# Class interactions (declarative fusion)

## Principle

Fine-tuned **numbers** may be locked.  
**Semantics** must never be hard-coded as `pred == 0` / `= 2` / `b_leaf`.

Everything is:

1. **Named classes** from `schema.class_names`
2. **Named detectors** with `positive_classes` + feature packs + fit knobs
3. **Cascade steps**: `when_pred_in → set_pred_to` under **gates** on named scores
4. **Material decode**: bias among interacting classes; `protect_classes` never rewritten
5. **Parameter catalog**: every float has a `scope` + `meaning`

## Interaction graph (tree recipe example)

```text
                    base_decode
              prefer trunk from pred_h else pred_m
                         │
                         ▼
              ┌─────────────────────┐
   ambient ──►│ step amb_lift       │──► trunk
              │ gates:              │
              │  trunk_score_mm≥0.5 │
              │  max(contact_mm,    │
              │      contact_img)≥0.1│
              └─────────────────────┘
                         │ still ambient?
                         ▼
              ┌─────────────────────┐
   ambient ──►│ step secondary      │──► trunk
              │ trunk_img≥0.625     │
              │ contact_img≥0.75    │
              └─────────────────────┘
                         │
                         ▼
              material_decode (if pred ∈ {leaf,twig})
              protect: trunk
              logit_bias: leaf=-1.3, trunk=0, twig=0
```

## What “general” means here

| General | Task-specific (in recipe, not code) |
|---|---|
| Gate interpreter (`score op thr`, `max_of`) | Which classes rewrite which |
| Detector fit API | `positive_classes`, feature packs |
| Material bias engine | bias map + protect set |
| Parameter catalog export | locked numeric values |

For a new domain: **edit the graph**, do not edit Python class indices.

## Where to look after E2E

- `stages/01_schema/fusion_spec.json` — frozen interaction program
- `stages/01_schema/parameter_catalog.json` — all numbers + meanings
- `stages/07_fusion/full/interaction_log.json` — how many rows each step flipped
- `parameter_catalog.json` at run root (also after ablation)
