# Paper reproduction notebooks (parallel-friendly)

## Kaggle path fix

Each notebook **embeds** `src/paper` and auto-writes it to:

`/kaggle/working/_av_paper_repo`

if the repo is not already on disk. You do **not** need to attach the GitHub repo
just to import code (you still need the **audio-visual dataset** input).

## Layout (5 GPUs ideal)

| Notebook | GPU | What it trains |
| -------- | --- | -------------- |
| `00_shared_setup.ipynb` | CPU | Fixed segment splits (once) |
| `01_image_vit.ipynb` | GPU0 | Image ViT scratch + pretrained |
| `02_audio_ast.ipynb` | GPU1 | AST scratch + pretrained |
| `03_audio_clap.ipynb` | GPU2 | CLAP scratch + pretrained |
| `04_audio_dual.ipynb` | GPU3 | DualAudio scratch + pretrained |
| `05_av_fusion.ipynb` | GPU4 | AV fusion scratch + pretrained |
| `06_aggregate_tables.ipynb` | CPU | Table I + II |

## Order

1. Run `00_shared_setup.ipynb`
2. Run `01`–`05` in parallel (different GPU sessions)
3. Run `06_aggregate_tables.ipynb`

## Env

```text
PAPER_SMOKE=1
PAPER_FORCE_RERUN=1
```

## Data path

`/kaggle/input/datasets/duyem54/visual-audio/dataset`
