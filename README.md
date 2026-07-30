# Audio-Visual Multimodal Contact Classification for Tree Structures in Agriculture

This repository is a comprehensive reproduction, evaluation, and extension framework for the paper:
**Spears, Lee, Kantor, Kroemer — *Audio-Visual Contact Classification for Tree Structures in Agriculture* (arXiv:2505.12665)**.

The framework supports classifying interaction events with tree structures into four categories: `ambient`, `leaf`, `twig`, and `trunk`. It handles domain shifts by training models on hand-held probe interactions and testing them zero-shot on robot probe interactions.

---

## 📂 Project Directory Structure

- [requirements.txt](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/requirements.txt): Environment dependencies.
- [src/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/src): Core package modules (data loading, configurations, metrics, stats, models).
  - [src/config.py](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/src/config.py): Paths, labels, and class list configuration.
  - [src/loader.py](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/src/loader.py): Dataset loading utilities.
  - [src/paper/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/src/paper): Deep Learning model pipelines.
  - [src/ml_audio/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/src/ml_audio): Classical ML pipelines for audio-only branch.
- [notebook/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook): Main modeling workbooks.
  - [notebook/reimplement/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement): Deep Learning (ViT, AST, CLAP, Dual Audio, Fusion) reproducing paper tables.
  - [notebook/machine-learning-audio/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio): Classical ML algorithms (SVM, XGBoost, Random Forest, LightGBM, etc.) on audio features.
- [general-pipeline/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/general-pipeline): Modular 8-stage End-to-End audio-image fusion pipeline with disk artifacts and ablation support.
- [scripts/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/scripts): Command-line tools for inspections, model generation, evaluation, and inference.

---

## ⚙️ Setup Instructions

### 1. Environment Installation
Ensure Python 3.8+ is installed. Create a virtual environment and install the dependencies:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 2. Dataset Setup
The framework expects the dataset to be placed under a directory named `dataset/` at the project root. Create the folder and place the splits accordingly:

```text
dataset/
  ├── audio_visual_dataset_default/          # Hand-held probe split (Train/Val)
  │     ├── dataset.csv
  │     ├── audio/
  │     └── image/
  └── audio_visual_dataset_robo_default/     # Robot probe split (Zero-shot Test)
        ├── dataset.csv
        ├── audio/
        └── image/
```

> [!NOTE]
> The scripts automatically skip pairs where the audio or image files are missing.

---

## 📊 Dataset Inspection

To inspect the dataset's sample counts, segment distributions, and check for missing files, run the inspection script:

```bash
# Print a text report and export summary CSVs to output/
python scripts/inspect_dataset.py

# List all segments detail in console
python scripts/inspect_dataset.py --list-segments

# Run with custom paths
python scripts/inspect_dataset.py --dataset-root dataset --output-dir output
```

---

## 📓 Running the Notebooks (Deep Learning & Classical ML)

There are two separate notebook tracks under `notebook/`.

### Track A: Deep Learning / Paper Re-implementation
Located under [notebook/reimplement/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement). These train deep neural networks (AST, CLAP, ViT, and AV Fusion) using PyTorch.

1. **Setup Splits**: Run [00_shared_setup.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement/00_shared_setup.ipynb) first. This sets up the segment-level stratified train/validation split (preventing leakage from overlapping audio windows).
2. **Train Models**: Run the following notebooks to train models on different modalities:
   - [01_image_vit.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement/01_image_vit.ipynb) (ViT-B/16 image model)
   - [02_audio_ast.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement/02_audio_ast.ipynb) (Audio Spectrogram Transformer)
   - [03_audio_clap.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement/03_audio_clap.ipynb) (CLAP contrastive audio model)
   - [04_audio_dual.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement/04_audio_dual.ipynb) (Dual audio model AST + CLAP)
   - [05_av_fusion.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement/05_av_fusion.ipynb) (Audio-Visual Fusion Model)
3. **Aggregate Results**: Run [06_aggregate_tables.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/reimplement/06_aggregate_tables.ipynb) to build the paper reproduction tables.

### Track B: Classical ML Audio Branch
Located under [notebook/machine-learning-audio/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio). These train traditional classifiers (XGBoost, SVM, RF, LGBM) on extracted audio features (FFT, STFT, MFCC).

1. **Extract Features**: Run [00_shared_ml_setup.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/00_shared_ml_setup.ipynb) to cache features under `output/ml_audio/features/`.
2. **Train Classifiers**: Run the individual model notebooks:
   - [01_lr.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/01_lr.ipynb) (Logistic Regression)
   - [02_svm.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/02_svm.ipynb) (SVM)
   - [03_et.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/03_et.ipynb) (Extra Trees)
   - [04_rf.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/04_rf.ipynb) (Random Forest)
   - [05_xgb.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/05_xgb.ipynb) (XGBoost)
   - [06_knn.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/06_knn.ipynb) (KNN)
   - [07_lgbm.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/07_lgbm.ipynb) (LightGBM)
3. **Aggregate Results**: Run [08_aggregate.ipynb](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/notebook/machine-learning-audio/08_aggregate.ipynb) to compile the comparative performance reports.

---

## 🛠️ Regenerating Notebooks from Source

The notebooks contain embedded copies of code modules in `src/` to support running zero-setup sessions in Kaggle environments. If you modify source code in `src/paper` or `src/ml_audio`, regenerate the Jupyter workbooks using:

```bash
# Regenerate DL Reimposition notebooks
python scripts/build_parallel_notebooks.py

# Regenerate Classical ML Audio notebooks
python scripts/build_ml_audio_notebooks.py
```

---

## ⚙️ Running Evaluation and Inference Scripts

If you have trained model checkpoints, you can use these tools to evaluate them directly:

```bash
# Evaluate the best paper PyTorch model checkpoints
python scripts/eval_paper_best_pt.py

# Run batch inference from best checkpoint directories
python scripts/run_infer_best_dirs.py

# Analyze domain shift differences on samples
python scripts/show_domain_shift_samples.py
```

---

## 🚀 The E2E General Pipeline Framework

The [general-pipeline/](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/general-pipeline) folder contains a self-contained, 8-stage end-to-end framework. It isolates stages (feature extraction, base probability calculation, fusion, decision gating) and writes disk artifacts to allow fast ablation runs.

Run the pipeline from the project root using:

```bash
# Run the E2E pipeline (asymmetric residual)
python general-pipeline/runners/run_e2e.py

# Run ablation studies
python general-pipeline/runners/run_ablation.py

# Run symmetric pair (audio-only & fusion) with legacy logit boost config
python general-pipeline/runners/run_symmetric_pair.py
```

See [general-pipeline/README.md](file:///C:/Users/Administrator/MAIN/FPT_AIO20A02/SM26/DPL302m/Project/Final/general-pipeline/README.md) for more details about the stage configs.
