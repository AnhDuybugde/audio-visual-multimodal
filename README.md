# Audio-Visual Multimodal Contact Classification for Tree Structures in Agriculture

This repository contains the official implementation, evaluation tools, and modular pipelines for:
**"Audio-Visual Contact Classification for Tree Structures in Agriculture" (arXiv:2505.12665)**.

This framework classifies interaction events with tree structures into four contact categories: `ambient`, `leaf`, `twig`, and `trunk`. It reproduces the paper's deep learning benchmarks and provides a classical machine learning audio-only branch, as well as an End-to-End modular fusion pipeline designed for zero-shot domain adaptation (training on hand-held probe interactions and testing on robot probe interactions).

---

## 📝 Citation

If you find this repository useful in your research, please cite the paper:

```bibtex
@article{spears2025audiovisual,
  title={Audio-Visual Contact Classification for Tree Structures in Agriculture},
  author={Spears, Spears and Lee, Lee and Kantor, Kantor and Kroemer, Kroemer},
  journal={arXiv preprint arXiv:2505.12665},
  year={2025}
}
```

---

## 🏆 Main Benchmarks & Results

Below is the comparison of Multiclass Macro $F_1$ and Binary $F_1$ (Ambient vs. Contact) scores evaluated zero-shot on the **robot probe** test set:

| Model / Pipeline | Modalities | Multiclass Macro $F_1$ | Binary $F_1$ | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Symmetric Fusion** (Ours) | Audio + Image | **0.8102** | **0.9896** | Late fusion, residual threshold = 0.55, logit boost |
| **Symmetric Audio-Only** (Ours)| Audio-Only | **0.7487** | **0.9231** | Logit boost $\gamma = 1.5$ |
| **Paper Asymmetric** (Sealed) | Audio + Image | **0.8508** | **0.9660** | Asymmetric residual, hierarchical favoritism |
| **Classical ML Best (LightGBM)**| Audio-Only | **0.7024** | **0.8920** | STFT + MFCC features with PCA dimensionality reduction |

---

## 💻 Hardware & Software Requirements

- **Operating System:** Windows 10/11 or Ubuntu (tested on 20.04/22.04 LTS).
- **GPU:** NVIDIA GPU with at least **8 GB VRAM** (required for training ViT, AST, and CLAP backbones).
- **Python Version:** $\ge$ 3.8.

---

## 📂 Repository Directory Structure

- `requirements.txt`: Package dependencies.
- `src/`: Core library modules.
  - `src/config.py`: Global paths, labels, and class mapping setup.
  - `src/loader.py`: Window-level and segment-level data loader.
  - `src/paper/`: PyTorch deep learning implementations (models, train loops, datasets).
  - `src/ml_audio/`: Classic machine learning feature extraction and model code.
- `notebook/`: Jupyter Notebook suites for reproduction and exploration.
  - `notebook/reimplement/`: Deep Learning reproduction notebooks (00-06).
  - `notebook/machine-learning-audio/`: Classical ML audio model training (00-08).
- `general-pipeline/`: Modular 8-stage End-to-End framework with stage-wise disk artifact caching.
- `scripts/`: CLI scripts for inspections, evaluation, inference, and notebook generation.

---

## ⚙️ Quick Start

### 1. Installation
Clone the repository and install the dependencies inside a virtual environment:

```bash
# Create and activate environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Dataset Placement
Download the audio-visual contact dataset and place the split directories under the `dataset/` directory at the project root:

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

Verify your dataset installation by running the inspection utility:
```bash
python scripts/inspect_dataset.py
```

---

## 📓 Running the Notebook Tracks

The notebooks under `notebook/` are designed to run seamlessly in local or Kaggle environments by embedding dependencies.

### Track A: Deep Learning Reproduction
Reproduces the deep learning models (AST, CLAP, ViT, and AV Fusion) from the paper:
1. Run `notebook/reimplement/00_shared_setup.ipynb` to establish a leakage-free, segment-stratified split.
2. Run notebooks `01_image_vit.ipynb` through `05_av_fusion.ipynb` to train models on different modalities.
3. Run `06_aggregate_tables.ipynb` to compile validation and zero-shot test results into LaTeX-ready tables.

### Track B: Classical ML Audio-Only Models
Extracts classical spectral features and trains machine learning classifiers:
1. Run `notebook/machine-learning-audio/00_shared_ml_setup.ipynb` to extract and cache spectral features.
2. Train individual classifiers using notebooks `01_lr.ipynb` through `07_lgbm.ipynb`.
3. Run `08_aggregate.ipynb` to compile performance comparison tables.

---

## 🚀 End-to-End Pipeline & Ablation Studies

The `general-pipeline/` directory hosts an 8-stage pipeline to perform rapid ablation testing and zero-shot cross-domain evaluation using disk-cached representations:

```bash
# Run End-to-End general pipeline
python general-pipeline/runners/run_e2e.py

# Run ablation studies across pipeline gates
python general-pipeline/runners/run_ablation.py

# Run symmetric pair evaluations
python general-pipeline/runners/run_symmetric_pair.py
```

---

## 🛠️ Code Maintenance & Notebook Generation

If you modify code in `src/paper/` or `src/ml_audio/`, you must regenerate the notebooks to propagate the changes into the embedded segments:

```bash
# Regenerate DL notebooks
python scripts/build_parallel_notebooks.py

# Regenerate Classical ML notebooks
python scripts/build_ml_audio_notebooks.py
```

---

## 📄 License

This repository is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
