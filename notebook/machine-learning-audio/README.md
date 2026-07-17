# Machine-learning audio (classical)

Audio-only classical ML branch. Same **dataset** and **segment-level splits** as
`notebook/reimplement/` (paper DL tables).

## Layout

| Notebook | Model |
| -------- | ----- |
| `00_shared_ml_setup.ipynb` | **Shared ML setup** — splits + feature cache (FFT/STFT/MFCC/MFCC+STFT) |
| `01_lr.ipynb` | Logistic Regression |
| `02_svm.ipynb` | SVM |
| `03_et.ipynb` | Extra Trees |
| `04_rf.ipynb` | Random Forest |
| `05_xgb.ipynb` | XGBoost |
| `06_knn.ipynb` | KNN |
| `07_lgbm.ipynb` | LightGBM |
| `08_aggregate.ipynb` | Tables + report |

> Note: this is **not** `notebook/reimplement/00_shared_setup.ipynb` (paper DL splits only).

## Protocol

- Train/val: hand-held probe, **segment-level** stratified split (seed=42, 20% val)
- Test: robot (zero-shot domain)
- Audio: 16 kHz, 0.8 s windows
- Dim search: **random search** PCA `n_components ∈ [80, 240]` + model HPs
- Selection metric: val macro multiclass F1
- Metrics: multiclass macro P/R/F1 + binary ambient-vs-contact

## Kaggle

**Important:** each notebook session has its own `/kaggle/working`.  
Features written by `00` live only in **that** session unless you attach the output.

1. Attach dataset `duyem54/visual-audio` (or your path)
2. Run `00_shared_ml_setup` **to the end** (must print `FEATURES_READY -> ...`)
3. In each of `01`–`07`:
   - **Add Input → Notebook Output** → select the finished `00_shared_ml_setup` run  
   - Then run bootstrap → setup → train  
   - Setup should print `FEATURES_OK : True` and `FEATURES : /kaggle/input/.../features`
4. Run `08_aggregate` (attach model notebook outputs if runs are not local)

Optional: attach reimplement `00-shared-setup` so **splits** are reused  
(`/kaggle/input/notebooks/duyem54/00-shared-setup`).  
That alone does **not** provide ML features — still need `00_shared_ml_setup` output.

## Env

```text
ML_SMOKE=1
ML_FORCE_RERUN=1
ML_N_SEARCH=40
```

## Outputs

```text
/kaggle/working/ml_audio/
  features/<fft|stft|mfcc|mfcc_stft>/{train,val,test}.npz
  runs/<model>/<feat>/
    search_history.csv
    best_config.json
    *_metrics.json
    *_predictions.csv
    *_cm_*.png
    model.joblib
    DONE.json
  tables/
```

Regenerate notebooks:

```bash
python scripts/build_ml_audio_notebooks.py
```
