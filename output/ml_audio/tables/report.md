# Machine-learning audio results

Segment-level splits (same as paper reimplement). Audio-only.
Feature types: FFT, STFT, MFCC, MFCC+STFT.
Feature dim chosen by random search in [80, 240] via PCA + model HPs.

## Test multiclass macro-F1

```
model_id             model_name     fft     stft     mfcc  mfcc_stft
      lr    Logistic Regression 0.34176 0.286742 0.471154   0.424888
     svm Support Vector Machine     NaN      NaN      NaN        NaN
      et            Extra Trees     NaN      NaN      NaN        NaN
      rf          Random Forest     NaN      NaN      NaN        NaN
     xgb                XGBoost     NaN      NaN      NaN        NaN
     knn    K-Nearest Neighbors     NaN      NaN      NaN        NaN
    lgbm               LightGBM     NaN      NaN      NaN        NaN
```

## Test binary F1 (ambient vs contact)

```
model_id             model_name  fft     stft  mfcc  mfcc_stft
      lr    Logistic Regression 0.65 0.411765 0.875   0.615385
     svm Support Vector Machine  NaN      NaN   NaN        NaN
      et            Extra Trees  NaN      NaN   NaN        NaN
      rf          Random Forest  NaN      NaN   NaN        NaN
     xgb                XGBoost  NaN      NaN   NaN        NaN
     knn    K-Nearest Neighbors  NaN      NaN   NaN        NaN
    lgbm               LightGBM  NaN      NaN   NaN        NaN
```

## Best config per model (by val multiclass F1)

```
model_id feature_type  n_dims  val_multiclass_f1  test_multiclass_f1  test_binary_f1
      lr          fft   141.0           0.746898             0.34176            0.65
```

## Missing / error runs: 24

- `svm/fft`: MISSING 
- `svm/stft`: MISSING 
- `svm/mfcc`: MISSING 
- `svm/mfcc_stft`: MISSING 
- `et/fft`: MISSING 
- `et/stft`: MISSING 
- `et/mfcc`: MISSING 
- `et/mfcc_stft`: MISSING 
- `rf/fft`: MISSING 
- `rf/stft`: MISSING 
- `rf/mfcc`: MISSING 
- `rf/mfcc_stft`: MISSING 
- `xgb/fft`: MISSING 
- `xgb/stft`: MISSING 
- `xgb/mfcc`: MISSING 
- `xgb/mfcc_stft`: MISSING 
- `knn/fft`: MISSING 
- `knn/stft`: MISSING 
- `knn/mfcc`: MISSING 
- `knn/mfcc_stft`: MISSING 
- `lgbm/fft`: MISSING 
- `lgbm/stft`: MISSING 
- `lgbm/mfcc`: MISSING 
- `lgbm/mfcc_stft`: MISSING 
