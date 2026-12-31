# Remaining Useful Life (RUL) Prediction for a Crude Distillation Unit — CNN-GRU vs CNN-LSTM

Undergraduate thesis project, Industrial Engineering, Universitas Muhammadiyah Malang (2026).
Predicts how many days remain before a heat-exchanger / pump train in a Crude Distillation Unit (CDU) reaches a critical fouling state, using four process signals.

> **Read this first.** The dataset is very small (30 daily readings from one unit). Random-split scores are optimistic because of data leakage (explained below). The honest numbers are in the *Rolling-origin* table. On that test a simple Ridge regression beats the CNN-GRU. This repository documents that finding instead of hiding it.

## 1. Problem
Fouling in crude pre-heat exchangers raises pressure drop and lowers ΔT. The goal is an early estimate of remaining useful life (RUL) so cleaning can be scheduled before performance falls too far.

## 2. Data
| Item | Value |
|---|---|
| Source | PPSDM Migas Cepu, CDU operating data. Publication permitted for the thesis. One reading per day for 30 days from the plant's training CDU. The collection method (operator log, DCS export or manual notes) is not documented in the thesis dataset. |
| Size | 30 daily rows, 4 signals: `DeltaT_HE`, `Pressure_Drop`, `Pump_Head`, `Motor_Current` |
| Label | `RUL` goes 149 → 120, one day per day. **It is a countdown, not measured from a real failure.** The thesis does not explain why the count starts at 149; treat it as an assumed starting value. |
| Classes | NORMAL (RUL ≥ 130), DEGRADING (125–129), CRITICAL (< 125) |
| File | `cdu_dataset.csv` (SHA-256 `bd2bb2aa74f29d75d365c2a376e6500f561651e2e7dfd9064cde556023c53cec`) |

Because the label is a linear countdown and the sensors drift monotonically, a model can predict RUL mostly by recognising "how far along the trend we are". This limits what the results can prove.

## 3. Method
- 11 features: 4 raw signals, a fouling index (normalised pressure-drop rise and ΔT drop), first differences (3), 3-day rolling means (3).
- Windows of 5 days → next RUL. Min–max scaling.
- Augmentation: 4 noisy copies (Gaussian noise ≈ 1% of each feature's std) → 150 rows.
- **CNN-GRU** (main, 39,265 parameters): 2× Conv1D + BatchNorm → 2× GRU → Dense.
- **CNN-LSTM** (comparison, 48,289 parameters): same, with LSTM layers. GRU model has 18.7% fewer parameters.
- Adam, up to 300 epochs, early stopping (patience 40), seed 42.

## 4. Results

### 4.1 Reported in the thesis (best single runs)
| Source | CNN-GRU | CNN-LSTM |
|---|---|---|
| Tabel 4.7 (test, random split) | MAE 0.2770, R² 0.9971 | not visible in my copy |
| Fig 4.6-4.7 (test set) | MAE 0.672, RMSE 0.840, R² 0.9897 | MAE 0.861, RMSE 1.082, R² 0.9829 |
| Fig 4.8 (reconstruction, days 6-30) | MAE 2.369, RMSE 2.448, R² 0.8848 | MAE 2.573, RMSE 2.743, R² 0.8554 |

### 4.2 Re-evaluation with `rul_eval.py` (mean ± sd over seeds; MAE in days)
| Protocol | seeds | n test | CNN-GRU | CNN-LSTM | Ridge | Train mean |
|---|---|---|---|---|---|---|
| A. Thesis pipeline (leaky), random split | 7 | 22 | 1.26 ± 0.38 | 1.35 ± 0.44 | – | – |
| B. Rolling-origin, no leakage | 3 | 18 | 2.40 ± 0.20 | 2.32 ± 0.36 | 0.35 | 11.25 |
| C. Chronological, train day 1-24 | 6 | 6 | 4.58 ± 0.83 | 3.94 ± 0.73 | 0.48 | 15.00 |

Planned seed counts were 10/5/10; time limits stopped runs early. Protocol A GRU range: 0.86-1.90. GRU beat LSTM on MAE in only 3 of 7 seeds. Ridge beat CNN-GRU in 3/3 (B) and 6/6 (C) seeds. Protocol B Ridge MAE (0.355) matches the app's `ridge_baseline` (0.35).

*Why A is optimistic:* augmentation is applied **before** the split and the scaler is fitted on all rows, so near-duplicate windows appear in train and test. The thesis numbers (0.277, 0.672) are lower than every replication run (min 0.86), so they are probably best runs.

### 4.3 What this means
- With 30 points from one unit, the deep model does not beat a linear model. The honest conclusion is that this dataset cannot justify a CNN-GRU.
- The model should not be trusted outside the range of the training data. The app warns when inputs leave that range.
- CNN-GRU vs CNN-LSTM: the GRU has 18.7% fewer parameters, but its accuracy advantage is not established (3 of 7 seeds in the replication, and LSTM is better in B and C).

## 5. Known problems in `PREDICTIVE_MAINTENANCE_CDU.ipynb`
1. Augmentation and scaling happen before the train/test split (leakage).
2. After augmentation the rows are sorted by day, so each copy of a day sits next to its 4 noisy twins. A "5-day window" therefore covers only 1–2 distinct days (checked: 29 windows contain 1 distinct day, 116 contain 2). The model in this notebook is not trained on real 5-day sequences, while the app feeds it 5 consecutive days. This mismatch may explain the poor chronological score in section 4.2. The v1.0.0 model in the first version of the iOS app came from this notebook. It was replaced by v2.0.0, trained with `train_rul.py` (windows built before augmentation, scaler from training days, fixed 150 epochs).
3. The 30-day forecast function blends the model output with a hand-written linear trend (60%), smooths it and adds random noise. **That curve is illustrative only and is not a model prediction.** Do not read the forecast table as evidence of accuracy.
4. The closing text recommends actions (e.g. "clean on day 35") that are hard-coded strings, not computed.

## 6. What I would do next
- Rebuild the split chronologically; fit scaler and augmentation on the training part only.
- Report Ridge and a simple trend model as baselines in the main table.
- Repeat the full pipeline on a public run-to-failure benchmark (e.g. NASA C-MAPSS) to test whether the architecture generalises.
- Collect more units / longer histories with real maintenance events.

## 7. Run it
```bash
pip install -r requirements.txt

# 1. Re-evaluation (writes results_*.json; 3 protocols x several seeds, slow on CPU)
python rul_eval.py --protocol A --seeds 0-6 --out results_A.json
python rul_eval.py --protocol B --seeds 0-2 --out results_B.json
python rul_eval.py --protocol C --seeds 0-5 --out results_C.json
python analyze.py                      # -> summary.json

# 2. Corrected final model (about 30 s): Keras model, Ridge, scaler, model_config.json
python train_rul.py --out artifacts

# 3. Core ML export + app files (needs torch and coremltools; Core ML cannot run on Linux)
python convert_coreml.py --artifacts artifacts
python build_app_assets.py --artifacts artifacts
```
Original thesis notebook: `PREDICTIVE_MAINTENANCE_CDU.ipynb` (open in Google Colab).

Environment used for the files in `artifacts/`: see `artifacts/model_config.json` → `libraries`.

## 8. Related
- iOS app that runs the exported model on-device with Core ML: `https://github.com/nurdinfajarianto/rul-predictor-ios`
- Thesis: Fajarianto, N. (2026). Undergraduate thesis, Industrial Engineering, Universitas Muhammadiyah Malang. (Repository link to be added if published.)

Author: Nurdin Fajarianto
