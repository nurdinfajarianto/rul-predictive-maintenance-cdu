#!/usr/bin/env python3
"""
Corrected training pipeline for the CDU RUL model (CNN-GRU) + Ridge baseline.

What is fixed compared with the thesis notebook
  1. Windows are built from consecutive days BEFORE augmentation (each noisy copy keeps its own
     time order), so a 5-step window really covers 5 consecutive days.
  2. Scaler and Fouling-Index limits are fitted on the training days only. For the shipped
     model the training days are all 30 days; for the evaluation they are days <= T (rul_eval.py).
  3. No random split. Number of epochs is fixed (150), chosen from the rolling-origin runs,
     because 30 days leave no honest validation set for early stopping.
  4. A Ridge baseline is trained and exported next to the network. On this dataset Ridge is
     the more accurate model (see rul_eval.py), so the app shows both.

Outputs (folder given by --out):
  cdu_cnn_gru.keras       trained Keras model
  model_config.json       feature list, scaler, thresholds, honest metrics, data hash, versions
  ridge_baseline.json     Ridge coefficients on min-max scaled features
  parity_vectors.json     input windows and Keras outputs for the Core ML parity test

Usage:  python train_rul.py --out artifacts --seed 42
"""
import argparse, hashlib, json, os, datetime
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import rul_eval as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--summary", default="summary.json", help="evaluation summary to embed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    raw = pd.read_csv(R.CSV)
    df = R.make_features(raw, raw)
    xlo, xhi = R.minmax_fit(df[R.FEATS].values)
    ylo, yhi = R.minmax_fit(df[["RUL"]].values)

    rng = np.random.RandomState(a.seed)
    Xw, yw = [], []
    for k in range(5):                                   # original + 4 noisy copies
        f = df[R.FEATS].values.copy(); r = df["RUL"].values.copy()
        if k > 0:
            f = f + rng.normal(0, 0.01 * df[R.FEATS].std().values, f.shape)
            r = np.clip(r + rng.normal(0, 0.3, len(r)), 0, None)
        fs, rs = R.minmax(f, xlo, xhi), R.minmax(r, ylo[0], yhi[0])
        for e in range(R.LOOKBACK, len(df) + 1):          # windows of 5 consecutive days
            Xw.append(fs[e - R.LOOKBACK:e]); yw.append(rs[e - 1])
    Xtr, ytr = np.array(Xw), np.array(yw).reshape(-1, 1)

    R.seed_all(a.seed)
    m = R.build("gru")
    m.fit(Xtr, ytr, epochs=a.epochs, batch_size=16, verbose=0)
    m.save(os.path.join(a.out, "cdu_cnn_gru.keras"))

    # in-sample fit on the real (un-noised) windows - a sanity check, NOT a performance claim
    Fs = R.minmax(df[R.FEATS].values, xlo, xhi)
    ends = list(range(R.LOOKBACK, len(df) + 1))
    Xreal = np.array([Fs[e - R.LOOKBACK:e] for e in ends])
    yreal = df["RUL"].values[[e - 1 for e in ends]]
    pred = R.minmax_inv(m.predict(Xreal, verbose=0), ylo[0], yhi[0]).ravel()
    insample = R.metrics(yreal, pred)

    # Ridge baseline. Fitted on scaled features, then folded back to RAW features because the
    # app feeds the raw 11 features (y = b + sum(w_s*(x-lo)/(hi-lo)) = b' + sum(w'*x)).
    from sklearn.linear_model import Ridge
    rg = Ridge(alpha=1e-3).fit(Fs, df["RUL"].values)
    w_raw = rg.coef_ / (xhi - xlo)
    b_raw = float(rg.intercept_ - np.sum(rg.coef_ * xlo / (xhi - xlo)))
    assert np.allclose(df[R.FEATS].values @ w_raw + b_raw, rg.predict(Fs))
    json.dump({"model_name": "Ridge", "model_version": "ridge-2.0", "alpha": 1e-3,
               "feature_cols": R.FEATS, "coefficients": w_raw.tolist(), "intercept": b_raw,
               "input": "RAW 11 features of the LAST day of the window (unscaled)"},
              open(os.path.join(a.out, "ridge_baseline.json"), "w"), indent=2)

    # parity vectors (4 windows spread over the series)
    idx = [0, 8, 16, len(ends) - 1]
    vec = [{"window": Xreal[i].tolist(), "keras_rul_scaled": float(m.predict(Xreal[i:i+1], verbose=0)[0, 0]),
            "day_end": ends[i]} for i in idx]
    json.dump(vec, open(os.path.join(a.out, "parity_vectors.json"), "w"), indent=1)

    summ = json.load(open(a.summary)) if os.path.exists(a.summary) else {}
    sha = hashlib.sha256(open(R.CSV, "rb").read()).hexdigest()
    import tensorflow as tf, sklearn
    cfg = {
        "lookback": R.LOOKBACK, "feature_cols": R.FEATS,
        "x_min": xlo.tolist(), "x_max": xhi.tolist(),
        "y_min": float(ylo[0]), "y_max": float(yhi[0]),
        "fouling": {"pd_min": float(raw.Pressure_Drop.min()), "pd_max": float(raw.Pressure_Drop.max()),
                    "dt_min": float(raw.DeltaT_HE.min()), "dt_max": float(raw.DeltaT_HE.max())},
        "thresholds": {"normal": 130, "degrading": 125},
        "model_version": "2.0.0", "trained_at": datetime.date.today().isoformat(),
        "training": {"pipeline": "windows before augmentation, scaler on training days, fixed 150 epochs",
                     "seed": a.seed, "epochs": a.epochs, "train_days": len(df), "windows": int(len(Xtr))},
        "metrics_in_sample_NOT_PERFORMANCE": insample,
        "evaluation": {k: summ.get(k) for k in ("B", "C")},
        "evaluation_note": "Honest numbers come from rolling-origin (B) and chronological (C) runs in "
                           "summary.json. On this 30-day dataset Ridge is more accurate than the CNN-GRU.",
        "data_sha256": sha,
        "libraries": {"tensorflow": tf.__version__, "scikit-learn": sklearn.__version__,
                      "numpy": np.__version__},
    }
    json.dump(cfg, open(os.path.join(a.out, "model_config.json"), "w"), indent=2)
    print("in-sample (sanity):", {k: round(v, 3) for k, v in insample.items()})
    print("windows", len(Xtr), "params", m.count_params())


if __name__ == "__main__":
    main()
