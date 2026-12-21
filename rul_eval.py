#!/usr/bin/env python3
"""
Reproducible evaluation for the CDU RUL thesis (CNN-GRU vs CNN-LSTM).

Protocols
  A  "thesis"     : exactly the notebook pipeline (augment -> sort by day -> scale ->
                    5-row windows -> random 70/15/15 split). Contains data leakage.
                    Kept so the thesis numbers can be reproduced and their spread shown.
  B  "rolling"    : leak-free rolling-origin. Origins T = 12,15,18,21,24,27.
                    Train on days <= T only (scaler, fouling-index limits and augmentation
                    use days <= T). Test = windows ending at days T+1..T+3.
  C  "chrono"     : train days 1-24, test windows ending at days 25-30.

Each protocol is repeated over several seeds; results are saved as JSON.
Baselines for B and C: Ridge (11 features, last day), mean of training RUL,
and the trivial countdown (RUL_T - elapsed days), which is exact only because the
label is a perfect one-day-per-day countdown.

Usage:  python rul_eval.py --protocol B --seeds 0-9 --out results_B.json
"""
import argparse, json, os, sys, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd

CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cdu_dataset.csv")
LOOKBACK = 5
RAW = ["DeltaT_HE", "Pressure_Drop", "Pump_Head", "Motor_Current"]
FEATS = ["DeltaT_HE", "Pressure_Drop", "Pump_Head", "Motor_Current", "Fouling_Index",
         "dDeltaT", "dPressure", "dCurrent", "Roll_DeltaT", "Roll_Pressure", "Roll_Current"]


# --------------------------------------------------------------------------- features
def make_features(df, ref):
    """11 engineered features. `ref` = rows used to set fouling-index limits."""
    d = df.copy()
    pmin, pmax = ref["Pressure_Drop"].min(), ref["Pressure_Drop"].max()
    tmin, tmax = ref["DeltaT_HE"].min(), ref["DeltaT_HE"].max()
    d["Fouling_Index"] = ((d["Pressure_Drop"] - pmin) / (pmax - pmin) * 0.5 +
                          (tmax - d["DeltaT_HE"]) / (tmax - tmin) * 0.5)
    d["dDeltaT"] = d["DeltaT_HE"].diff().fillna(0)
    d["dPressure"] = d["Pressure_Drop"].diff().fillna(0)
    d["dCurrent"] = d["Motor_Current"].diff().fillna(0)
    d["Roll_DeltaT"] = d["DeltaT_HE"].rolling(3, min_periods=1).mean()
    d["Roll_Pressure"] = d["Pressure_Drop"].rolling(3, min_periods=1).mean()
    d["Roll_Current"] = d["Motor_Current"].rolling(3, min_periods=1).mean()
    return d


def minmax_fit(a):
    lo, hi = a.min(axis=0), a.max(axis=0)
    hi = np.where(hi - lo == 0, lo + 1e-9, hi)
    return lo, hi


def minmax(a, lo, hi):
    return (a - lo) / (hi - lo)


def minmax_inv(a, lo, hi):
    return a * (hi - lo) + lo


# --------------------------------------------------------------------------- models
def build(kind, lookback=LOOKBACK, n_features=11, units=64, dropout=0.3):
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (Conv1D, GRU, LSTM, Dense, Dropout,
                                         BatchNormalization, Input)
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.regularizers import l2
    Rec = GRU if kind == "gru" else LSTM
    inp = Input(shape=(lookback, n_features))
    x = Conv1D(64, 3, activation="relu", padding="same", kernel_regularizer=l2(1e-4))(inp)
    x = BatchNormalization()(x)
    x = Conv1D(32, 2, activation="relu", padding="same", kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(dropout)(x)
    x = Rec(units, return_sequences=True, dropout=dropout, recurrent_dropout=0.1,
            kernel_regularizer=l2(1e-4))(x)
    x = Rec(units // 2, return_sequences=False, dropout=dropout,
            kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dense(64, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(dropout)(x)
    x = Dense(32, activation="relu")(x)
    out = Dense(1, activation="linear")(x)
    m = Model(inp, out, name="CNN_" + kind.upper())
    m.compile(optimizer=Adam(1e-3), loss="huber", metrics=["mae"])
    return m


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = y - p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err / y)) * 100)
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return dict(MAE=mae, RMSE=rmse, MAPE=mape, R2=r2, n=int(len(y)))


def seed_all(seed):
    import tensorflow as tf
    import random
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


# --------------------------------------------------------------------------- protocol A
def protocol_a(seed):
    """Exact notebook pipeline (with its leakage)."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from sklearn.model_selection import train_test_split
    seed_all(seed)
    raw = pd.read_csv(CSV)
    df = make_features(raw, raw)
    frames = [df.copy()]
    for _ in range(4):
        d = df.copy()
        for c in FEATS:
            d[c] = df[c] + np.random.normal(0, 0.01 * df[c].std(), len(df))
        d["RUL"] = (df["RUL"] + np.random.normal(0, 0.3, len(df))).clip(lower=0)
        frames.append(d)
    aug = pd.concat(frames, ignore_index=True).sort_values("Hari").reset_index(drop=True)
    xlo, xhi = minmax_fit(aug[FEATS].values)
    ylo, yhi = minmax_fit(aug[["RUL"]].values)
    X = minmax(aug[FEATS].values, xlo, xhi)
    y = minmax(aug[["RUL"]].values, ylo, yhi)
    Xs = np.array([X[i:i + LOOKBACK] for i in range(len(X) - LOOKBACK)])
    ys = np.array([y[i + LOOKBACK] for i in range(len(X) - LOOKBACK)])
    Xtr, Xt, ytr, yt = train_test_split(Xs, ys, test_size=0.30, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=0.50, random_state=seed)
    res = {}
    for kind in ("gru", "lstm"):
        m = build(kind)
        cb = [EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
              ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=20, min_lr=1e-6)]
        m.fit(Xtr, ytr, epochs=300, batch_size=16, validation_data=(Xva, yva),
              callbacks=cb, verbose=0)
        p = minmax_inv(m.predict(Xte, verbose=0), ylo, yhi).ravel()
        t = minmax_inv(yte, ylo, yhi).ravel()
        r = metrics(t, p); r["params"] = int(m.count_params())
        res[kind] = r
    return res


# --------------------------------------------------------------------------- protocol B / C
def fit_origin(raw, T, test_days, seed, epochs=150):
    """Train on days <= T; predict RUL on days `test_days` (window ends on that day)."""
    train = raw[raw["Hari"] <= T].reset_index(drop=True)
    full = make_features(raw, train)                  # limits from train days only
    tr = full[full["Hari"] <= T].reset_index(drop=True)
    xlo, xhi = minmax_fit(tr[FEATS].values)
    ylo, yhi = minmax_fit(tr[["RUL"]].values)

    def windows(feat_scaled, rul_scaled, ends):
        return (np.array([feat_scaled[e - LOOKBACK:e] for e in ends]),
                np.array([rul_scaled[e - 1] for e in ends]).reshape(-1, 1))

    # training windows: original + 4 noisy copies (each copy keeps its own time order)
    rng = np.random.RandomState(seed)
    Xw, yw = [], []
    for k in range(5):
        f = tr[FEATS].values.copy(); r = tr["RUL"].values.copy()
        if k > 0:
            f = f + rng.normal(0, 0.01 * tr[FEATS].std().values, f.shape)
            r = np.clip(r + rng.normal(0, 0.3, len(r)), 0, None)
        a, b = windows(minmax(f, xlo, xhi), minmax(r, ylo[0], yhi[0]),
                       range(LOOKBACK, T + 1))
        Xw.append(a); yw.append(b)
    Xtr, ytr = np.concatenate(Xw), np.concatenate(yw)

    Fs = minmax(full[FEATS].values, xlo, xhi)          # real, un-noised, all days
    ends = [d for d in test_days if d >= LOOKBACK]
    Xte = np.array([Fs[e - LOOKBACK:e] for e in ends])
    yte = raw["RUL"].values[[e - 1 for e in ends]].astype(float)

    out = {"y": yte.tolist(), "days": ends}
    # --- baselines (deterministic)
    from sklearn.linear_model import Ridge
    ridge = Ridge(alpha=1e-3).fit(minmax(tr[FEATS].values, xlo, xhi), tr["RUL"].values)
    out["ridge"] = ridge.predict(Fs[[e - 1 for e in ends]]).tolist()
    out["mean"] = [float(tr["RUL"].mean())] * len(ends)
    last = float(tr["RUL"].values[-1])
    out["countdown"] = [last - (e - T) for e in ends]
    # --- neural nets
    for kind in ("gru", "lstm"):
        seed_all(seed)
        m = build(kind)
        m.fit(Xtr, ytr, epochs=epochs, batch_size=16, verbose=0)
        out[kind] = minmax_inv(m.predict(Xte, verbose=0), ylo[0], yhi[0]).ravel().tolist()
    return out


def summarise(chunks):
    y = np.concatenate([c["y"] for c in chunks])
    res = {}
    for k in ("gru", "lstm", "ridge", "mean", "countdown"):
        res[k] = metrics(y, np.concatenate([c[k] for c in chunks]))
    return res


def protocol_b(seed):
    chunks = [fit_origin(pd.read_csv(CSV), T, [T + 1, T + 2, T + 3], seed)
              for T in (12, 15, 18, 21, 24, 27)]
    return summarise(chunks)


def protocol_c(seed):
    return summarise([fit_origin(pd.read_csv(CSV), 24, list(range(25, 31)), seed)])


# --------------------------------------------------------------------------- main
def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=["A", "B", "C"])
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    fn = {"A": protocol_a, "B": protocol_b, "C": protocol_c}[a.protocol]
    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for s in parse_seeds(a.seeds):
        if str(s) in results:
            continue          # resume: skip seeds already done
        t0 = time.time()
        results[str(s)] = fn(s)
        json.dump(results, open(a.out, "w"), indent=1)
        print(f"protocol {a.protocol} seed {s} done in {time.time()-t0:.0f}s", flush=True)
