#!/usr/bin/env python3
"""
Turns the training artifacts into the files the iOS app and its tests expect:
  model_config.json   (app-compatible: honest metrics + evaluation table)
  test_vectors.json   (4 cases: 7 readings each, expected RUL from the Keras model)
  swift_expected.txt  (scaled reference row for FeatureEngineerTests)

Usage: python build_app_assets.py --artifacts artifacts --summary summary.json
"""
import argparse, json, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd
import tensorflow as tf
import rul_eval as R

ap = argparse.ArgumentParser()
ap.add_argument("--artifacts", default="artifacts"); ap.add_argument("--summary", default="summary.json")
a = ap.parse_args()
cfg = json.load(open(f"{a.artifacts}/model_config.json"))
summ = json.load(open(a.summary))
raw = pd.read_csv(R.CSV)
km = tf.keras.models.load_model(f"{a.artifacts}/cdu_cnn_gru.keras")
xlo, xhi = np.array(cfg["x_min"]), np.array(cfg["x_max"])

def m(block, key):                      # (mean, sd, n) -> dict of means
    v = summ[block][key]
    return {k: (v[k][0] if isinstance(v[k], list) else v[k]) for k in ("MAE", "RMSE", "MAPE", "R2")}

# --- test vectors: same shape as the old file (7 readings, ends on days 10/20/25/30)
cases = []
for end in (10, 20, 25, 30):
    sub = raw[(raw.Hari > end - 7) & (raw.Hari <= end)].reset_index(drop=True)
    f = R.make_features(sub, raw)                        # fouling limits from the full data, like the app
    X = R.minmax(f[R.FEATS].values, xlo, xhi)[-R.LOOKBACK:]
    p = float(km.predict(X[None].astype("float32"), verbose=0)[0, 0])
    rul = p * (cfg["y_max"] - cfg["y_min"]) + cfg["y_min"]
    cases.append({"readings": sub[["Hari", "DeltaT_HE", "Pressure_Drop", "Pump_Head", "Motor_Current"]].to_dict("records"),
                  "actual_rul": int(sub["RUL"].iloc[-1]), "expected_rul": rul,
                  "expected_fouling_last": float(f["Fouling_Index"].iloc[-1])})
json.dump(cases, open(f"{a.artifacts}/test_vectors.json", "w"), indent=1)

# --- reference scaled row for the Swift feature test (readings = days 24-30)
sub = raw[raw.Hari >= 24].reset_index(drop=True)
f = R.make_features(sub, raw)
row = R.minmax(f[R.FEATS].values, xlo, xhi)[-1]
open(f"{a.artifacts}/swift_expected.txt", "w").write("[" + ", ".join(repr(float(x)) for x in row) + "]\n")

# --- ridge: add the evaluation fields the app reads
rj = json.load(open(f"{a.artifacts}/ridge_baseline.json"))
rj["uncertainty_days"] = round(summ["B"]["ridge"]["RMSE"][0], 2)
rj["rolling_origin_mae"] = round(summ["B"]["ridge"]["MAE"][0], 2)
json.dump(rj, open(f"{a.artifacts}/ridge_baseline.json", "w"), indent=2)

# --- app-compatible config
gru, lstm, ridge, mean = (summ["B"][k] for k in ("gru", "lstm", "ridge", "mean"))
def row_(name, d): return {"name": name, "mae": round(d["MAE"][0], 2), "rmse": round(d["RMSE"][0], 2)}
cfg["metrics_rolling_origin"] = m("B", "gru")
cfg["metrics_chronological"] = m("C", "gru")
cfg["uncertainty_days"] = round(summ["B"]["gru"]["RMSE"][0], 2)
cfg["evaluation"] = {
    "protocol": f"rolling-origin, asal T = 12, 15, 18, 21, 24, 27; uji T+1..T+3; scaler, batas Fouling Index dan "
                f"augmentasi hanya data <= T; rata-rata {summ['B']['seeds']} seed",
    "rows": [row_("CNN-GRU", gru), row_("CNN-LSTM", lstm), row_("Ridge (11 fitur)", ridge),
             row_("Rata-rata RUL latih", mean)]}
cfg.pop("metrics_in_sample_NOT_PERFORMANCE", None)
cfg["libraries"] = {k: str(v) for k, v in cfg["libraries"].items()}
import coremltools, torch
cfg["libraries"].update({"coremltools": coremltools.__version__, "torch": torch.__version__.split("+")[0]})
json.dump(cfg, open(f"{a.artifacts}/model_config.json", "w"), indent=2)
print("expected rows:", [round(c["expected_rul"], 3) for c in cases])
print("uncertainty_days", cfg["uncertainty_days"])
