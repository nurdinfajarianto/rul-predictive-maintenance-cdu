#!/usr/bin/env python3
"""Aggregate results_A/B/C.json into summary.json (mean ± sd over seeds)."""
import json, os, sys
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))


def load(name):
    p = os.path.join(D, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def agg(runs, model, key):
    v = np.array([r[model][key] for r in runs.values() if model in r], float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)) if len(v) else None


out = {}
for tag, fname, models in (("A", "results_A.json", ("gru", "lstm")),
                           ("B", "results_B.json", ("gru", "lstm", "ridge", "mean", "countdown")),
                           ("C", "results_C.json", ("gru", "lstm", "ridge", "mean", "countdown"))):
    runs = load(fname)
    if not runs:
        continue
    o = {"seeds": len(runs)}
    for m in models:
        o[m] = {k: agg(runs, m, k) for k in ("MAE", "RMSE", "MAPE", "R2")}
        o[m]["n_test"] = list(runs.values())[0][m]["n"]
    if tag == "A":
        o["params"] = {m: list(runs.values())[0][m]["params"] for m in models}
        o["gru_better_mae"] = sum(r["gru"]["MAE"] < r["lstm"]["MAE"] for r in runs.values())
        o["gru_better_rmse"] = sum(r["gru"]["RMSE"] < r["lstm"]["RMSE"] for r in runs.values())
        o["gru_better_r2"] = sum(r["gru"]["R2"] > r["lstm"]["R2"] for r in runs.values())
        o["mae_min_max_gru"] = [min(r["gru"]["MAE"] for r in runs.values()),
                                max(r["gru"]["MAE"] for r in runs.values())]
    else:
        o["gru_better_mae"] = sum(r["gru"]["MAE"] < r["lstm"]["MAE"] for r in runs.values())
        o["ridge_better_than_gru"] = sum(r["ridge"]["MAE"] < r["gru"]["MAE"] for r in runs.values())
    out[tag] = o

json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
