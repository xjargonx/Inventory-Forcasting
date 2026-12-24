"""Re-checks the saved model against the numbers in the report.  Usage:  python verify.py"""
import json
import numpy as np
import forecast as F

d = F.load_data("data/train.csv", "scaler_stats.npz")
lstm, ridge = F.Forecaster("model_weights.pt"), F.RidgeModel("ridge_coef.npz")
rep = json.load(open("results.json"))["test"]
o, rows = F.test_origins(d), np.arange(d.N)
y = d.sales[:, o[:, None] + np.arange(F.HORIZON)]
ok = True
for name, model in (("LSTM", lstm), ("Ridge", ridge)):
    m = F.metrics(y, F.predict_units(d, model, o, rows))
    good = abs(m["MAE"] - rep[name]["MAE"]) < 0.01
    ok &= good
    print(f"{name:6s} test MAE {m['MAE']:.4f}  (report {rep[name]['MAE']:.4f})  {'OK' if good else 'MISMATCH'}")
print("ALL OK" if ok else "SOMETHING DIFFERS")
