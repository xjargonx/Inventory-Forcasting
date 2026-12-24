"""Fits the Ridge baseline exactly as the notebook does (alpha=10, every 2nd training window) and
saves its coefficients to ridge_coef.npz so the app does not have to rebuild 357,000 training windows.
Usage:  python fit_ridge.py data/train.csv"""
import sys
import numpy as np
from sklearn.linear_model import Ridge
import forecast as F

csv = sys.argv[1] if len(sys.argv) > 1 else "data/train.csv"
d = F.load_data(csv, "scaler_stats.npz")
origins = np.arange(F.LOOKBACK, d.n_train - F.HORIZON + 1, 2)             # TRAIN_STRIDE = 2
X, rows = F.make_windows(d, origins, np.arange(d.N))
K, M = d.N, len(origins)
Y = d.scaled[:, origins[:, None] + np.arange(F.HORIZON)].reshape(K * M, F.HORIZON)
r = Ridge(alpha=10.0).fit(X.reshape(len(X), -1), Y)
np.savez("ridge_coef.npz", coef=r.coef_, intercept=r.intercept_)
print("saved ridge_coef.npz", r.coef_.shape)
