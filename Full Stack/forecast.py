"""
forecast.py - the model and data code behind the MGT488 demand-forecasting app.

Everything here is copied from the notebook (MGT488_demand_forecasting_LSTM_Run.ipynb) so that the
app gives exactly the same numbers: same scaling (training days only), same 28-day windows, same
calendar features, same LSTMForecaster, same inventory rule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

LOOKBACK, HORIZON = 28, 7            # the model reads 28 days and predicts the next 7
TRAIN_END, VAL_END = "2016-12-31", "2017-06-30"
N_FEAT = 5                           # scaled sales + 4 calendar numbers per day
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MODELS = ["LSTM", "Ridge", "Seasonal naive", "Naive", "Moving average"]


# ----------------------------------------------------------------------------------------------
# 1. The neural network (identical to the notebook; parameter names are kept so the saved
#    state_dict loads without changes)
# ----------------------------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    def __init__(self, n_store, n_item, hidden=64, layers=2, dropout=0.2, emb_dim=8,
                 rnn="LSTM", use_emb=True, use_cal=True):
        super().__init__()
        self.use_emb, self.use_cal = use_emb, use_cal
        n_in = N_FEAT if use_cal else 1
        Rnn = nn.LSTM if rnn == "LSTM" else nn.GRU
        self.rnn = Rnn(n_in, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        if use_emb:
            self.emb_store = nn.Embedding(n_store, emb_dim)
            self.emb_item = nn.Embedding(n_item, emb_dim)
        head_in = hidden + (2 * emb_dim if use_emb else 0)
        self.head = nn.Sequential(nn.Linear(head_in, 64), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(64, HORIZON))

    def forward(self, x, store, item):
        if not self.use_cal:
            x = x[:, :, :1]
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        if self.use_emb:
            h = torch.cat([h, self.emb_store(store), self.emb_item(item)], dim=1)
        return self.head(h)


class Forecaster:
    """Loads model_weights.pt and turns windows of scaled data into scaled 7-day forecasts."""

    def __init__(self, ckpt_path, device="cpu"):
        try:
            ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        except Exception:                                   # older checkpoint format
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        c = ck["config"]
        self.config = c
        self.device = device
        self.model = LSTMForecaster(ck["n_store"], ck["n_item"], c["hidden"], c["layers"],
                                    c["dropout"], 8, c["rnn"], c["use_emb"], c["use_cal"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    @torch.no_grad()
    def predict_scaled(self, X, store, item, batch=4096):
        out = []
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(self.device)
            sb = torch.from_numpy(np.ascontiguousarray(store[i:i + batch])).long().to(self.device)
            ib = torch.from_numpy(np.ascontiguousarray(item[i:i + batch])).long().to(self.device)
            out.append(self.model(xb, sb, ib).cpu().numpy())
        return np.concatenate(out)


class RidgeModel:
    """The Ridge baseline, stored as plain arrays (made by fit_ridge.py with the notebook's settings)."""

    def __init__(self, path):
        z = np.load(path)
        self.coef, self.intercept = z["coef"], z["intercept"]

    def predict_scaled(self, X, store=None, item=None):
        return X.reshape(len(X), -1) @ self.coef.T + self.intercept


# ----------------------------------------------------------------------------------------------
# 2. Data: one row per store-item series, one column per day
# ----------------------------------------------------------------------------------------------
@dataclass
class Data:
    sales: np.ndarray            # (N, T) units
    dates: pd.DatetimeIndex      # (T,)
    store_no: np.ndarray         # (N,) real store number (1..10)
    item_no: np.ndarray          # (N,) real item number (1..50)
    store_id: np.ndarray         # (N,) 0-based index used by the embedding
    item_id: np.ndarray
    mu: np.ndarray               # (N,1) training-days mean
    sd: np.ndarray               # (N,1) training-days std
    cal: np.ndarray              # (T,4) calendar features
    n_train: int
    n_val_end: int

    @property
    def N(self): return self.sales.shape[0]
    @property
    def T(self): return self.sales.shape[1]
    @property
    def scaled(self): return (self.sales - self.mu) / self.sd

    def series_index(self, store, item):
        return int(np.where((self.store_no == store) & (self.item_no == item))[0][0])


def load_data(csv_path, scaler_path=None) -> Data:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    if not {"date", "store", "item", "sales"} <= set(df.columns):
        raise ValueError(f"unexpected columns in {csv_path}: {list(df.columns)}")
    df = df.drop_duplicates(["date", "store", "item"])
    df.loc[df["sales"] < 0, "sales"] = np.nan
    wide = df.pivot_table(index=["store", "item"], columns="date", values="sales")
    wide = wide.reindex(columns=pd.date_range(df["date"].min(), df["date"].max(), freq="D"))
    wide = wide.T.ffill().T.fillna(0)                        # previous day only, never the future
    sales = wide.to_numpy(dtype=float)
    dates = wide.columns
    store_no = wide.index.get_level_values("store").to_numpy()
    item_no = wide.index.get_level_values("item").to_numpy()
    store_id = pd.factorize(store_no, sort=True)[0]
    item_id = pd.factorize(item_no, sort=True)[0]
    n_train = int((dates <= TRAIN_END).sum())
    n_val_end = int((dates <= VAL_END).sum())
    mu = sales[:, :n_train].mean(axis=1, keepdims=True)
    sd = sales[:, :n_train].std(axis=1, keepdims=True) + 1e-8
    if scaler_path is not None:                              # is this the same data the model was trained on?
        z = np.load(scaler_path)
        if not (np.allclose(z["mu"], mu) and np.allclose(z["sd"], sd)):
            raise ValueError("train.csv does not match the data the model was trained on "
                             "(scaling statistics differ). Use the original Kaggle train.csv.")
    dow, month = dates.dayofweek.to_numpy(), dates.month.to_numpy()
    cal = np.stack([np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                    np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)], axis=1)
    return Data(sales, dates, store_no, item_no, store_id, item_id, mu, sd, cal, n_train, n_val_end)


def make_windows(d: Data, origins, series):
    """Model inputs for forecast origins `origins` (day indices) and series `series` (row indices).
    Order is series-major, like the notebook: row = k * len(origins) + m."""
    origins, series = np.asarray(origins), np.asarray(series)
    past = origins[:, None] - LOOKBACK + np.arange(LOOKBACK)            # (M, L)
    K, M = len(series), len(origins)
    xs = d.scaled[series][:, past]                                      # (K, M, L)
    xc = np.broadcast_to(d.cal[past], (K, M, LOOKBACK, d.cal.shape[1]))
    X = np.concatenate([xs[..., None], xc], axis=-1).reshape(K * M, LOOKBACK, N_FEAT).astype(np.float32)
    return X, np.repeat(series, M)


def to_units(d: Data, z, series_rows, K, M):
    """scaled predictions (K*M, H) -> units (K, M, H), never below 0."""
    z = z.reshape(K, M, HORIZON)
    return np.clip(z * d.sd[series_rows][:, :, None] + d.mu[series_rows][:, :, None], 0, None)


def predict_units(d: Data, model, origins, series):
    X, rows = make_windows(d, origins, series)
    z = model.predict_scaled(X, d.store_id[rows], d.item_id[rows])
    return to_units(d, z, np.asarray(series), len(series), len(origins))


# ----------------------------------------------------------------------------------------------
# 3. Metrics and the inventory rule (same formulas as the notebook / report)
# ----------------------------------------------------------------------------------------------
def metrics(y, p):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    e = p - y
    pos = y > 0
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "MAPE": float((np.abs(e[pos]) / y[pos]).mean() * 100),
            "WAPE": float(np.abs(e).sum() / y.sum() * 100), "Bias": float(e.sum() / y.sum() * 100)}


def stock_quantity(pred, sigma, z):
    """Q = max(0, forecast + z * sigma)."""
    return np.maximum(pred + z * sigma, 0)


def simulate(pred, y, sigma, z):
    """pred, y: (N, M, H); sigma: (N, H). Fill rate, stock-out rate and excess stock on those days."""
    Q = stock_quantity(pred, sigma[:, None, :], z)
    return {"fill_rate": float(100 * (1 - np.maximum(y - Q, 0).sum() / y.sum())),
            "stockout_rate": float(100 * (y > Q).mean()),
            "avg_excess": float(np.maximum(Q - y, 0).mean())}


def normal_service_level(z):
    """Share of days covered if errors were normal (z = 1.28 -> about 90 %)."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# ----------------------------------------------------------------------------------------------
# 4. Predictions for ALL series on the validation and test months (used for sigma and the checks)
# ----------------------------------------------------------------------------------------------
def test_origins(d: Data):  return np.arange(d.n_val_end, d.T - HORIZON + 1)
def val_origins(d: Data):   return np.arange(d.n_train, d.n_val_end - HORIZON + 1)


def seasonal_naive(d: Data, origins, series):
    idx = np.asarray(origins)[:, None] - 7 + np.arange(HORIZON)
    return d.sales[np.asarray(series)][:, idx]                           # (K, M, H)


@dataclass
class Fleet:
    pred: dict      # {"val": {model: (N,M,H)}, "test": {...}}
    y: dict         # {"val": (N,M,H), "test": (N,M,H)}
    sigma: dict     # {model: (N,H)}  std of the validation residuals


def run_fleet(d: Data, lstm, ridge, chunk=50) -> Fleet:
    allrows = np.arange(d.N)
    pred, y = {}, {}
    for name, origins in (("val", val_origins(d)), ("test", test_origins(d))):
        fut = origins[:, None] + np.arange(HORIZON)
        y[name] = d.sales[:, fut]
        parts = {"LSTM": [], "Ridge": []}
        for i in range(0, d.N, chunk):
            rows = allrows[i:i + chunk]
            parts["LSTM"].append(predict_units(d, lstm, origins, rows))
            parts["Ridge"].append(predict_units(d, ridge, origins, rows))
        pred[name] = {k: np.concatenate(v) for k, v in parts.items()}
        pred[name]["Seasonal naive"] = seasonal_naive(d, origins, allrows)
    sigma = {m: (pred["val"][m] - y["val"]).std(axis=1) + 1e-6 for m in pred["val"]}
    return Fleet(pred, y, sigma)


# ----------------------------------------------------------------------------------------------
# 5. One store-item, one forecast date (what the app shows)
# ----------------------------------------------------------------------------------------------
def origin_index(d: Data, date):
    """Day index of a forecast start date. The day after the last data day is allowed (= 'latest')."""
    date = pd.Timestamp(date)
    if date == d.dates[-1] + pd.Timedelta(days=1):
        return d.T
    return int(d.dates.get_loc(date))


def forecast_one(d: Data, lstm, ridge, fleet: Fleet, store, item, date, z=1.28):
    s = d.series_index(store, item)
    o = origin_index(d, date)
    if o < LOOKBACK:
        raise ValueError("need at least 28 days of history before the forecast date")
    S, H = d.sales[s], HORIZON
    p = {"LSTM": predict_units(d, lstm, [o], [s])[0, 0],
         "Ridge": predict_units(d, ridge, [o], [s])[0, 0],
         "Seasonal naive": S[o - 7 + np.arange(H)],
         "Naive": np.repeat(S[o - 1], H).astype(float),
         "Moving average": np.repeat(S[o - 7:o].mean(), H)}
    sigma = fleet.sigma["LSTM"][s]
    fut_dates = pd.date_range(d.dates[0] + pd.Timedelta(days=o), periods=H)
    return {"series": s, "store": store, "item": item, "origin": o, "z": z,
            "ctx_dates": d.dates[o - LOOKBACK:o], "ctx_sales": S[o - LOOKBACK:o],
            "fut_dates": fut_dates,
            "actual": S[o:o + H] if o + H <= d.T else None,
            "pred": p, "sigma": sigma, "stock": stock_quantity(p["LSTM"], sigma, z)}
