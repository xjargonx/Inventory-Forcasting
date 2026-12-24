"""
Retail demand forecasting app  -  MGT488 Advanced Deep Learning, Track A.
Run with:   streamlit run app.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import forecast as F
from plots import forecast_chart

BASE = Path(__file__).parent
CSV = BASE / "data" / "train.csv"
WEIGHTS, SCALER, RIDGE, RESULTS = (BASE / n for n in
                                   ("model_weights.pt", "scaler_stats.npz", "ridge_coef.npz", "results.json"))

st.set_page_config(page_title="Retail demand forecast", page_icon=None, layout="wide")


# ---------------------------------------------------------------- loading (runs once, then cached)
@st.cache_resource(show_spinner=False)
def load_all():
    d = F.load_data(CSV, SCALER)
    lstm, ridge = F.Forecaster(WEIGHTS), F.RidgeModel(RIDGE)
    fleet = F.run_fleet(d, lstm, ridge)
    return d, lstm, ridge, fleet


missing = [p.name for p in (WEIGHTS, SCALER, RIDGE) if not p.exists()]
if missing:
    st.error("Missing file(s) next to app.py: " + ", ".join(missing))
    st.stop()
if not CSV.exists():
    st.warning("The sales data is not in the app folder yet. Upload the Kaggle **train.csv** "
               "(or copy it to `data/train.csv`).")
    up = st.file_uploader("train.csv", type="csv")
    if up is not None:
        CSV.parent.mkdir(exist_ok=True)
        CSV.write_bytes(up.getvalue())
        st.rerun()
    st.stop()

with st.spinner("Loading the model and checking it on the validation and test months (about a minute the first time)..."):
    try:
        data, lstm, ridge, fleet = load_all()
    except ValueError as e:
        st.error(str(e))
        st.stop()

# ---------------------------------------------------------------- sidebar controls
with st.sidebar:
    st.header("Choose a forecast")
    store = st.selectbox("Store", sorted(set(data.store_no.tolist())))
    item = st.selectbox("Item", sorted(set(data.item_no.tolist())))
    mode = st.radio("Forecast for", ["Held-out test months", "The week after the data ends"],
                    help="Test months (Jul-Dec 2017) were never used for training or tuning, so the real "
                         "sales can be shown next to the forecast. The second option forecasts 1-7 Jan 2018.")
    if mode == "Held-out test months":
        lo = data.dates[data.n_val_end].date()
        hi = data.dates[data.T - F.HORIZON].date()
        start = st.date_input("First forecast day", value=date(2017, 10, 2), min_value=lo, max_value=hi)
    else:
        start = (data.dates[-1] + pd.Timedelta(days=1)).date()
        st.caption(f"Forecasting {start:%d %b %Y} to {(start + pd.Timedelta(days=6)):%d %b %Y} "
                   "from the last 28 days of data.")
    z = st.slider("Safety cushion (z)", 0.0, 3.0, 1.28, 0.1,
                  help="Extra stock above the forecast, in units of the typical forecast error. "
                       "z = 1.28 would cover about 90% of days if errors were bell-shaped.")
    st.caption(f"If errors were bell-shaped, z = {z:.2f} would cover about "
               f"{100 * F.normal_service_level(z):.0f}% of days. The Performance tab shows what really happened.")

res = F.forecast_one(data, lstm, ridge, fleet, store, item, start, z)

# ---------------------------------------------------------------- main page
st.title("Retail demand forecast")
st.write(f"Store {store}, item {item}: what the LSTM expects this product to sell over the seven days from "
         f"{res['fut_dates'][0]:%A %d %B %Y}, and how much to stock.")

tab_fc, tab_perf, tab_about = st.tabs(["Forecast", "Performance", "About"])

with tab_fc:
    lstm_p, stock = res["pred"]["LSTM"], res["stock"]
    c = st.columns(4 if res["actual"] is not None else 2)
    c[0].metric("Forecast, 7 days (units)", f"{lstm_p.sum():.0f}")
    c[1].metric("Suggested stock, 7 days (units)", f"{stock.sum():.0f}")
    if res["actual"] is not None:
        a = res["actual"]
        mae, mae_sn = np.abs(lstm_p - a).mean(), np.abs(res["pred"]["Seasonal naive"] - a).mean()
        c[2].metric("Actual sales, 7 days (units)", f"{a.sum():.0f}")
        c[3].metric("LSTM error per day (MAE)", f"{mae:.1f}",
                    delta=f"{mae - mae_sn:+.1f} vs same weekday last week", delta_color="inverse")

    show = st.multiselect("Compare with", ["Seasonal naive", "Ridge", "Naive", "Moving average"],
                          default=["Seasonal naive"])
    fig = forecast_chart(res, show)
    st.pyplot(fig, clear_figure=True)

    rows = {"Date": [f"{x:%a %d %b}" for x in res["fut_dates"]],
            "LSTM forecast": lstm_p.round(1), "Suggested stock": np.ceil(stock).astype(int)}
    if res["actual"] is not None:
        rows["Actual sales"] = res["actual"].astype(int)
    for name in show:
        rows[name] = res["pred"][name].round(1)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Suggested stock = forecast + z x the typical forecast error of this store-item on that "
               "forecast day (measured on the validation months), rounded up. One 7-day window is a noisy "
               "test: the Performance tab scores every window.")

with tab_perf:
    st.subheader("Accuracy on the test months (July to December 2017)")
    if RESULTS.exists():
        r = json.loads(RESULTS.read_text())
        t = pd.DataFrame(r["test"]).T.loc[["Naive", "Seasonal naive", "Moving average", "Ridge", "LSTM"]]
        t.columns = ["MAE", "RMSE", "MAPE %", "WAPE %", "Bias %"]
        st.dataframe(t.round(2))
        st.caption("All 500 store-items and 89,000 forecast windows, in units. Lower is better, except that "
                   "bias should be close to zero (negative means the forecast is too low on average).")
    st.subheader(f"Stocking simulation at z = {z:.1f}")
    sim = {m: F.simulate(fleet.pred["test"][m], fleet.y["test"], fleet.sigma[m], z)
           for m in ["Seasonal naive", "Ridge", "LSTM"]}
    s = pd.DataFrame(sim).T
    s.columns = ["Fill rate %", "Stock-out days %", "Average excess units / day"]
    st.dataframe(s.round(2))
    st.caption("Computed live from the model on the test months. Fill rate is the share of demand that "
               "was in stock; excess is stock left over. The safety cushions come from the validation months, "
               "which were easier than the test months, so the LSTM and Ridge stock out on more days than the "
               "nominal 10% at z = 1.28. Compare models at the same fill rate, not the same z.")

with tab_about:
    st.write(
        "This app belongs to the MGT488 Advanced Deep Learning semester project, Track A (sequential "
        "prediction and time-series forecasting). It uses the public Kaggle *Store Item Demand Forecasting "
        "Challenge* data: daily sales of 50 items in 10 stores from 2013 to 2017.")
    st.write(
        f"The model is a two-layer LSTM with store and item embeddings ({lstm.n_params:,} trainable "
        "parameters, PyTorch). It reads the last 28 days of sales plus calendar information and predicts the "
        "next 7 days in one step. It was trained on 2013-2016, tuned on January-June 2017 and tested once on "
        "July-December 2017.")
    st.write(
        "Limits: there are no prices, promotions, holidays or weather in the data, the stock rule counts "
        "units only, and the model is slightly too low on average (about 2.7%). Results come from one dataset "
        "and one six-month test period.")
