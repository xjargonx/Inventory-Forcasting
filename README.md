# Retail Demand Forecasting with an LSTM

MGT488 Advanced Deep Learning, Track A: Sequential Prediction and Time-Series Forecasting.

One PyTorch LSTM reads the last 28 days of sales and forecasts the next 7 days for 500 store-item series (10 stores × 50 items).

**Team:** Muhammad Ayaan Baig (FA23-BBD-088), Muhammad Ibrahim (FA23-BBD-096), Abeer Haidri (FA23-BBD-010)

## Results (test set, July–December 2017)

| Model | MAE | RMSE | MAPE % | WAPE % | Bias % |
|---|---|---|---|---|---|
| Naive | 12.58 | 16.71 | 23.32 | 20.50 | +1.27 |
| Seasonal naive | 9.22 | 12.12 | 18.04 | 15.03 | +1.83 |
| Moving average | 9.57 | 12.62 | 18.27 | 15.59 | +1.83 |
| Ridge | 7.32 | 9.62 | 13.90 | 11.93 | −1.90 |
| **LSTM** | **6.39** | **8.35** | **12.08** | **10.41** | **−2.72** |

In a stock simulation, the LSTM needed about 36% less excess stock than seasonal naive at the same fill rate.

## Repository structure

```
├── README.md
├── MGT488_demand_forecasting_LSTM_Run.ipynb   # data, training, tuning, evaluation
└── app/
    ├── app.py              # Streamlit app
    ├── forecast.py         # model and data code
    ├── plots.py            # app chart
    ├── fit_ridge.py        # rebuilds ridge_coef.npz
    ├── verify.py           # checks test MAE against results.json
    ├── model_weights.pt    # trained LSTM
    ├── scaler_stats.npz    # per-series mean and standard deviation
    ├── ridge_coef.npz      # Ridge baseline
    ├── results.json        # saved results
    ├── requirements.txt
    ├── .streamlit/config.toml
    └── data/               # train.csv goes here
```

## Data

Download `train.csv` from the Kaggle [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) and place it in `app/data/`.

## Setup

```bash
cd app
pip install -r requirements.txt
```

## Run the app

From the `app/` folder:

```bash
streamlit run app.py
```

## Verify the saved model

```bash
python verify.py
```

It should print `ALL OK`.

## Reproduce training

1. Install Jupyter: `pip install notebook`
2. Open the notebook and set `DATA_PATH` in the first code cell to your `train.csv`.
3. Run all cells from top to bottom. A GPU is faster, but a CPU also works.

The notebook writes the weights, scaling values, `results.json` and figures to its working folder. Exact numbers may differ slightly on other hardware or library versions.

## Limitations

The data has no prices, promotions, holidays or weather. Results come from one dataset and one six-month test period.

## Libraries

PyTorch, scikit-learn, pandas, NumPy, Matplotlib and Streamlit.
