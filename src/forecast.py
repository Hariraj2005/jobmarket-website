"""Forecast the monthly share of job posts that mention each skill.

Order of time: older months (training) | 12 validation | 12 test.
The model is chosen on validation and its error is reported on test.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA

from config import DATA_DIR

HORIZON = 12
LAGS = 12


def last_value(y, h):
    return np.repeat(y[-1], h)


def linear_trend(y, h):
    recent = y[-24:]
    x = np.arange(len(recent)).reshape(-1, 1)
    model = LinearRegression().fit(x, recent)
    return model.predict(np.arange(len(recent), len(recent) + h).reshape(-1, 1))


def random_forest(y, h):
    """Predicts the next month's change from the previous 12 changes."""
    d = np.diff(y)
    X = np.array([d[i - LAGS:i] for i in range(LAGS, len(d))])
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42)
    model.fit(X, d[LAGS:])
    window, level, out = list(d[-LAGS:]), y[-1], []
    for _ in range(h):
        step = model.predict([window])[0]
        level += step
        out.append(level)
        window = window[1:] + [step]
    return np.array(out)


def arima(y, h):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(ARIMA(y, order=(1, 1, 1)).fit().forecast(h))


MODELS = {"last_value": last_value, "linear": linear_trend,
          "random_forest": random_forest, "arima": arima}


def errors(actual, predicted):
    diff = actual - np.clip(predicted, 0, 100)
    return float(np.mean(np.abs(diff))), float(np.sqrt(np.mean(diff ** 2)))


def evaluate(y):
    """Choose a model on validation, score it on test, then forecast the future."""
    if len(y) < 60:
        raise ValueError("Need at least 60 months of history")
    train, valid = y[:-2 * HORIZON], y[-2 * HORIZON:-HORIZON]
    best = min(MODELS, key=lambda m: errors(valid, MODELS[m](train, HORIZON))[0])
    past, test = y[:-HORIZON], y[-HORIZON:]
    mae, rmse = errors(test, MODELS[best](past, HORIZON))
    base_mae, _ = errors(test, last_value(past, HORIZON))
    future = np.clip(MODELS[best](y, HORIZON), 0, 100)
    return {"model": best, "test_mae": mae, "test_rmse": rmse, "baseline_mae": base_mae,
            "current": float(y[-HORIZON:].mean()), "predicted": float(future[-1])}


def main():
    share = pd.read_csv(DATA_DIR / "hn_monthly_share.csv", index_col="month")
    top = share.tail(HORIZON).mean().sort_values(ascending=False).head(15).index
    table = pd.DataFrame.from_dict(
        {s: evaluate(share[s].to_numpy(float)) for s in top}, orient="index")
    table.to_csv(DATA_DIR / "forecast.csv", index_label="skill")
    end = pd.Period(share.index[-1], freq="M")
    print(f"History ends {end}. 'predicted' is the estimate for {end + HORIZON}.")
    print("All values are % of job posts; MAE/RMSE are in percentage points.\n")
    print(table.to_string(float_format="{:.2f}".format))

    change = share.tail(12).mean() - share.iloc[-24:-12].mean()
    print("\nFastest rising in the last 12 months of data (historical, not a prediction):")
    print(change.sort_values(ascending=False).head(5).round(2).to_string())


if __name__ == "__main__":
    main()
