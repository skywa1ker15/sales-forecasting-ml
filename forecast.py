"""Test the forecasting models fairly, then forecast the next 30 days."""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from prepare_data import ROOT, load_daily

HORIZON = 30
FOLDS = 5
LAGS = (1, 7, 14, 21)


def features(sales):
    """Describe each day using only what was known the day before."""
    past = sales.shift(1)
    table = pd.DataFrame({f"lag_{n}": sales.shift(n) for n in LAGS})
    table["mean_7"] = past.rolling(7).mean()
    table["std_7"] = past.rolling(7).std()
    table["mean_28"] = past.rolling(28).mean()
    for day in range(7):
        table[f"weekday_{day}"] = (sales.index.dayofweek == day).astype(int)
    return table


def predict_ahead(model, history, days):
    """Forecast one day at a time, feeding each forecast back in as history."""
    sales = history.copy()
    for _ in range(days):
        sales.loc[sales.index[-1] + pd.Timedelta(days=1)] = np.nan
        row = features(sales.iloc[-60:]).iloc[[-1]]
        sales.iloc[-1] = max(0.0, float(model.predict(row)[0]))
    return sales.iloc[-days:]


def fit_and_predict(model):
    def run(history, days):
        table = features(history).dropna()
        return predict_ahead(model().fit(table, history[table.index]), history, days)
    return run


def same_day_last_week(history, days):
    index = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=days)
    return pd.Series([history.iloc[-7 + i % 7] for i in range(days)], index=index)


def weekday_average(history, days):
    index = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=days)
    recent = history.iloc[-28:]
    means = recent.groupby(recent.index.dayofweek).mean()
    return pd.Series(means.loc[index.dayofweek].to_numpy(), index=index)


MODELS = {
    "Same day last week": same_day_last_week,
    "Weekday average, last 4 weeks": weekday_average,
    "Ridge regression": fit_and_predict(lambda: make_pipeline(StandardScaler(), Ridge(alpha=10))),
    "XGBoost": fit_and_predict(lambda: XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=2)),
}


def backtest(sales):
    """Pretend to be at several past dates and forecast the 30 days after each one."""
    rows = []
    for fold in range(FOLDS, 0, -1):
        cut = len(sales) - fold * HORIZON
        history, actual = sales.iloc[:cut], sales.iloc[cut:cut + HORIZON]
        for name, run in MODELS.items():
            error = (run(history, HORIZON) - actual).abs()
            rows.append({"model": name, "from": f"{actual.index[0]:%Y-%m-%d}",
                         "mae": error.mean(), "wape": error.sum() / actual.sum()})
    return pd.DataFrame(rows)


def save_chart(sales, forecast, name):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 4.5))
    axis.plot(sales.iloc[-90:], color="#33475b", label="Actual sales")
    axis.plot(forecast, color="#d1495b", label=f"Forecast: {name}")
    axis.set(ylabel="Daily sales (£)", title="The last 90 days and the next 30")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(ROOT / "reports" / "forecast.png", dpi=140)


def main():
    sales = load_daily()
    folds = backtest(sales)
    summary = folds.groupby("model")[["mae", "wape"]].mean().sort_values("mae")
    best = summary.index[0]
    forecast = MODELS[best](sales, HORIZON).rename("Forecast").rename_axis("Date").round(2)

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    forecast.to_csv(reports / "future_forecast.csv")
    save_chart(sales, forecast, best)
    result = {
        "days_of_history": len(sales), "horizon_days": HORIZON, "folds": FOLDS, "chosen": best,
        "average": summary.round(4).to_dict("index"),
        "folds_detail": folds.round(4).to_dict("records"),
    }
    (reports / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(summary.round(3).to_string())
    print(folds.pivot(index="from", columns="model", values="mae").round(0).to_string())


if __name__ == "__main__":
    main()
