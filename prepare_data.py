"""Turn the raw Online Retail file into daily sales.

Usage: python prepare_data.py path/to/Online_Retail.xlsx   (or .csv)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DAILY = ROOT / "data" / "daily_sales.csv"
COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice",
           "CustomerID", "Country"]


def read_raw(path):
    path = Path(path)
    data = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    if len(data.columns) != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {len(data.columns)}.")
    data.columns = COLUMNS
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], format="mixed")
    data[["InvoiceNo", "StockCode"]] = data[["InvoiceNo", "StockCode"]].astype(str)
    return data


def daily_sales(raw):
    """Sum sales by day, leaving out orders that were later cancelled in full."""
    # Real products start with five digits. The rest are fees, postage and corrections.
    raw = raw[raw["StockCode"].str.match(r"\d{5}")]
    is_cancel = raw["InvoiceNo"].str.startswith("C")
    orders = raw[~is_cancel & (raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)].copy()
    cancels = raw[is_cancel].copy()
    cancels["Quantity"] = -cancels["Quantity"]

    # Pair each cancelled line with one matching order line, newest first.
    key = ["CustomerID", "StockCode", "Quantity", "UnitPrice"]
    for frame in (orders, cancels):
        frame.sort_values("InvoiceDate", ascending=False, inplace=True)
        frame["n"] = frame.groupby(key, dropna=False).cumcount()
    paired = orders.merge(cancels[key + ["n"]], on=key + ["n"], how="left", indicator=True)
    kept = paired[paired["_merge"] == "left_only"]

    sales = (kept["Quantity"] * kept["UnitPrice"]).groupby(kept["InvoiceDate"].dt.normalize()).sum()
    sales = sales.asfreq("D", fill_value=0.0).rename("Sales").rename_axis("Date")
    # The file stops part of the way through its last day, so that day is not a full total.
    return sales.iloc[:-1].round(2)


def load_daily(path=DAILY):
    return pd.read_csv(path, parse_dates=["Date"], index_col="Date")["Sales"].asfreq("D")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sales = daily_sales(read_raw(sys.argv[1]))
    DAILY.parent.mkdir(exist_ok=True)
    sales.to_csv(DAILY)
    print(f"Saved {len(sales)} days, {sales.index[0]:%d %b %Y} to {sales.index[-1]:%d %b %Y}")
