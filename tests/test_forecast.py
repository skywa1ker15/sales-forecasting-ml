import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from forecast import MODELS, features
from prepare_data import COLUMNS, daily_sales, load_daily


def test_features_never_see_the_day_being_predicted():
    sales = load_daily()
    changed = sales.copy()
    changed.iloc[-1] = 1e9
    pd.testing.assert_series_equal(features(sales).iloc[-1], features(changed).iloc[-1])


def test_every_model_gives_30_usable_days():
    sales = load_daily()
    for name, run in MODELS.items():
        result = run(sales, 30)
        assert len(result) == 30 and result.index[0] == sales.index[-1] + pd.Timedelta(days=1), name
        assert np.isfinite(result).all() and (result >= 0).all(), name


def raw(*rows):
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"])
    return frame


def test_cancelled_orders_fees_and_the_part_day_are_left_out():
    sales = daily_sales(raw(
        ["1", "10001", "Cup", 2, "2011-01-01 09:00", 5.0, 1, "UK"],
        ["2", "10002", "Big order", 1000, "2011-01-01 10:00", 9.0, 2, "UK"],
        ["C3", "10002", "Big order", -1000, "2011-01-01 11:00", 9.0, 2, "UK"],
        ["4", "POST", "Postage", 1, "2011-01-01 12:00", 50.0, 1, "UK"],
        ["5", "10001", "Cup", 1, "2011-01-03 09:00", 5.0, 1, "UK"],
        ["6", "10001", "Cup", 1, "2011-01-04 09:00", 5.0, 1, "UK"],
    ))
    assert sales.tolist() == [10.0, 0.0, 5.0]


def test_one_cancellation_removes_only_one_order():
    sales = daily_sales(raw(
        ["1", "10001", "Cup", 2, "2011-01-01 09:00", 5.0, 1, "UK"],
        ["2", "10001", "Cup", 2, "2011-01-01 10:00", 5.0, 1, "UK"],
        ["C3", "10001", "Cup", -2, "2011-01-01 11:00", 5.0, 1, "UK"],
        ["4", "10001", "Cup", 1, "2011-01-02 09:00", 5.0, 1, "UK"],
    ))
    assert sales.tolist() == [10.0]
