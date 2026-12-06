import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CODES = ["85099B", "21212", "85123A", "22492", "84879"]


def make_history(weeks=52, seed=1):
    """Made-up weekly sales with a trend and a busy season, for testing only."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-12-05", periods=weeks, freq="W")
    data = {}
    for i, code in enumerate(CODES):
        base = 300 + 120 * i
        season = 1 + 0.4 * np.sin(np.arange(weeks) / 8 + i)
        data[code] = rng.poisson(base * season * (1 + np.arange(weeks) / 200)).astype(float)
    return pd.DataFrame(data, index=idx)


def make_transactions(days=380, seed=0):
    """Made-up bills in the same layout as UCI Online Retail, including bad rows."""
    rng = np.random.default_rng(seed)
    codes = CODES + ["23166", "47566", "20725", "22197", "POST", "DOT", "M"]
    rows = []
    for day in pd.date_range("2010-12-01", periods=days, freq="D"):
        if day.dayofweek == 5:
            continue  # the shop is closed on Saturdays
        for code in codes:
            rows.append([f"5{rng.integers(10**5, 10**6)}", code, "ITEM", int(rng.poisson(40)) + 1,
                         day + pd.Timedelta(hours=10), 2.5, 12345, "United Kingdom"])
    df = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity",
                                     "InvoiceDate", "UnitPrice", "CustomerID", "Country"])
    df.loc[df.index[::50], "Quantity"] = -5      # returns
    df.loc[df.index[::70], "UnitPrice"] = 0.0    # free items
    return df


@pytest.fixture
def history():
    return make_history()


@pytest.fixture
def transactions():
    return make_transactions()
