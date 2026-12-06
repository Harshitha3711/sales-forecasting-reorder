"""Core logic for the Demand Forecasting and Smart Reorder project.

Everything that is not drawing lives here, so it can be tested without Streamlit.
Weekly data means: one row per week (week ends on Sunday), one column per product code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:  # the real model used in the project
    from xgboost import XGBRegressor as _Model

    MODEL_NAME = "XGBoost"
except ImportError:  # keeps the code testable on machines without xgboost
    from sklearn.ensemble import GradientBoostingRegressor as _Model

    MODEL_NAME = "Gradient Boosting"

FEATURES = ["lag1", "lag2", "lag4", "avg4", "month"]
TEST_WEEKS = 8
VAL_WEEKS = 8
MIN_WEEKS = 30
LOST_PROFIT = 2.0  # assumed money lost per unit we could not sell
EXTRA_COST = 0.5   # assumed cost of each unsold unit
ALERT_HIGH = "🔴 HIGH"
ALERT_MEDIUM = "🟡 MEDIUM"
ALERT_OK = "🟢 OK"


# ---------------------------------------------------------------- data preparation
def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep real sales of real products: no returns, free items, postage or fees."""
    need = {"Quantity", "UnitPrice", "StockCode", "InvoiceDate"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    out["StockCode"] = out["StockCode"].astype(str)
    return out[out["StockCode"].str.match(r"^\d{5}")]


def weekly_totals(df, date_col="InvoiceDate", code_col="StockCode", qty_col="Quantity", codes=None):
    """Units sold per week (week ends Sunday) for each product, with empty weeks as 0."""
    x = df[[date_col, code_col, qty_col]].copy()
    x[date_col] = pd.to_datetime(x[date_col])
    x[code_col] = x[code_col].astype(str)
    if codes is not None:
        keep = [str(c) for c in codes]
        x = x[x[code_col].isin(keep)]
    if x.empty:
        return pd.DataFrame(columns=[str(c) for c in codes] if codes is not None else [])
    wk = x.groupby([code_col, pd.Grouper(key=date_col, freq="W")])[qty_col].sum().unstack(0)
    wk = wk.reindex(pd.date_range(wk.index.min(), wk.index.max(), freq="W")).fillna(0)
    wk.columns = [str(c) for c in wk.columns]
    return wk


def build_history_from_transactions(df, top_n=10, n_products=5):
    """Raw bills -> weekly history of the most regular best-sellers (as done in the notebook)."""
    clean = clean_transactions(df)
    top = clean.groupby("StockCode")["Quantity"].sum().nlargest(top_n).index
    weekly = weekly_totals(clean, codes=top).iloc[1:-1]  # first and last weeks are incomplete
    score = pd.DataFrame({"sold": (weekly > 0).mean(), "var": weekly.std() / weekly.mean()})
    chosen = score.sort_values(["sold", "var"], ascending=[False, True]).head(n_products).index.tolist()
    return weekly[chosen]


def load_history(path):
    h = pd.read_csv(path, index_col=0, parse_dates=True)
    h.columns = [str(c) for c in h.columns]
    return h


def validate_history(history: pd.DataFrame, min_weeks: int = MIN_WEEKS) -> None:
    if not isinstance(history, pd.DataFrame) or history.empty:
        raise ValueError("History is empty.")
    if not isinstance(history.index, pd.DatetimeIndex):
        raise ValueError("History index must be week-ending dates.")
    if history.index.has_duplicates or not history.index.is_monotonic_increasing:
        raise ValueError("Weeks must be unique and in date order.")
    if not all(pd.api.types.is_numeric_dtype(t) for t in history.dtypes):
        raise ValueError("All sales columns must be numbers.")
    if history.isna().any().any():
        raise ValueError("History contains missing values.")
    if (history < 0).any().any():
        raise ValueError("History contains negative sales.")
    if len(history) > 1 and (history.index.to_series().diff().dropna() != pd.Timedelta(days=7)).any():
        raise ValueError("Weeks must be consecutive (7 days apart).")
    if len(history) < min_weeks:
        raise ValueError(f"Need at least {min_weeks} weeks of history, found {len(history)}.")


# ---------------------------------------------------------------- features and model
def feature_frame(s: pd.Series) -> pd.DataFrame:
    """Features for one product. Every feature uses earlier weeks only."""
    f = pd.DataFrame({"y": s})
    f["lag1"] = s.shift(1)
    f["lag2"] = s.shift(2)
    f["lag4"] = s.shift(4)
    f["avg4"] = s.shift(1).rolling(4).mean()
    f["month"] = s.index.month
    return f.dropna()


def feature_table(history: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for code in history.columns:
        f = feature_frame(history[code])
        f["code"] = code
        frames.append(f)
    return pd.concat(frames)


def _fit(rows: pd.DataFrame):
    model = _Model(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    return model.fit(rows[FEATURES], rows["y"])


def _next_row(s: pd.Series, week: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame([[s.iloc[-1], s.iloc[-2], s.iloc[-4], s.tail(4).mean(), week.month]], columns=FEATURES)


def forecast_next_week(history, test_weeks=TEST_WEEKS, val_weeks=VAL_WEEKS):
    """Forecast the next week for every product.

    Returns (forecast table, validation frame, test frame).
    The method (average or ML model) is chosen on the validation weeks and reported on the
    untouched test weeks.
    """
    validate_history(history)
    full = feature_table(history)
    val_start = history.index[-(test_weeks + val_weeks)]
    test_start = history.index[-test_weeks]

    va = full[(full.index >= val_start) & (full.index < test_start)].copy()
    va["ml"] = _fit(full[full.index < val_start]).predict(va[FEATURES])
    te = full[full.index >= test_start].copy()
    te["ml"] = _fit(full[full.index < test_start]).predict(te[FEATURES])
    final = _fit(full)
    next_week = history.index[-1] + pd.Timedelta(weeks=1)

    rows = []
    for code in history.columns:
        v, t, s = va[va["code"] == code], te[te["code"] == code], history[code]
        val_avg = (v["y"] - v["avg4"]).abs().mean()
        val_ml = (v["y"] - v["ml"]).abs().mean()
        best = "ml" if val_ml < val_avg else "avg4"
        expected = float(final.predict(_next_row(s, next_week))[0]) if best == "ml" else float(s.tail(4).mean())
        expected = max(0.0, expected)
        err = v["y"] - v[best]
        low = max(0.0, expected + err.quantile(0.1))
        high = max(expected, expected + err.quantile(0.9))
        rows.append({
            "code": code,
            "method": MODEL_NAME if best == "ml" else "Average",
            "low": int(round(low)),
            "expected": int(round(expected)),
            "high": int(round(high)),
            "test_MAE": int(round((t["y"] - t[best]).abs().mean())),
            "val_MAE_average": round(float(val_avg), 1),
            "val_MAE_model": round(float(val_ml), 1),
        })
    return pd.DataFrame(rows), va, te


def walk_forward(history: pd.DataFrame, n_weeks: int = TEST_WEEKS) -> pd.DataFrame:
    """Honest back-test: for each recent week, train only on earlier weeks and predict it."""
    validate_history(history)
    ft = feature_table(history)
    out = []
    for week in history.index[-n_weeks:]:
        model = _fit(ft[ft.index < week])
        row = ft[ft.index == week].copy()
        row["ml"] = model.predict(row[FEATURES])
        row["week"] = week
        out.append(row[["week", "code", "y", "avg4", "ml"]].rename(columns={"y": "actual"}))
    return pd.concat(out, ignore_index=True)


def walk_forward_summary(wf: pd.DataFrame) -> pd.DataFrame:
    g = wf.assign(err_avg=(wf["actual"] - wf["avg4"]).abs(), err_ml=(wf["actual"] - wf["ml"]).abs())
    s = g.groupby("code").agg(MAE_average=("err_avg", "mean"), MAE_model=("err_ml", "mean"),
                              actual_total=("actual", "sum"), err_avg_sum=("err_avg", "sum"),
                              err_ml_sum=("err_ml", "sum"))
    s["WAPE_average_%"] = 100 * s["err_avg_sum"] / s["actual_total"].replace(0, np.nan)
    s["WAPE_model_%"] = 100 * s["err_ml_sum"] / s["actual_total"].replace(0, np.nan)
    s["better"] = np.where(s["MAE_model"] < s["MAE_average"], MODEL_NAME, "Average")
    return s[["MAE_average", "MAE_model", "WAPE_average_%", "WAPE_model_%", "better"]].round(1).reset_index()


# ---------------------------------------------------------------- reorder decisions
def cost(actual, predicted, lost_profit=LOST_PROFIT, extra_cost=EXTRA_COST) -> float:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    short = np.clip(actual - predicted, 0, None)
    extra = np.clip(predicted - actual, 0, None)
    return float((short * lost_profit + extra * extra_cost).sum())


def cost_table(te: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in fc.iterrows():
        t = te[te["code"] == r["code"]]
        pick = "ml" if r["method"] != "Average" else "avg4"
        rows.append({"code": r["code"], "cost_average": round(cost(t["y"], t["avg4"])),
                     "cost_our_choice": round(cost(t["y"], t[pick]))})
    return pd.DataFrame(rows)


def reorder_table(fc, stock, lead=1, change_pct=0):
    """Order quantity, stock-out alert and money at risk. `stock` maps code -> units."""
    d = fc.copy()
    d["stock"] = d["code"].map(stock).fillna(0)
    factor = 1 + change_pct / 100
    for col in ["low", "expected", "high"]:
        d[col] = (d[col] * factor).round()
    weeks = lead + 1
    safety = (d["high"] - d["expected"]) * np.sqrt(weeks)
    d["order_qty"] = (d["expected"] * weeks + safety - d["stock"]).clip(lower=0).round()
    d["alert"] = np.select([d["stock"] < d["expected"] * lead, d["stock"] < d["high"] * lead],
                           [ALERT_HIGH, ALERT_MEDIUM], default=ALERT_OK)
    d["money_at_risk"] = (d["expected"] * weeks - d["stock"]).clip(lower=0) * LOST_PROFIT
    return d


def simulate_stock(low, mid, high, stock, lead=1, n_weeks=12, seed=42) -> pd.DataFrame:
    """Week-by-week stock with random demand between low and high (a simulation, not a forecast)."""
    low, mid, high = sorted([float(low), float(mid), float(high)])
    weeks = lead + 1
    target = mid * weeks + (high - mid) * np.sqrt(weeks)
    rng = np.random.default_rng(seed)
    stock, coming, rows = float(stock), {}, []
    for w in range(1, n_weeks + 1):
        stock += coming.pop(w, 0)
        demand = rng.triangular(low, mid, high + 1)
        sold = min(stock, demand)
        stock -= sold
        order = max(0.0, target - stock - sum(coming.values()))
        coming[w + lead] = order
        rows.append([w, round(stock), round(demand), round(demand - sold), round(order)])
    return pd.DataFrame(rows, columns=["Week", "Stock left", "Demand", "Lost sales", "Ordered"])


# ---------------------------------------------------------------- uploads
def _lower_columns(df):
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    return out


def parse_sales_upload(df, known_codes, drop_last_week=True):
    """Daily or weekly sales rows (date, code, quantity) -> weekly totals + messages."""
    msgs = []
    x = _lower_columns(df)
    missing = {"date", "code", "quantity"} - set(x.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}. Use: date, code, quantity.")
    x = x[["date", "code", "quantity"]].copy()
    x["code"] = x["code"].astype(str).str.strip()
    x["date"] = pd.to_datetime(x["date"], errors="coerce")
    x["quantity"] = pd.to_numeric(x["quantity"], errors="coerce")
    bad = int(x["date"].isna().sum() + x["quantity"].isna().sum())
    x = x.dropna()
    if bad:
        msgs.append(f"Ignored {bad} rows with an unreadable date or quantity.")
    neg = int((x["quantity"] <= 0).sum())
    x = x[x["quantity"] > 0]
    if neg:
        msgs.append(f"Ignored {neg} rows with zero or negative quantity (returns).")
    known = [str(c) for c in known_codes]
    unknown = sorted(set(x["code"]) - set(known))
    if unknown:
        msgs.append(f"Ignored unknown product codes: {unknown}.")
    x = x[x["code"].isin(known)]
    if x.empty:
        raise ValueError("No usable rows left. Check the date format (YYYY-MM-DD) and the product codes.")
    weekly = weekly_totals(x, date_col="date", code_col="code", qty_col="quantity", codes=known)
    last_end = weekly.index[-1]
    if drop_last_week and x["date"].max().normalize() < last_end:
        weekly = weekly.iloc[:-1]
        msgs.append(f"Dropped the last week (ending {last_end:%d %b %Y}) because it is incomplete.")
    if weekly.empty:
        raise ValueError("No complete week in the file.")
    return weekly.reindex(columns=known).fillna(0), msgs


def merge_history(history: pd.DataFrame, new_weekly: pd.DataFrame):
    """Add new weeks to the history. Overlapping weeks are replaced. Gaps are refused."""
    new = new_weekly.reindex(columns=history.columns).fillna(0)
    replaced = int(new.index.isin(history.index).sum())
    out = pd.concat([history[~history.index.isin(new.index)], new]).sort_index()
    gaps = pd.date_range(out.index.min(), out.index.max(), freq="W").difference(out.index)
    if len(gaps):
        raise ValueError(f"Missing weeks would create a gap, first one ending {gaps[0]:%d %b %Y}. "
                         "Upload complete weeks that continue from the last week in the history.")
    added = len(new) - replaced
    return out, f"Added {added} new week(s), replaced {replaced} existing week(s)."


def parse_stock_upload(df, known_codes):
    x = _lower_columns(df)
    missing = {"code", "stock"} - set(x.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}. Use: code, stock.")
    x["code"] = x["code"].astype(str).str.strip()
    x["stock"] = pd.to_numeric(x["stock"], errors="coerce")
    if x["stock"].isna().any():
        raise ValueError("Some stock values are not numbers.")
    if (x["stock"] < 0).any():
        raise ValueError("Stock cannot be negative.")
    known = [str(c) for c in known_codes]
    msgs = []
    unknown = sorted(set(x["code"]) - set(known))
    if unknown:
        msgs.append(f"Ignored unknown product codes: {unknown}.")
    x = x[x["code"].isin(known)]
    if x.empty:
        raise ValueError("No known product codes in the file.")
    return {c: int(round(v)) for c, v in zip(x["code"], x["stock"])}, msgs


def sample_sales_upload(history: pd.DataFrame, weeks: int = 2, seed: int = 7) -> pd.DataFrame:
    """Practice file that continues the history. The numbers are made up for trying the feature."""
    rng = np.random.default_rng(seed)
    start = history.index[-1] + pd.Timedelta(days=1)
    days = pd.date_range(start, periods=7 * weeks, freq="D")
    rows = []
    for code in history.columns:
        daily = max(history[code].tail(8).mean() / 7, 1)
        for day in days:
            rows.append([day.strftime("%Y-%m-%d"), code, int(rng.poisson(daily))])
    return pd.DataFrame(rows, columns=["date", "code", "quantity"])


def sample_stock_upload(history: pd.DataFrame, stock: int = 1000) -> pd.DataFrame:
    return pd.DataFrame({"code": list(history.columns), "stock": stock})


# ---------------------------------------------------------------- checks
def data_quality(history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code in history.columns:
        s = history[code]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        rows.append({"code": code, "weeks": len(s), "weeks_with_sales_%": round(100 * (s > 0).mean(), 1),
                     "zero_weeks": int((s == 0).sum()), "outlier_weeks": int((s > q3 + 3 * (q3 - q1)).sum()),
                     "mean": round(float(s.mean())), "max": round(float(s.max()))})
    return pd.DataFrame(rows)


def self_checks(history: pd.DataFrame, fc: pd.DataFrame) -> list[dict]:
    """Quick rules that must hold for the current data. Shown on the Testing page."""
    results = []

    def add(name, ok, detail=""):
        results.append({"check": name, "passed": bool(ok), "detail": detail})

    try:
        validate_history(history)
        add("History is valid (dates, numbers, consecutive weeks)", True, f"{len(history)} weeks")
    except ValueError as e:
        add("History is valid (dates, numbers, consecutive weeks)", False, str(e))
    add("No missing or negative sales", not history.isna().any().any() and not (history < 0).any().any())
    add("Forecast has low <= expected <= high for every product",
        ((fc["low"] <= fc["expected"]) & (fc["expected"] <= fc["high"])).all())
    add("Forecasts are never negative", (fc[["low", "expected", "high"]] >= 0).all().all())
    add("Every product has a forecast", set(fc["code"]) == set(history.columns))
    stock = {c: 1000 for c in history.columns}
    r = reorder_table(fc, stock, lead=1)
    add("Order quantity is never negative", (r["order_qty"] >= 0).all())
    more = reorder_table(fc, {c: 2000 for c in history.columns}, lead=1)
    add("More stock never needs a larger order", (more["order_qty"] <= r["order_qty"]).all())
    longer = reorder_table(fc, stock, lead=3)
    add("Longer delivery never needs a smaller order", (longer["order_qty"] >= r["order_qty"]).all())
    first = fc.iloc[0]
    sim = simulate_stock(first["low"], first["expected"], first["high"], 1000)
    add("Simulation never shows negative stock", (sim["Stock left"] >= 0).all())
    add("Simulation lost sales never exceed demand", (sim["Lost sales"] <= sim["Demand"] + 1).all())
    return results
