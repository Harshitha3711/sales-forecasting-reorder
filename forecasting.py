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
VAL_WEEKS = 12
MIN_WEEKS = 30
YEARLY_MIN_WEEKS = 100  # about two years: enough to learn 'same week last year'
YEARLY_VAL_WEEKS = 13   # more validation weeks, so the range is built from more errors
RANGE_LOW_Q = 0.05   # the range runs from the 5th to the 95th percentile of past errors;
RANGE_HIGH_Q = 0.95  # on made-up data this gave about 80% of weeks inside the range
VAL_BLOCK = 4        # the model is re-trained every 4 validation weeks, like in real use
RECENT_K = 0.4       # share of the last 2 weeks' average miss added to the next forecast (tested on made-up shifts)
RECENT_WEEKS = 2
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
def uses_yearly(history: pd.DataFrame) -> bool:
    """With about two years of data the model also sees the same week of last year."""
    return len(history) >= YEARLY_MIN_WEEKS


def feature_names(yearly: bool = False) -> list:
    return FEATURES + (["lag52"] if yearly else [])


def feature_frame(s: pd.Series, yearly: bool = False) -> pd.DataFrame:
    """Features for one product. Every feature uses earlier weeks only."""
    f = pd.DataFrame({"y": s})
    f["lag1"] = s.shift(1)
    f["lag2"] = s.shift(2)
    f["lag4"] = s.shift(4)
    f["avg4"] = s.shift(1).rolling(4).mean()
    f["month"] = s.index.month
    if yearly:
        f["lag52"] = s.shift(52)
    return f.dropna()


def feature_table(history: pd.DataFrame, yearly=None) -> pd.DataFrame:
    yearly = uses_yearly(history) if yearly is None else yearly
    frames = []
    for code in history.columns:
        f = feature_frame(history[code], yearly)
        f["code"] = code
        frames.append(f)
    return pd.concat(frames)


def _fit(rows: pd.DataFrame, feats=FEATURES):
    model = _Model(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    return model.fit(rows[feats], rows["y"])


def _next_row(s: pd.Series, week: pd.Timestamp, yearly: bool = False) -> pd.DataFrame:
    row = [s.iloc[-1], s.iloc[-2], s.iloc[-4], s.tail(4).mean(), week.month]
    if yearly:
        row.append(s.iloc[-52])  # the same week, one year before the week being forecast
    return pd.DataFrame([row], columns=feature_names(yearly))


def forecast_next_week(history, test_weeks=TEST_WEEKS, val_weeks=None, yearly=None, recent_k=RECENT_K):
    """Forecast the next week for every product.

    Returns (forecast table, validation frame, test frame).
    The method (average or ML model) is chosen on the validation weeks and reported on the
    untouched test weeks. The low-to-high range comes from the validation errors, and
    `range_hit_%` says how often the real test-week sales fell inside such a range.
    """
    validate_history(history)
    yearly = uses_yearly(history) if yearly is None else yearly
    if val_weeks is None:
        val_weeks = YEARLY_VAL_WEEKS if yearly else VAL_WEEKS
    if yearly and len(history) < 52 + test_weeks + val_weeks + 8:
        raise ValueError("Not enough weeks for the yearly feature (need about two years).")
    feats = feature_names(yearly)
    full = feature_table(history, yearly)
    val_start = history.index[-(test_weeks + val_weeks)]
    test_start = history.index[-test_weeks]

    va = full[(full.index >= val_start) & (full.index < test_start)].copy()
    # rolling validation: predict each block of weeks with a model trained only on earlier weeks
    va["ml"] = np.nan
    weeks_v = va.index.unique().sort_values()
    for i in range(0, len(weeks_v), VAL_BLOCK):
        block = weeks_v[i:i + VAL_BLOCK]
        model = _fit(full[full.index < block[0]], feats)
        mask = va.index.isin(block)
        va.loc[mask, "ml"] = model.predict(va.loc[mask, feats])
    te = full[full.index >= test_start].copy()
    te["ml"] = _fit(full[full.index < test_start], feats).predict(te[feats])
    final = _fit(full, feats)
    next_week = history.index[-1] + pd.Timedelta(weeks=1)

    # 1) choose the method for every product on the validation weeks
    best_of, val_avg, val_ml, rel = {}, {}, {}, []
    for code in history.columns:
        v = va[va["code"] == code]
        val_avg[code] = (v["y"] - v["avg4"]).abs().mean()
        val_ml[code] = (v["y"] - v["ml"]).abs().mean()
        best_of[code] = "ml" if val_ml[code] < val_avg[code] else "avg4"
        pv = v[best_of[code]].clip(lower=1)
        rel.append(((v["y"] - v[best_of[code]]) / pv).to_numpy())
    # 2) one shared range for all products, from the errors relative to the prediction.
    #    Pooling gives many more errors than one product alone, and the outer quantiles
    #    (lower / higher) make the range a little wider, because ranges built from few
    #    errors are usually too narrow.
    rel = np.concatenate(rel)
    r_low = float(np.quantile(rel, RANGE_LOW_Q, method="lower"))
    r_high = float(np.quantile(rel, RANGE_HIGH_Q, method="higher"))

    rows = []
    for code in history.columns:
        t, s = te[te["code"] == code], history[code]
        best = best_of[code]
        expected = float(final.predict(_next_row(s, next_week, yearly))[0]) if best == "ml" else float(s.tail(4).mean())
        # catch-up for sudden changes: if the last weeks were under- or over-predicted, move the forecast part of the way
        recent = t.sort_index()
        miss = float((recent["y"] - recent[best]).iloc[-RECENT_WEEKS:].mean())
        adjust = recent_k * miss
        expected = max(0.0, expected + adjust)
        base = max(expected, 1.0)
        low = max(0.0, expected + base * r_low)
        high = max(expected, expected + base * r_high)
        pred = t[best]
        p = pred.clip(lower=1)
        in_range = (t["y"] >= (pred + p * r_low).clip(lower=0)) & (t["y"] <= np.maximum(pred, pred + p * r_high))
        rows.append({
            "code": code,
            "method": MODEL_NAME if best == "ml" else "Average",
            "low": int(round(low)),
            "expected": int(round(expected)),
            "high": int(round(high)),
            "test_MAE": int(round((t["y"] - t[best]).abs().mean())),
            "range_hit_%": int(round(100 * in_range.mean())),
            "recent_adjust": int(round(adjust)),
            "val_MAE_average": round(float(val_avg[code]), 1),
            "val_MAE_model": round(float(val_ml[code]), 1),
        })
    return pd.DataFrame(rows), va, te


def walk_forward(history: pd.DataFrame, n_weeks: int = TEST_WEEKS, yearly=None) -> pd.DataFrame:
    """Honest back-test: for each recent week, train only on earlier weeks and predict it."""
    validate_history(history)
    yearly = uses_yearly(history) if yearly is None else yearly
    feats = feature_names(yearly)
    ft = feature_table(history, yearly)
    out = []
    for week in history.index[-n_weeks:]:
        model = _fit(ft[ft.index < week], feats)
        row = ft[ft.index == week].copy()
        row["ml"] = model.predict(row[feats])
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


def _per_product(value, code, default):
    """A setting can be one number for everyone or a dict {code: number}."""
    if isinstance(value, dict):
        return value.get(code, default)
    return value


def cost_table(te: pd.DataFrame, fc: pd.DataFrame, lost_profit=LOST_PROFIT, extra_cost=EXTRA_COST) -> pd.DataFrame:
    rows = []
    for _, r in fc.iterrows():
        t = te[te["code"] == r["code"]]
        pick = "ml" if r["method"] != "Average" else "avg4"
        lp = _per_product(lost_profit, r["code"], LOST_PROFIT)
        ec = _per_product(extra_cost, r["code"], EXTRA_COST)
        rows.append({"code": r["code"], "cost_average": round(cost(t["y"], t["avg4"], lp, ec)),
                     "cost_our_choice": round(cost(t["y"], t[pick], lp, ec))})
    return pd.DataFrame(rows)


def reorder_table(fc, stock, lead=1, change_pct=0, lost_profit=LOST_PROFIT, events=None):
    """Order quantity, stock-out alert and money at risk.

    `stock` maps code -> units. `lead` (delivery weeks) and `lost_profit` can be one number or a
    {code: number} dict, so every product can use its real delivery time and profit.
    `events` is an optional {code: percent} for planned offers or events (+30 = 30% more demand).
    """
    d = fc.copy()
    d["stock"] = d["code"].map(stock).fillna(0)
    d["lead"] = d["code"].map(lambda c: _per_product(lead, c, 1)).astype(int)
    d["change_%"] = change_pct + d["code"].map(lambda c: (events or {}).get(c, 0))
    factor = 1 + d["change_%"] / 100
    for col in ["low", "expected", "high"]:
        d[col] = (d[col] * factor).round()
    weeks = d["lead"] + 1
    safety = (d["high"] - d["expected"]) * np.sqrt(weeks)
    d["order_qty"] = (d["expected"] * weeks + safety - d["stock"]).clip(lower=0).round()
    d["alert"] = np.select([d["stock"] < d["expected"] * d["lead"], d["stock"] < d["high"] * d["lead"]],
                           [ALERT_HIGH, ALERT_MEDIUM], default=ALERT_OK)
    lp = d["code"].map(lambda c: _per_product(lost_profit, c, LOST_PROFIT))
    d["money_at_risk"] = (d["expected"] * weeks - d["stock"]).clip(lower=0) * lp
    return d


def drift_report(fc: pd.DataFrame, te: pd.DataFrame, ratio: float = 1.5, recent: int = 4) -> pd.DataFrame:
    """Is the model getting worse? Compares the error of the last `recent` weeks with the earlier test weeks.

    A product is flagged when its recent error is `ratio` times larger. That usually means buying
    habits changed (a new trend, an offer, an event) and the data should be refreshed and checked.
    """
    rows = []
    for _, r in fc.iterrows():
        t = te[te["code"] == r["code"]].sort_index()
        pick = "ml" if r["method"] != "Average" else "avg4"
        err = (t["y"] - t[pick]).abs()
        old, new = err.iloc[:-recent].mean(), err.iloc[-recent:].mean()
        flag = bool(new > ratio * max(old, 1.0))
        rows.append({"code": r["code"], "earlier_MAE": round(float(old), 1), "recent_MAE": round(float(new), 1),
                     "status": "⚠️ Check: errors rising" if flag else "✅ Stable"})
    return pd.DataFrame(rows)


def spike_weeks(history: pd.DataFrame, z: float = 3.0) -> pd.DataFrame:
    """Weeks where a product sold far more (or less) than usual: possible offers, events or data mistakes."""
    out = []
    for code in history.columns:
        s = history[code]
        sd = s.std()
        if not sd or np.isnan(sd):
            continue
        score = (s - s.median()) / sd
        for week, zz in score[score.abs() >= z].items():
            out.append({"code": code, "week": week, "units": float(s[week]), "z_score": round(float(zz), 1)})
    return pd.DataFrame(out, columns=["code", "week", "units", "z_score"])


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


def parse_history_upload(df, known_codes) -> pd.DataFrame:
    """Load a history file that was saved earlier from the app (week-ending date, then one column per product)."""
    known = [str(c) for c in known_codes]
    if df.shape[1] < 2:
        raise ValueError("The file needs a date column and one column per product.")
    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    if dates.isna().any():
        raise ValueError("The first column must hold week-ending dates (YYYY-MM-DD).")
    x = df.iloc[:, 1:].copy()
    x.columns = [str(c).strip() for c in x.columns]
    missing = [c for c in known if c not in x.columns]
    if missing:
        raise ValueError(f"Missing product columns: {missing}.")
    x = x[known].apply(pd.to_numeric, errors="coerce")
    x.index = pd.DatetimeIndex(dates)
    validate_history(x)
    return x


def prepare_retail_ii(sheets: list) -> pd.DataFrame:
    """UCI Online Retail II has one sheet per year and the sheets overlap in December 2010.

    Renames the columns to match Online Retail and keeps each overlapping bill only once.
    """
    out = None
    for sheet in sheets:
        sheet = sheet.rename(columns={"Invoice": "InvoiceNo", "Price": "UnitPrice", "Customer ID": "CustomerID"})
        if out is None:
            out = sheet
        else:
            newer = sheet[pd.to_datetime(sheet["InvoiceDate"]) > pd.to_datetime(out["InvoiceDate"]).max()]
            out = pd.concat([out, newer], ignore_index=True)
    return out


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


def parse_product_settings(df, known_codes):
    """Optional per-product real numbers: code, stock, lead_weeks, unit_profit, unsold_cost (all but code optional).

    Returns ({code: {...numbers given...}}, messages).
    """
    x = _lower_columns(df)
    if "code" not in x.columns:
        raise ValueError("Missing column: code.")
    cols = [c for c in ["stock", "lead_weeks", "unit_profit", "unsold_cost"] if c in x.columns]
    if not cols:
        raise ValueError("Add at least one of: stock, lead_weeks, unit_profit, unsold_cost.")
    x["code"] = x["code"].astype(str).str.strip()
    for c in cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
        if x[c].isna().any():
            raise ValueError(f"Some {c} values are not numbers.")
        if (x[c] < 0).any():
            raise ValueError(f"{c} cannot be negative.")
    if "lead_weeks" in cols and ((x["lead_weeks"] < 1) | (x["lead_weeks"] > 12)).any():
        raise ValueError("lead_weeks must be between 1 and 12.")
    known = [str(c) for c in known_codes]
    msgs = []
    unknown = sorted(set(x["code"]) - set(known))
    if unknown:
        msgs.append(f"Ignored unknown product codes: {unknown}.")
    x = x[x["code"].isin(known)]
    if x.empty:
        raise ValueError("No known product codes in the file.")
    out = {}
    for _, row in x.iterrows():
        out[row["code"]] = {c: (int(round(row[c])) if c in ("stock", "lead_weeks") else float(row[c])) for c in cols}
    return out, msgs


def map_billing_columns(df, date_col, code_col, qty_col):
    """Rename the columns of any billing/POS export to date, code, quantity (what the app expects)."""
    for label, col in (("date", date_col), ("code", code_col), ("quantity", qty_col)):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' (for {label}) is not in the file. Columns found: {list(df.columns)}.")
    if len({date_col, code_col, qty_col}) < 3:
        raise ValueError("Pick three different columns for date, product code and quantity.")
    return df[[date_col, code_col, qty_col]].rename(columns={date_col: "date", code_col: "code", qty_col: "quantity"})


def guess_billing_columns(df):
    """Best guess of (date, code, quantity) column names in a billing export, or None where unsure."""
    def find(words):
        for col in df.columns:
            if any(w in str(col).lower() for w in words):
                return col
        return None
    return find(["date", "time", "day"]), find(["code", "sku", "item", "product", "stock", "id"]), find(["qty", "quantity", "units", "count", "sold"])


def to_csv_link(url: str) -> str:
    """Turn a Google Sheets share link into its CSV download link; other links are returned unchanged."""
    import re
    url = url.strip()
    m = re.match(r"https://docs\.google\.com/spreadsheets/d/([\w-]+)", url)
    if m:
        gid = re.search(r"[#&?]gid=(\d+)", url)
        link = f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv"
        return link + (f"&gid={gid.group(1)}" if gid else "")
    return url


def fetch_csv(url: str, opener=None, max_bytes: int = 20_000_000) -> pd.DataFrame:
    """Download a CSV from a link (for example a Google Sheet that the shop updates from its billing)."""
    import io
    import urllib.request
    link = to_csv_link(url)
    if not link.lower().startswith("https://"):
        raise ValueError("The link must start with https://")
    try:
        with (opener or urllib.request.urlopen)(link, timeout=20) as resp:
            raw = resp.read(max_bytes + 1)
    except Exception as err:  # network problems, private sheet, bad link
        raise ValueError(f"Could not download the link ({err}). Is the sheet shared as 'anyone with the link can view'?")
    if len(raw) > max_bytes:
        raise ValueError("The file is too large (over 20 MB).")
    try:
        return pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise ValueError("The link did not return a CSV table.")


def _sqlite_connect(data: bytes):
    import os, sqlite3, tempfile
    fd, path = tempfile.mkstemp(suffix=".db")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    if not data.startswith(b"SQLite format 3"):
        os.remove(path)
        raise ValueError("This is not a SQLite database file.")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True), path


def list_sqlite_tables(data: bytes) -> list:
    """Tables inside a SQLite database file (many small billing and POS tools store their bills this way)."""
    import os
    con, path = _sqlite_connect(data)
    try:
        return [r[0] for r in con.execute("select name from sqlite_master where type='table' order by name")]
    finally:
        con.close(); os.remove(path)


def read_sqlite_table(data: bytes, table: str) -> pd.DataFrame:
    """Read one table of a SQLite database file into a DataFrame (read-only)."""
    import os
    if table not in list_sqlite_tables(data):
        raise ValueError(f"Table '{table}' was not found in the database.")
    con, path = _sqlite_connect(data)
    try:
        return pd.read_sql_query('select * from "' + table.replace('"', '') + '"', con)
    finally:
        con.close(); os.remove(path)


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
    if "range_hit_%" in fc:
        add("Range hit rate is a percentage", fc["range_hit_%"].between(0, 100).all())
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
