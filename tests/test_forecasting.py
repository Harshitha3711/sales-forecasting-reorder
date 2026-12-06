import os

import numpy as np
import pandas as pd
import pytest

import forecasting as f
from conftest import CODES, make_history


# ---------------------------------------------------------------- data cleaning
def test_clean_removes_returns_free_items_and_non_products(transactions):
    clean = f.clean_transactions(transactions)
    assert (clean["Quantity"] > 0).all()
    assert (clean["UnitPrice"] > 0).all()
    assert not clean["StockCode"].isin(["POST", "DOT", "M"]).any()
    assert "85123A" in set(clean["StockCode"])


def test_clean_needs_required_columns():
    with pytest.raises(ValueError):
        f.clean_transactions(pd.DataFrame({"Quantity": [1]}))


def test_weekly_totals_sum_and_fill_empty_weeks():
    df = pd.DataFrame({"InvoiceDate": pd.to_datetime(["2011-01-03", "2011-01-04", "2011-01-24"]),
                       "StockCode": ["11111", "11111", "11111"], "Quantity": [5, 7, 3]})
    wk = f.weekly_totals(df)
    assert wk.loc["2011-01-09", "11111"] == 12
    assert wk.loc["2011-01-16", "11111"] == 0      # no sales this week
    assert wk.loc["2011-01-30", "11111"] == 3
    assert len(wk) == 4
    assert all(d.dayofweek == 6 for d in wk.index)  # weeks end on Sunday


def test_build_history_shape_and_values(transactions):
    h = f.build_history_from_transactions(transactions)
    assert 1 <= h.shape[1] <= 5
    assert (h >= 0).all().all()
    assert not h.isna().any().any()
    f.validate_history(h)


# ---------------------------------------------------------------- validation
def test_validate_accepts_good_history(history):
    f.validate_history(history)


def test_validate_rejects_short_history(history):
    with pytest.raises(ValueError, match="at least"):
        f.validate_history(history.iloc[:20])


def test_validate_rejects_negative_nan_and_gaps(history):
    bad = history.copy(); bad.iloc[3, 0] = -1
    with pytest.raises(ValueError, match="negative"):
        f.validate_history(bad)
    bad = history.copy(); bad.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        f.validate_history(bad)
    with pytest.raises(ValueError, match="consecutive"):
        f.validate_history(history.drop(history.index[10]))


def test_validate_rejects_non_date_index(history):
    with pytest.raises(ValueError):
        f.validate_history(history.reset_index(drop=True))


# ---------------------------------------------------------------- features
def test_features_are_built_from_earlier_weeks(history):
    s = history[CODES[0]]
    ft = f.feature_frame(s)
    week = ft.index[10]
    pos = s.index.get_loc(week)
    assert ft.loc[week, "lag1"] == s.iloc[pos - 1]
    assert ft.loc[week, "lag2"] == s.iloc[pos - 2]
    assert ft.loc[week, "lag4"] == s.iloc[pos - 4]
    assert ft.loc[week, "avg4"] == pytest.approx(s.iloc[pos - 4:pos].mean())
    assert not ft.isna().any().any()


def test_features_do_not_leak_the_answer(history):
    s = history[CODES[0]]
    changed = s.copy(); changed.iloc[-1] = 99999
    a, b = f.feature_frame(s), f.feature_frame(changed)
    assert a.loc[a.index[-1], f.FEATURES].equals(b.loc[b.index[-1], f.FEATURES])


# ---------------------------------------------------------------- forecasting
def test_forecast_structure_and_ranges(history):
    fc, va, te = f.forecast_next_week(history)
    assert list(fc["code"]) == CODES
    assert (fc["low"] <= fc["expected"]).all() and (fc["expected"] <= fc["high"]).all()
    assert (fc[["low", "expected", "high"]] >= 0).all().all()
    assert set(fc["method"]) <= {f.MODEL_NAME, "Average"}
    assert fc["test_MAE"].notna().all()
    assert len(te) == f.TEST_WEEKS * len(CODES)
    assert len(va) == f.VAL_WEEKS * len(CODES)


def test_forecast_is_repeatable(history):
    a = f.forecast_next_week(history)[0]
    b = f.forecast_next_week(history)[0]
    pd.testing.assert_frame_equal(a, b)


def test_test_predictions_never_see_test_answers(history):
    """Changing the last real week must not change any test-week prediction."""
    _, _, te = f.forecast_next_week(history)
    altered = history.copy(); altered.iloc[-1] = altered.iloc[-1] * 10
    _, _, te2 = f.forecast_next_week(altered)
    np.testing.assert_allclose(te["ml"].to_numpy(), te2["ml"].to_numpy())


def test_next_week_forecast_reacts_to_new_data(history):
    fc1 = f.forecast_next_week(history)[0]
    altered = history.copy(); altered.iloc[-4:] = altered.iloc[-4:] * 5
    fc2 = f.forecast_next_week(altered)[0]
    assert (fc2["expected"] > fc1["expected"]).any()


def test_walk_forward_shape_and_no_peeking(history):
    wf = f.walk_forward(history)
    assert len(wf) == f.TEST_WEEKS * len(CODES)
    week = history.index[-5]
    altered = history.copy(); altered.loc[altered.index >= week] = 123456.0
    wf2 = f.walk_forward(altered)
    a = wf[wf["week"] == week].sort_values("code")["ml"].to_numpy()
    b = wf2[wf2["week"] == week].sort_values("code")["ml"].to_numpy()
    np.testing.assert_allclose(a, b)


def test_walk_forward_summary_matches_manual_mae(history):
    wf = f.walk_forward(history)
    s = f.walk_forward_summary(wf)
    code = CODES[0]
    w = wf[wf["code"] == code]
    assert s.loc[s["code"] == code, "MAE_average"].iloc[0] == pytest.approx((w["actual"] - w["avg4"]).abs().mean(), abs=0.06)
    assert set(s["better"]) <= {f.MODEL_NAME, "Average"}


def test_cost_known_values():
    # short by 10 units -> 10*2.0; extra 4 units -> 4*0.5
    assert f.cost([100, 100], [90, 104]) == pytest.approx(22.0)
    assert f.cost([5], [5]) == 0


def test_cost_table_has_one_row_per_product(history):
    fc, _, te = f.forecast_next_week(history)
    ct = f.cost_table(te, fc)
    assert list(ct["code"]) == CODES
    assert (ct[["cost_average", "cost_our_choice"]] >= 0).all().all()


# ---------------------------------------------------------------- reorder logic
def _fc(expected=100, low=50, high=150):
    return pd.DataFrame({"code": ["A"], "low": [low], "expected": [expected], "high": [high]})


def test_reorder_known_example_ok():
    r = f.reorder_table(_fc(), {"A": 200}, lead=1).iloc[0]
    assert r["order_qty"] == 71                      # 100*2 + 50*sqrt(2) - 200
    assert r["alert"] == f.ALERT_OK
    assert r["money_at_risk"] == 0


def test_reorder_alert_levels():
    assert f.reorder_table(_fc(), {"A": 120}, lead=1).iloc[0]["alert"] == f.ALERT_MEDIUM
    r = f.reorder_table(_fc(), {"A": 50}, lead=1).iloc[0]
    assert r["alert"] == f.ALERT_HIGH
    assert r["money_at_risk"] == 300                  # (100*2 - 50) * 2.0


def test_reorder_what_if_demand_change():
    r = f.reorder_table(_fc(), {"A": 0}, lead=1, change_pct=30).iloc[0]
    assert (r["low"], r["expected"], r["high"]) == (65, 130, 195)


def test_reorder_rules_hold_on_many_cases(history):
    fc = f.forecast_next_week(history)[0]
    base = f.reorder_table(fc, {c: 500 for c in CODES}, lead=1)
    assert (base["order_qty"] >= 0).all()
    more_stock = f.reorder_table(fc, {c: 900 for c in CODES}, lead=1)
    assert (more_stock["order_qty"] <= base["order_qty"]).all()
    slower = f.reorder_table(fc, {c: 500 for c in CODES}, lead=3)
    assert (slower["order_qty"] >= base["order_qty"]).all()
    busier = f.reorder_table(fc, {c: 500 for c in CODES}, lead=1, change_pct=50)
    assert (busier["order_qty"] >= base["order_qty"]).all()


def test_reorder_unknown_stock_counts_as_zero():
    r = f.reorder_table(_fc(), {}, lead=1).iloc[0]
    assert r["stock"] == 0 and r["alert"] == f.ALERT_HIGH


# ---------------------------------------------------------------- simulation
def test_simulation_rules():
    sim = f.simulate_stock(50, 100, 150, 500, lead=1)
    assert len(sim) == 12
    assert (sim["Stock left"] >= 0).all()
    assert (sim["Lost sales"] >= 0).all()
    assert (sim["Lost sales"] <= sim["Demand"] + 1).all()
    pd.testing.assert_frame_equal(sim, f.simulate_stock(50, 100, 150, 500, lead=1))  # same seed


def test_simulation_no_lost_sales_with_huge_stock():
    sim = f.simulate_stock(50, 100, 150, 10**7, lead=1)
    assert sim["Lost sales"].sum() == 0


def test_simulation_handles_unsorted_inputs():
    assert len(f.simulate_stock(150, 100, 50, 100)) == 12


# ---------------------------------------------------------------- uploads
def test_sales_upload_happy_path(history):
    up = f.sample_sales_upload(history, weeks=2)
    weekly, msgs = f.parse_sales_upload(up, CODES)
    assert len(weekly) == 2
    assert list(weekly.columns) == CODES
    assert (weekly > 0).all().all()
    assert weekly.index[0] == history.index[-1] + pd.Timedelta(weeks=1)


def test_sales_upload_headers_are_case_insensitive(history):
    up = f.sample_sales_upload(history).rename(columns={"date": "Date", "code": " CODE ", "quantity": "Quantity"})
    weekly, _ = f.parse_sales_upload(up, CODES)
    assert len(weekly) == 2


def test_sales_upload_ignores_bad_rows_and_says_so(history):
    up = f.sample_sales_upload(history)
    extra = pd.DataFrame({"date": ["not a date", up["date"].iloc[0], up["date"].iloc[0]],
                          "code": [CODES[0], "99999", CODES[0]], "quantity": [5, 5, -3]})
    weekly, msgs = f.parse_sales_upload(pd.concat([up, extra]), CODES)
    text = " ".join(msgs)
    assert "unreadable" in text and "unknown" in text and "negative" in text
    assert len(weekly) == 2


def test_sales_upload_drops_incomplete_last_week(history):
    up = f.sample_sales_upload(history, weeks=2)
    up = up[pd.to_datetime(up["date"]) <= history.index[-1] + pd.Timedelta(days=10)]
    weekly, msgs = f.parse_sales_upload(up, CODES, drop_last_week=True)
    assert len(weekly) == 1 and any("incomplete" in m for m in msgs)
    weekly, _ = f.parse_sales_upload(up, CODES, drop_last_week=False)
    assert len(weekly) == 2


def test_sales_upload_errors():
    with pytest.raises(ValueError, match="Missing columns"):
        f.parse_sales_upload(pd.DataFrame({"a": [1]}), CODES)
    with pytest.raises(ValueError, match="No usable rows"):
        f.parse_sales_upload(pd.DataFrame({"date": ["2011-01-01"], "code": ["00000"], "quantity": [3]}), CODES)


def test_merge_adds_new_weeks_and_keeps_old(history):
    weekly, _ = f.parse_sales_upload(f.sample_sales_upload(history, weeks=2), CODES)
    merged, msg = f.merge_history(history, weekly)
    assert len(merged) == len(history) + 2
    pd.testing.assert_frame_equal(merged.iloc[:len(history)], history)
    assert "Added 2" in msg
    f.validate_history(merged)


def test_merge_replaces_overlapping_weeks(history):
    new = history.iloc[[-1]] * 0 + 7
    merged, msg = f.merge_history(history, new)
    assert len(merged) == len(history)
    assert (merged.iloc[-1] == 7).all() and "replaced 1" in msg


def test_merge_refuses_gaps(history):
    new = history.iloc[[-1]].copy()
    new.index = new.index + pd.Timedelta(weeks=3)
    with pytest.raises(ValueError, match="gap"):
        f.merge_history(history, new)


def test_updated_history_changes_the_forecast(history):
    before = f.forecast_next_week(history)[0]
    weekly, _ = f.parse_sales_upload(f.sample_sales_upload(history, weeks=2), CODES)
    merged, _ = f.merge_history(history, weekly)
    after = f.forecast_next_week(merged)[0]
    assert len(merged) == len(history) + 2
    assert not before["expected"].equals(after["expected"])


def test_stock_upload():
    stock, msgs = f.parse_stock_upload(pd.DataFrame({"Code": ["85099B", "21212", "00000"], "Stock": [10, 20.4, 5]}), CODES)
    assert stock == {"85099B": 10, "21212": 20}
    assert msgs
    with pytest.raises(ValueError, match="negative"):
        f.parse_stock_upload(pd.DataFrame({"code": ["85099B"], "stock": [-1]}), CODES)
    with pytest.raises(ValueError, match="numbers"):
        f.parse_stock_upload(pd.DataFrame({"code": ["85099B"], "stock": ["many"]}), CODES)
    with pytest.raises(ValueError, match="Missing columns"):
        f.parse_stock_upload(pd.DataFrame({"code": ["85099B"]}), CODES)


# ---------------------------------------------------------------- built-in checks
def test_self_checks_all_pass(history):
    fc = f.forecast_next_week(history)[0]
    results = f.self_checks(history, fc)
    failed = [r for r in results if not r["passed"]]
    assert not failed, failed


def test_data_quality_table(history):
    q = f.data_quality(history)
    assert list(q["code"]) == CODES and (q["weeks"] == len(history)).all()


# ---------------------------------------------------------------- the real project data
REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "history.csv")


@pytest.mark.skipif(not os.path.exists(REAL), reason="history.csv is not in the project folder")
def test_real_history_runs_end_to_end():
    h = f.load_history(REAL)
    f.validate_history(h)
    fc, _, te = f.forecast_next_week(h)
    assert (fc["low"] <= fc["expected"]).all() and (fc["expected"] <= fc["high"]).all()
    assert all(r["passed"] for r in f.self_checks(h, fc))
    assert len(f.walk_forward(h)) == f.TEST_WEEKS * h.shape[1]
