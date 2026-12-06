# Demand Forecasting and Smart Reorder Recommendation System

A Streamlit dashboard that forecasts next week's demand for best-selling products and turns the
forecast into stock decisions: how much to order, which product is at risk of running out, and what
to order first.

**Data:** UCI Online Retail (about one year of bills from a UK online retailer). Five regular
best-sellers are used. Stock levels, delivery time and costs are **assumed values**, not data.

## What it does

| Page | Purpose |
|---|---|
| Overview | Summary cards, animated data-flow diagram, stock health |
| Forecast | Sales line draws itself, then the forecast with a low-to-high range |
| Reorder Plan | Order quantity, stock-out alert, priority list, downloadable plan |
| Sales Insights | Trends, monthly race, busy-month heatmap |
| Compare | Two products side by side |
| Simulator | Week-by-week stock with random demand (a simulation, not a forecast) |
| Update Data | Upload new sales and current stock; forecast updates immediately |
| Replay | "Pretend it is an earlier week", forecast, then compare with what happened |
| Testing | Live self-checks, data quality, walk-forward back-test |
| Model Results | Cost comparison and method chosen per product |

## How the forecast works

1. Bills are cleaned (no returns, free items, postage or fees) and added up week by week.
2. A simple 4-week average is compared with a gradient-boosting model (XGBoost) using last week,
   2 and 4 weeks ago, the 4-week average and the month. Every feature uses earlier weeks only.
3. The last 8 weeks are kept for testing. The method is chosen on the 8 weeks before them.
4. The low-to-high range comes from the past errors of the chosen method (rough, from few errors).
5. Reorder = expected demand over (delivery time + 1 week) + safety stock - current stock.

## Files

- `app.py` the Streamlit dashboard
- `forecasting.py` all the logic (cleaning, features, models, reorder rules, uploads, checks)
- `animations.py` smooth, self-playing, looping charts (no buttons)
- `history.csv`, `forecast.csv` the data the app starts from
- `tests/` automated tests (see `TESTING.md`)
- `.github/workflows/tests.yml` runs the tests on every push to GitHub

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

## Test it

```
pip install -r requirements-dev.txt
pytest
```

## Limitations

- One year of data from one retailer: yearly seasonality cannot be learned.
- Stock, delivery time and costs are assumed.
- The forecast range is a rough estimate.
- Uploaded data lasts for the browser session only (there is no database).
- It is not connected to a shop's billing system. Updating works by uploading CSV files.
