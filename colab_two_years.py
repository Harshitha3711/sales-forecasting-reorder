# ONE Colab cell: builds a 2-year history.csv + forecast.csv from UCI Online Retail II.
# Before running: upload the NEW forecasting.py to your GitHub repo (it must be the new one).
import io, os, urllib.request, zipfile
import pandas as pd

REPO = "Harshitha3711/sales-forecasting-reorder"
urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{REPO}/main/forecasting.py", "forecasting.py")
import forecasting as fx

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
print("Downloading (about 45 MB)...")
urllib.request.urlretrieve(URL, "retail2.zip")
with zipfile.ZipFile("retail2.zip") as z:
    z.extractall("retail2")
xlsx = [os.path.join("retail2", f) for f in os.listdir("retail2") if f.endswith(".xlsx")][0]

print("Reading the Excel file (this takes 3 to 6 minutes, please wait)...")
sheets = list(pd.read_excel(xlsx, sheet_name=None).values())
raw = fx.prepare_retail_ii(sheets)
history = fx.build_history_from_transactions(raw)
print("Weeks:", len(history), "| products:", list(history.columns))
print("Yearly feature will be used:", fx.uses_yearly(history))

history.to_csv("history.csv")
raw["StockCode"] = raw["StockCode"].astype(str)
names = (raw.dropna(subset=["Description"]).groupby("StockCode")["Description"]
         .agg(lambda s: s.mode().iat[0]))
forecast = pd.DataFrame({"code": history.columns, "product": [names.get(c, str(c)) for c in history.columns]})
fc, _, _ = fx.forecast_next_week(history)
print(fc[["code", "method", "low", "expected", "high", "test_MAE", "range_hit_%"]])
forecast.to_csv("forecast.csv", index=False)

from google.colab import files
files.download("history.csv"); files.download("forecast.csv")
