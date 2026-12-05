import streamlit as st
import pandas as pd
import numpy as np

history = pd.read_csv("history.csv", index_col=0, parse_dates=True)
forecast = pd.read_csv("forecast.csv", dtype={"code": str})
money = pd.read_csv("money.csv")

st.title("Demand Forecasting and Smart Reorder System")
st.caption("Stock, delivery time and costs are assumed values.")

product = st.sidebar.selectbox("Product", forecast["product"])
r = forecast[forecast["product"] == product].iloc[0]
stock = st.sidebar.number_input("Current stock", 0, 10000, 1000)
lead = st.sidebar.slider("Delivery time (weeks)", 1, 4, 1)
change = st.sidebar.slider("What-if demand change (%)", -50, 100, 0)

expected = r["expected"] * (1 + change / 100)
low = r["low"] * (1 + change / 100)
high = r["high"] * (1 + change / 100)
weeks = lead + 1
order = max(0, round(expected * weeks + (high - expected) * np.sqrt(weeks) - stock))

t1, t2, t3, t4 = st.tabs(["Forecast", "Reorder", "Cost", "Priority"])

with t1:
    st.write("Method chosen:", r["method"])
    a, b, c = st.columns(3)
    a.metric("Low", round(low))
    b.metric("Expected", round(expected))
    c.metric("High", round(high))
    st.line_chart(history[r["code"]])

with t2:
    st.metric("Order quantity", order)
    if stock < expected * lead:
        st.error("HIGH: may run out before delivery")
    elif stock < high * lead:
        st.warning("MEDIUM: risk if demand is high")
    else:
        st.success("OK")

with t3:
    st.write("Estimated cost over 8 test weeks (lower is better)")
    st.dataframe(money)

with t4:
    st.write("Enter stock for each product")
    table = forecast[["product", "expected"]].copy()
    table["stock"] = 1000
    table = st.data_editor(table, disabled=["product", "expected"])
    short = (table["expected"] * 2 - table["stock"]).clip(lower=0)
    table["money_at_risk"] = short * 2.0
    st.dataframe(table.sort_values("money_at_risk", ascending=False))
