import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import forecasting as fx

st.set_page_config(page_title="Smart Reorder", page_icon="📦", layout="wide")

CSS = """<style>
.block-container{padding-top:2.5rem;padding-bottom:1rem}
[data-testid="stMetric"]{background:#131c2e;border:1px solid #24324d;border-radius:12px;padding:10px 14px}
.flow{display:flex;align-items:center;flex-wrap:wrap;gap:6px;margin:8px 0}
.node{background:#131c2e;border:1px solid #22d3ee;border-radius:10px;padding:12px;text-align:center;flex:1;min-width:110px;animation:glow 5s infinite}
.link{width:34px;height:4px;background:repeating-linear-gradient(90deg,#22d3ee 0 8px,transparent 8px 14px);animation:move .6s linear infinite}
@keyframes move{to{background-position:14px 0}}
@keyframes glow{0%,100%{box-shadow:none}10%{box-shadow:0 0 18px #22d3ee}25%{box-shadow:none}}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ data and state
@st.cache_data
def load_base():
    h = fx.load_history("history.csv")
    table = pd.read_csv("forecast.csv", dtype={"code": str})
    return h, dict(zip(table["code"], table["product"]))


@st.cache_data(show_spinner="Training models...")
def run_forecast(history):
    return fx.forecast_next_week(history)


@st.cache_data(show_spinner="Running the back-test...")
def run_walk_forward(history):
    return fx.walk_forward(history)


base_history, names = load_base()
codes = list(base_history.columns)
if "history" not in st.session_state:
    st.session_state["history"] = base_history
    st.session_state["updates"] = []
history = st.session_state["history"]

fc, va, te = run_forecast(history)
fc["product"] = fc["code"].map(names)

st.sidebar.title("📦 Smart Reorder")
page = st.sidebar.radio("Menu", ["🏠 Overview", "📈 Forecast", "🚚 Reorder Plan", "📊 Sales Insights",
                                 "⚖️ Compare", "🎬 Simulator", "🔄 Update Data", "⏱️ Replay",
                                 "🧪 Testing", "💰 Model Results"])
st.sidebar.caption(f"Data up to week ending {history.index[-1]:%d %b %Y} ({len(history)} weeks)")
st.sidebar.divider()
st.sidebar.subheader("What-if settings")
lead = st.sidebar.slider("Delivery time (weeks)", 1, 4, 1)
change = st.sidebar.slider("Demand change (%)", -50, 100, 0)

st.session_state.setdefault("stock_base", {c: 1000 for c in codes})
st.session_state.setdefault("stock_ver", 0)
with st.sidebar.expander("Current stock (assumed or uploaded)"):
    stocks = {c: st.number_input(names[c], 0, 1000000, int(st.session_state["stock_base"].get(c, 1000)),
                                 key=f"stock_{c}_{st.session_state['stock_ver']}") for c in codes}

d = fx.reorder_table(fc, stocks, lead=lead, change_pct=change)
d["product"] = d["code"].map(names)
weeks = lead + 1
plan = d.sort_values(["money_at_risk", "order_qty"], ascending=False)


# ------------------------------------------------------------------ charts
def chart(fig, height=360, top=70):
    title = fig.layout.title.text
    if title:
        st.markdown(f"**{title}**")
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      title_text=None, margin=dict(l=10, r=10, t=top, b=10),
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", title_text=""))
    fig.update_xaxes(automargin=True, title_text="")
    st.plotly_chart(fig, use_container_width=True)


PLAY = [dict(type="buttons", showactive=False, x=0.0, xanchor="left", y=1.2, yanchor="bottom", buttons=[
    dict(label="▶ Play", method="animate",
         args=[None, dict(frame=dict(duration=150, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
    dict(label="⏸ Pause", method="animate",
         args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])]


def animated_lines(df, title, height=420, end_point=None):
    cols, n = list(df.columns), len(df)
    fig = go.Figure()
    for c in cols:
        fig.add_scatter(x=df.index[:2], y=df[c].iloc[:2], mode="lines+markers", name=str(c))
    if end_point:
        fig.add_scatter(x=[], y=[], mode="markers", name="Forecast with range",
                        marker=dict(size=14, color="#f59e0b"))
    frames = []
    for k in range(2, n + (3 if end_point else 1)):
        upto = min(k, n)
        data = [go.Scatter(x=df.index[:upto], y=df[c].iloc[:upto]) for c in cols]
        if end_point:
            if k > n:
                x, mid, lo, hi = end_point
                data.append(go.Scatter(x=[x], y=[mid], error_y=dict(
                    type="data", symmetric=False, array=[hi - mid], arrayminus=[mid - lo])))
            else:
                data.append(go.Scatter(x=[], y=[]))
        frames.append(go.Frame(data=data, name=str(k)))
    fig.frames = frames
    top = float(df.max().max())
    if end_point:
        top = max(top, float(end_point[3]))
    fig.update_xaxes(range=[df.index[0], df.index[-1] + pd.Timedelta(weeks=2)])
    fig.update_yaxes(range=[0, top * 1.1])
    fig.update_layout(updatemenus=PLAY, title=title)
    chart(fig, height, top=130)


st.header(page)

# ------------------------------------------------------------------ pages
if page == "🏠 Overview":
    a, b, c, e = st.columns(4)
    a.metric("Products", len(d))
    b.metric("High risk", int((d["alert"] == fx.ALERT_HIGH).sum()))
    c.metric("Units to order", f"{d['order_qty'].sum():,.0f}")
    e.metric("Money at risk (£, assumed)", f"{d['money_at_risk'].sum():,.0f}")
    st.subheader("How data flows")
    steps = ["🧾 Sales bills", "🧹 Cleaning", "📅 Weekly totals", "🤖 Average vs ML model",
             "📈 Forecast range", "🚚 Reorder advice"]
    nodes = [f'<div class="node" style="animation-delay:{i*0.7}s">{s}</div>' for i, s in enumerate(steps)]
    st.markdown('<div class="flow">' + '<div class="link"></div>'.join(nodes) + '</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        chart(px.pie(d, names="alert", hole=0.6, title="Stock health", color="alert",
                     color_discrete_map={fx.ALERT_HIGH: "#ef4444", fx.ALERT_MEDIUM: "#f59e0b", fx.ALERT_OK: "#22c55e"}))
    with right:
        chart(px.bar(d, x="expected", y="product", orientation="h", title="Expected demand next week"))

elif page == "📈 Forecast":
    name = st.selectbox("Product", d["product"])
    r = d[d["product"] == name].iloc[0]
    a, b, c, e = st.columns(4)
    a.metric("Low", f"{r['low']:,.0f}")
    b.metric("Expected", f"{r['expected']:,.0f}")
    c.metric("High", f"{r['high']:,.0f}")
    e.metric("Method", r["method"])
    s = history[r["code"]]
    nxt = s.index[-1] + pd.Timedelta(weeks=1)
    animated_lines(s.to_frame("Actual sales"), "Press Play: sales draw week by week, then the forecast appears",
                   420, end_point=(nxt, r["expected"], r["low"], r["high"]))
    chart(go.Figure(go.Indicator(mode="gauge+number", value=float(r["stock"]),
          title={"text": "Stock compared with expected demand (white line)"},
          gauge={"axis": {"range": [0, float(max(r["high"], r["stock"], 1))]},
                 "threshold": {"value": float(r["expected"]), "line": {"color": "white", "width": 4}}})), 280)

elif page == "🚚 Reorder Plan":
    top = plan.iloc[0]
    if top["order_qty"] > 0:
        st.info(f"**Order first:** {top['product']}, {top['order_qty']:,.0f} units")
    else:
        st.success("No orders needed now.")
    show = plan[["product", "alert", "stock", "expected", "order_qty", "money_at_risk"]]
    st.dataframe(show, hide_index=True, use_container_width=True)
    chart(px.bar(plan, x="product", y=["stock", "expected", "order_qty"], barmode="group",
                 title="Stock vs demand vs order"))
    st.download_button("⬇️ Download plan", show.to_csv(index=False), "order_plan.csv")

elif page == "📊 Sales Insights":
    sales = history.rename(columns=names)
    total = sales.sum().sort_values(ascending=False)
    a, b, c = st.columns(3)
    a.metric("Total units sold", f"{total.sum():,.0f}")
    b.metric("Best seller", total.index[0])
    recent, before = sales.tail(4).sum().sum(), sales.iloc[-8:-4].sum().sum()
    c.metric("Last 4 weeks", f"{recent:,.0f}", f"{(recent / before - 1) * 100:.1f}% vs previous 4")
    animated_lines(sales, "All products: press Play to watch sales build up", 420)
    month = sales.groupby(sales.index.strftime("%Y-%m")).sum()
    long = month.rename_axis("Month").reset_index().melt(id_vars="Month", var_name="Product", value_name="Units")
    chart(px.bar(long, x="Product", y="Units", color="Product", animation_frame="Month",
                 range_y=[0, float(long["Units"].max()) * 1.1],
                 title="Monthly sales race (end months may be partial)"), 460)
    chart(px.imshow((month / month.max()).T, aspect="auto", color_continuous_scale="Teal",
                    title="Busy months (1 = that product's best month)"))

elif page == "⚖️ Compare":
    picks = st.multiselect("Choose two products", d["product"], default=list(d["product"][:2]), max_selections=2)
    if len(picks) == 2:
        both = pd.DataFrame({n: history[d[d["product"] == n].iloc[0]["code"]] for n in picks})
        for col, name in zip(st.columns(2), picks):
            r = d[d["product"] == name].iloc[0]
            s = history[r["code"]]
            with col:
                st.subheader(name)
                st.metric("Expected demand", f"{r['expected']:,.0f}")
                st.metric("Average weekly sales", f"{s.mean():,.0f}")
                st.metric("Ups and downs", f"{s.std() / s.mean() * 100:.0f}%")
                st.write("Alert:", r["alert"])
        animated_lines(both, "Race: both products week by week (press Play)", 420)
        cum = both.cumsum()
        race = cum.reset_index(drop=True).rename_axis("Week").reset_index().melt(
            id_vars="Week", var_name="Product", value_name="Total units")
        chart(px.bar(race, x="Product", y="Total units", color="Product", animation_frame="Week",
                     range_y=[0, float(cum.max().max()) * 1.1], title="Total units sold so far"), 420)

elif page == "🎬 Simulator":
    name = st.selectbox("Product", d["product"])
    r = d[d["product"] == name].iloc[0]
    sim = fx.simulate_stock(r["low"], r["expected"], r["high"], r["stock"], lead=lead)
    st.caption("Simulated demand, not real future sales. Press ▶ to play.")
    long = sim.melt(id_vars="Week", var_name="Item", value_name="Units")
    chart(px.bar(long, x="Item", y="Units", color="Item", animation_frame="Week",
                 range_y=[0, float(long["Units"].max()) * 1.1 + 1]), 480)
    st.dataframe(sim, hide_index=True, use_container_width=True)

elif page == "🔄 Update Data":
    st.write("Add new sales or your real stock levels. The forecast and reorder plan update straight away.")
    st.caption("Updates last for this browser session only. Reloading the page returns to the original data.")
    left, right = st.columns(2)
    with left:
        st.subheader("1. New sales")
        st.write("A CSV with columns **date, code, quantity** (date as YYYY-MM-DD). Daily rows are fine.")
        sample = fx.sample_sales_upload(history)
        st.download_button("⬇️ Practice file (made-up numbers)", sample.to_csv(index=False), "practice_sales.csv")
        drop_last = st.checkbox("Drop the last week if it is incomplete", value=True)
        sales_file = st.file_uploader("Upload sales CSV", type="csv", key="sales_file")
        if sales_file is not None and st.button("Apply sales", key="apply_sales"):
            try:
                weekly, msgs = fx.parse_sales_upload(pd.read_csv(sales_file), codes, drop_last_week=drop_last)
                merged, note = fx.merge_history(history, weekly)
                fx.validate_history(merged)
                st.session_state["history"] = merged
                st.session_state["updates"] += msgs + [note]
                st.rerun()
            except ValueError as err:
                st.error(f"Could not use this file: {err}")
    with right:
        st.subheader("2. Current stock")
        st.write("A CSV with columns **code, stock**.")
        st.download_button("⬇️ Practice file", fx.sample_stock_upload(history).to_csv(index=False), "practice_stock.csv")
        stock_file = st.file_uploader("Upload stock CSV", type="csv", key="stock_file")
        if stock_file is not None and st.button("Apply stock", key="apply_stock"):
            try:
                new_stock, msgs = fx.parse_stock_upload(pd.read_csv(stock_file), codes)
                st.session_state["stock_base"] = {**st.session_state["stock_base"], **new_stock}
                st.session_state["stock_ver"] += 1
                st.session_state["updates"] += [f"Stock updated for {len(new_stock)} product(s)."] + msgs
                st.rerun()
            except ValueError as err:
                st.error(f"Could not use this file: {err}")
    if st.session_state["updates"]:
        st.subheader("What happened")
        for line in st.session_state["updates"][-8:]:
            st.write("•", line)
    if len(history) != len(base_history) and st.button("Reset to original data"):
        st.session_state["history"] = base_history
        st.session_state["updates"] = ["Reset to the original data."]
        st.rerun()
    st.write(f"**Data now ends with the week of {history.index[-1]:%d %b %Y}.** "
             f"Next forecast is for the week ending {(history.index[-1] + pd.Timedelta(weeks=1)):%d %b %Y}.")

elif page == "⏱️ Replay":
    st.write("Pretend it is an earlier week. The app sees only the data up to that week, forecasts the next "
             "week, and then we compare with what really happened.")
    n = len(history)
    first = max(fx.MIN_WEEKS, n - 12)
    if n - 1 <= first:
        st.warning("Not enough history for a replay.")
    else:
        week_no = st.slider("Weeks the app has seen", first, n - 1, n - 1)
        seen = history.iloc[:week_no]
        f_now, _, _ = run_forecast(seen)
        actual = history.iloc[week_no]
        res = pd.DataFrame({"product": f_now["code"].map(names), "forecast": f_now["expected"].to_numpy(),
                            "low": f_now["low"].to_numpy(), "high": f_now["high"].to_numpy(),
                            "actual": [actual[c] for c in f_now["code"]]})
        res["inside range"] = np.where((res["actual"] >= res["low"]) & (res["actual"] <= res["high"]), "✅", "❌")
        res["error"] = (res["actual"] - res["forecast"]).round()
        st.write(f"The app has seen data up to **{seen.index[-1]:%d %b %Y}** and forecasts the week ending "
                 f"**{history.index[week_no]:%d %b %Y}**.")
        a, b = st.columns(2)
        a.metric("Products inside the range", f"{(res['inside range'] == '✅').sum()} of {len(res)}")
        b.metric("Average error (units)", f"{res['error'].abs().mean():,.0f}")
        st.dataframe(res, hide_index=True, use_container_width=True)
        fig = go.Figure()
        fig.add_bar(x=res["product"], y=res["forecast"], name="Forecast",
                    error_y=dict(type="data", symmetric=False, array=(res["high"] - res["forecast"]).tolist(),
                                 arrayminus=(res["forecast"] - res["low"]).tolist()))
        fig.add_bar(x=res["product"], y=res["actual"], name="Actual")
        fig.update_layout(barmode="group", title="Forecast with range vs what happened")
        chart(fig, 420)
        if st.button("▶ Replay the last weeks one by one", key="play"):
            holder = st.empty()
            for k in range(first, n):
                f_k, _, _ = run_forecast(history.iloc[:k])
                err = np.mean([abs(history.iloc[k][c] - f_k.loc[f_k["code"] == c, "expected"].iloc[0]) for c in codes])
                holder.info(f"Week ending {history.index[k]:%d %b %Y}: average error {err:,.0f} units")
                time.sleep(0.6)

elif page == "🧪 Testing":
    st.write("The project is tested at three levels. Automated tests are in the **tests** folder "
             "(run `pytest`); the checks below run on the data you are looking at right now.")
    st.subheader("1. Live self-checks")
    checks = pd.DataFrame(fx.self_checks(history, fc))
    checks["passed"] = np.where(checks["passed"], "✅ pass", "❌ FAIL")
    st.dataframe(checks, hide_index=True, use_container_width=True)
    st.subheader("2. Data quality")
    st.dataframe(fx.data_quality(history).rename(columns={"code": "product code"}), hide_index=True,
                 use_container_width=True)
    st.subheader("3. Walk-forward back-test")
    st.caption("For each of the last 8 weeks, the model is trained only on earlier weeks and predicts that week.")
    wf = run_walk_forward(history)
    summary = fx.walk_forward_summary(wf)
    summary["product"] = summary["code"].map(names)
    st.dataframe(summary[["product", "MAE_average", "MAE_model", "WAPE_average_%", "WAPE_model_%", "better"]],
                 hide_index=True, use_container_width=True)
    name = st.selectbox("Product to plot", list(names.values()))
    code = [c for c, n_ in names.items() if n_ == name][0]
    w = wf[wf["code"] == code].set_index("week")[["actual", "avg4", "ml"]]
    w.columns = ["Actual", "4-week average", fx.MODEL_NAME]
    animated_lines(w, "Back-test: actual vs predictions (press Play)", 420)
    st.caption("MAE = average error in units. WAPE = total error as % of total sales (lower is better).")

else:
    ct = fx.cost_table(te, fc)
    ct["product"] = ct["code"].map(names)
    base_c, ours = ct["cost_average"].sum(), ct["cost_our_choice"].sum()
    a, b, c = st.columns(3)
    a.metric("Average only cost", f"{base_c:,.0f}")
    b.metric("Our selection cost", f"{ours:,.0f}")
    c.metric("Saved", f"{base_c - ours:,.0f}")
    chart(px.bar(ct, x="product", y=["cost_average", "cost_our_choice"], barmode="group",
                 title="Estimated cost over 8 test weeks"))
    st.dataframe(fc[["product", "method", "test_MAE", "val_MAE_average", "val_MAE_model"]],
                 hide_index=True, use_container_width=True)
    st.caption("Costs are assumed. A negative saving means our selection did worse.")
