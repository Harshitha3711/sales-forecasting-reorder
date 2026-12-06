import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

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

history = pd.read_csv("history.csv", index_col=0, parse_dates=True)
forecast = pd.read_csv("forecast.csv", dtype={"code": str})
money = pd.read_csv("money.csv")

st.sidebar.title("📦 Smart Reorder")
page = st.sidebar.radio("Menu", ["🏠 Overview", "📈 Forecast", "🚚 Reorder Plan", "📊 Sales Insights",
                                 "⚖️ Compare", "🎬 Simulator", "💰 Model Results"])
st.sidebar.divider()
st.sidebar.subheader("What-if settings")
lead = st.sidebar.slider("Delivery time (weeks)", 1, 4, 1)
change = st.sidebar.slider("Demand change (%)", -50, 100, 0)
with st.sidebar.expander("Current stock (assumed)"):
    stocks = [st.number_input(p, 0, 100000, 1000, key=p) for p in forecast["product"]]

d = forecast.copy()
d["stock"] = stocks
for col in ["low", "expected", "high"]:
    d[col] = (d[col] * (1 + change / 100)).round()
weeks = lead + 1
d["order_qty"] = (d["expected"] * weeks + (d["high"] - d["expected"]) * np.sqrt(weeks) - d["stock"]).clip(lower=0).round()
d["alert"] = np.select([d["stock"] < d["expected"] * lead, d["stock"] < d["high"] * lead],
                       ["🔴 HIGH", "🟡 MEDIUM"], default="🟢 OK")
d["money_at_risk"] = (d["expected"] * weeks - d["stock"]).clip(lower=0) * 2.0
plan = d.sort_values(["money_at_risk", "order_qty"], ascending=False)


def chart(fig, height=360):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=90, b=10),
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", title_text=""))
    fig.update_xaxes(automargin=True, title_text="")
    st.plotly_chart(fig, use_container_width=True)


PLAY = [dict(type="buttons", showactive=False, x=0.0, xanchor="left", y=1.14, yanchor="bottom", buttons=[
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
    chart(fig, height)


st.header(page)

if page == "🏠 Overview":
    a, b, c, e = st.columns(4)
    a.metric("Products", len(d))
    b.metric("High risk", int((d["alert"] == "🔴 HIGH").sum()))
    c.metric("Units to order", f"{d['order_qty'].sum():,.0f}")
    e.metric("Money at risk (£, assumed)", f"{d['money_at_risk'].sum():,.0f}")
    st.subheader("How data flows")
    steps = ["🧾 Sales bills", "🧹 Cleaning", "📅 Weekly totals", "🤖 Average vs XGBoost",
             "📈 Forecast range", "🚚 Reorder advice"]
    nodes = [f'<div class="node" style="animation-delay:{i*0.7}s">{s}</div>' for i, s in enumerate(steps)]
    st.markdown('<div class="flow">' + '<div class="link"></div>'.join(nodes) + '</div>',
                unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        chart(px.pie(d, names="alert", hole=0.6, title="Stock health", color="alert",
                     color_discrete_map={"🔴 HIGH": "#ef4444", "🟡 MEDIUM": "#f59e0b", "🟢 OK": "#22c55e"}))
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
    sales = history.rename(columns=dict(zip(d["code"], d["product"])))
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
    low, mid, high = sorted([r["low"], r["expected"], r["high"]])
    rng = np.random.default_rng(42)
    target = mid * weeks + (high - mid) * np.sqrt(weeks)
    stock, coming, rows = float(r["stock"]), {}, []
    for w in range(1, 13):
        stock += coming.pop(w, 0)
        demand = rng.triangular(low, mid, high + 1)
        sold = min(stock, demand)
        stock -= sold
        order = max(0, target - stock - sum(coming.values()))
        coming[w + lead] = order
        rows.append([w, round(stock), round(demand), round(demand - sold), round(order)])
    sim = pd.DataFrame(rows, columns=["Week", "Stock left", "Demand", "Lost sales", "Ordered"])
    st.caption("Simulated demand, not real future sales. Press ▶ to play.")
    long = sim.melt(id_vars="Week", var_name="Item", value_name="Units")
    chart(px.bar(long, x="Item", y="Units", color="Item", animation_frame="Week",
                 range_y=[0, float(long["Units"].max()) * 1.1 + 1]), 480)
    st.dataframe(sim, hide_index=True, use_container_width=True)

else:
    base, ours = money["cost_average"].sum(), money["cost_our_choice"].sum()
    a, b, c = st.columns(3)
    a.metric("Average only cost", f"{base:,.0f}")
    b.metric("Our selection cost", f"{ours:,.0f}")
    c.metric("Saved", f"{base - ours:,.0f}")
    chart(px.bar(money, x="product", y=["cost_average", "cost_our_choice"], barmode="group",
                 title="Estimated cost over 8 test weeks"))
    st.dataframe(d[["product", "method", "test_MAE"]], hide_index=True, use_container_width=True)
    st.caption("Costs are assumed. A negative saving means our selection did worse.")
