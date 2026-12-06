"""Smooth, auto-playing, looping charts (no Play or Pause buttons).

Each function returns a small HTML page that draws the chart with plotly.js and animates it
with requestAnimationFrame, so lines are drawn continuously and bars glide between values.
Show the page in Streamlit with `st.components.v1.html(html, height=...)`.
"""
from __future__ import annotations

import json
import math

import pandas as pd

PLOTLY_JS = "https://cdn.plot.ly/plotly-2.35.2.min.js"
COLORS = ["#22d3ee", "#f97316", "#a78bfa", "#4ade80", "#f472b6", "#facc15", "#60a5fa"]
FORECAST_COLOR = "#f59e0b"

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<script src="%(js)s" charset="utf-8"></script>
<style>
html,body{margin:0;background:transparent;color:#e5e7eb;font-family:"Source Sans Pro",sans-serif}
#lbl{height:30px;text-align:right;font-weight:600;font-size:20px;color:#22d3ee;padding-right:16px}
.err{padding:20px;color:#fca5a5}
</style></head>
<body>%(label)s<div id="c" style="width:100%%;height:%(height)spx"></div>
<script>
var D = /*DATA*/%(data)s/*END*/;
var gd = document.getElementById("c");
if (typeof Plotly === "undefined") {
  gd.innerHTML = '<div class="err">The chart could not load. It needs an internet connection.</div>';
} else {
%(script)s
}
</script></body></html>"""

_BASE_LAYOUT = """
var GRID = "#24324d";
function baseLayout(extra) {
  var l = {paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
           font: {color: "#e5e7eb", size: 13}, margin: {l: 50, r: 30, t: 50, b: 40}};
  for (var k in extra) { l[k] = extra[k]; }
  return l;
}
var CONFIG = {displayModeBar: false, responsive: true};
"""

_LINE_JS = _BASE_LAYOUT + """
var m = D.ys.length, n = D.x.length, fc = D.forecast;
function iso(ms) { return new Date(ms).toISOString().replace("T", " ").slice(0, 19); }
var XS = D.x.map(iso);
var data = [];
for (var i = 0; i < m; i++) {
  data.push({type: "scatter", mode: "lines", x: XS.slice(0, 1), y: D.ys[i].slice(0, 1), name: D.names[i],
             line: {color: D.colors[i % D.colors.length], width: 3}, hovertemplate: "%{y:,.0f}<extra>" + D.names[i] + "</extra>"});
}
for (var i = 0; i < m; i++) {
  data.push({type: "scatter", mode: "markers", x: [XS[0]], y: [D.ys[i][0]], showlegend: false, hoverinfo: "skip",
             marker: {color: D.colors[i % D.colors.length], size: 10}});
}
var LINK = 2 * m, MARK = 2 * m + 1;
if (fc) {
  data.push({type: "scatter", mode: "lines", x: [XS[n - 1]], y: [D.ys[0][n - 1]], showlegend: false, hoverinfo: "skip",
             line: {color: D.fcolor, dash: "dot", width: 3}});
  data.push({type: "scatter", mode: "markers", x: [iso(fc.x)], y: [fc.mid], name: "Forecast with range", visible: false,
             marker: {color: D.fcolor, size: 14},
             error_y: {type: "data", symmetric: false, array: [fc.hi - fc.mid], arrayminus: [fc.mid - fc.lo],
                       color: D.fcolor, thickness: 2, width: 7},
             hovertemplate: "Expected " + Math.round(fc.mid) + " (" + Math.round(fc.lo) + " to " + Math.round(fc.hi) + ")<extra></extra>"});
}
var layout = baseLayout({
  height: D.height, hovermode: "x unified",
  xaxis: {type: "date", range: [iso(D.xmin), iso(D.xmax)], gridcolor: GRID, zeroline: false, automargin: true},
  yaxis: {range: [0, D.ymax], gridcolor: GRID, zerolinecolor: GRID, tickformat: ",.0f", automargin: true},
  legend: {orientation: "h", x: 1, xanchor: "right", y: 1.04, yanchor: "bottom"}
});

function drawTo(pos) {
  var i = Math.floor(pos), frac = pos - i;
  if (i >= n - 1) { i = n - 1; frac = 0; }
  var X = [], Y = [], HX = [], HY = [], idx = [];
  for (var s = 0; s < m; s++) {
    var xs = XS.slice(0, i + 1), ys = D.ys[s].slice(0, i + 1);
    if (frac > 0) {
      xs.push(iso(D.x[i] + frac * (D.x[i + 1] - D.x[i])));
      ys.push(D.ys[s][i] + frac * (D.ys[s][i + 1] - D.ys[s][i]));
    }
    X.push(xs); Y.push(ys);
    HX.push([xs[xs.length - 1]]); HY.push([ys[ys.length - 1]]);
    idx.push(s);
  }
  for (var s = 0; s < m; s++) { idx.push(m + s); }
  Plotly.restyle(gd, {x: X.concat(HX), y: Y.concat(HY)}, idx);
}
function drawLink(q) {
  var x0 = D.x[n - 1], y0 = D.ys[0][n - 1];
  Plotly.restyle(gd, {x: [[iso(x0), iso(x0 + q * (fc.x - x0))]], y: [[y0, y0 + q * (fc.mid - y0)]]}, [LINK]);
}
function reset() {
  drawTo(0);
  if (fc) { drawLink(0); Plotly.restyle(gd, {visible: false}, [MARK]); }
}

var phase = 0, t0 = null;
function tick(ts) {
  if (t0 === null) { t0 = ts; }
  if (phase === 0) {
    var p = Math.min(1, (ts - t0) / D.dur);
    drawTo(p * (n - 1));
    if (p >= 1) { phase = fc ? 1 : 2; t0 = ts; }
  } else if (phase === 1) {
    var q = Math.min(1, (ts - t0) / D.linkdur);
    drawLink(q);
    if (q >= 1) { Plotly.restyle(gd, {visible: true}, [MARK]); phase = 2; t0 = ts; }
  } else if (ts - t0 >= D.pause) {
    reset(); phase = 0; t0 = ts;
  }
  requestAnimationFrame(tick);
}
Plotly.newPlot(gd, data, layout, CONFIG).then(function () { requestAnimationFrame(tick); });
"""

_BAR_JS = _BASE_LAYOUT + """
var cats = D.cats, F = D.frames.length, hz = D.horizontal;
var first = D.frames[0].v;
var trace = {type: "bar", marker: {color: D.colors}, textposition: "outside", cliponaxis: false,
             textfont: {color: "#e5e7eb"}};
if (hz) { trace.orientation = "h"; trace.y = cats; trace.x = first; trace.texttemplate = "%{x:,.0f}"; }
else { trace.x = cats; trace.y = first; trace.texttemplate = "%{y:,.0f}"; }
var valueAxis = {range: [0, D.ymax], gridcolor: GRID, zerolinecolor: GRID, tickformat: ",.0f", automargin: true};
var catAxis = {automargin: true, gridcolor: GRID};
if (hz) { catAxis.autorange = "reversed"; }
var layout = baseLayout({height: D.height, showlegend: false, margin: {l: 30, r: 60, t: 20, b: 40},
                         xaxis: hz ? valueAxis : catAxis, yaxis: hz ? catAxis : valueAxis, bargap: 0.3});
var lbl = document.getElementById("lbl");
var i = 0;
function step() {
  var f = D.frames[i];
  lbl.textContent = f.label;
  var upd = hz ? {x: f.v} : {y: f.v};
  Plotly.animate(gd, {data: [upd], traces: [0]},
    {transition: {duration: D.step * 0.85, easing: "cubic-in-out"},
     frame: {duration: D.step, redraw: true}, mode: "immediate"});
  i++;
  if (i < F) { setTimeout(step, D.step); }
  else { setTimeout(function () { i = 0; step(); }, D.pause); }
}
Plotly.newPlot(gd, [trace], layout, CONFIG).then(function () { lbl.textContent = D.frames[0].label; setTimeout(step, 400); });
"""


def _num(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def _ms(ts) -> list[float]:
    """Dates -> milliseconds since 1970 (plotly date axes accept these)."""
    idx = pd.DatetimeIndex(ts)
    return [float(v) for v in (idx - pd.Timestamp("1970-01-01")) / pd.Timedelta(milliseconds=1)]


def _json(obj) -> str:
    return json.dumps(obj, allow_nan=False).replace("</", "<\\/")


def _page(data, script, height, label=""):
    return _PAGE % {"js": PLOTLY_JS, "data": _json(data), "script": script, "height": int(height), "label": label}


def line_race_html(index, series: dict, height: int = 420, forecast=None, duration_ms: int = 5000,
                   pause_ms: int = 2500) -> str:
    """Lines that draw themselves left to right, then loop.

    index: week dates. series: {name: values}. forecast: (date, expected, low, high) for the
    first series; it is drawn as a dotted extension that ends in a point with a range.
    """
    x = _ms(index)
    names = [str(k) for k in series]
    ys = [[_num(v) for v in vals] for vals in series.values()]
    if not ys or any(len(v) != len(x) for v in ys) or len(x) < 2:
        raise ValueError("Need at least two weeks and equal-length series.")
    top = max(max(v) for v in ys)
    fc = None
    pad_days = 3
    if forecast is not None:
        fx, mid, lo, hi = forecast
        fc = {"x": _ms([fx])[0], "mid": _num(mid), "lo": _num(lo), "hi": _num(hi)}
        top = max(top, fc["hi"])
        pad_days = 10
    data = {"x": x, "ys": ys, "names": names, "colors": COLORS, "forecast": fc, "fcolor": FORECAST_COLOR,
            "xmin": x[0], "xmax": (fc["x"] if fc else x[-1]) + pad_days * 86400000.0,
            "ymax": max(top, 1.0) * 1.1, "height": int(height), "dur": int(duration_ms),
            "linkdur": 700, "pause": int(pause_ms)}
    return _page(data, _LINE_JS, height)


def bar_race_html(categories, frames, height: int = 420, horizontal: bool = True, step_ms: int = 900,
                  pause_ms: int = 2200, max_value=None) -> str:
    """Bars that glide from one frame to the next, then loop.

    categories: bar names. frames: list of (label, values). The label is shown above the chart.
    """
    cats = [str(c) for c in categories]
    fr = [{"label": str(lab), "v": [_num(v) for v in vals]} for lab, vals in frames]
    if not fr or any(len(f["v"]) != len(cats) for f in fr):
        raise ValueError("Every frame needs one value per category.")
    top = max_value if max_value is not None else max(max(f["v"]) for f in fr)
    data = {"cats": cats, "frames": fr, "colors": [COLORS[i % len(COLORS)] for i in range(len(cats))],
            "horizontal": bool(horizontal), "ymax": max(_num(top), 1.0) * 1.2, "height": int(height) - 30,
            "step": int(step_ms), "pause": int(pause_ms)}
    return _page(data, _BAR_JS, int(height) - 30, label='<div id="lbl"></div>')
