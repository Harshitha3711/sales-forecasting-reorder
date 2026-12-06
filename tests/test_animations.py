"""Tests for animations.py.

The Python tests check the data put into the page. The browser tests run the page's own
JavaScript in Chromium with a recording stand-in for plotly.js (the real library is a
download from the internet), so they check timing, smoothness, the forecast reveal and
looping, but not the final look. They are skipped when Playwright is not installed.
"""
import json
import re

import pandas as pd
import pytest

import animations as an

IDX = pd.date_range("2011-01-02", periods=12, freq="W")
SERIES = {"Alpha": [100 + 10 * i for i in range(12)], "Beta": [300 - 5 * i for i in range(12)]}


def data_of(html):
    return json.loads(re.search(r"/\*DATA\*/(.*?)/\*END\*/", html, re.S).group(1))


# ---------------------------------------------------------------- python side
def test_line_page_has_valid_data_and_no_buttons():
    html = an.line_race_html(IDX, SERIES)
    d = data_of(html)
    assert len(d["x"]) == 12 and len(d["ys"]) == 2 and d["names"] == ["Alpha", "Beta"]
    assert d["x"] == sorted(d["x"])
    assert d["ymax"] > 300
    assert "updatemenus" not in html and "Play" not in html and "Pause" not in html


def test_line_page_forecast_extends_axis_and_scale():
    d = data_of(an.line_race_html(IDX, {"A": [10] * 12}, forecast=(IDX[-1] + pd.Timedelta(weeks=1), 12, 5, 90)))
    assert d["forecast"]["hi"] == 90 and d["ymax"] >= 90
    assert d["xmax"] > d["forecast"]["x"]


def test_nan_and_inf_become_zero_so_json_stays_valid():
    d = data_of(an.line_race_html(IDX, {"A": [float("nan")] + [1.0] * 10 + [float("inf")]}))
    assert d["ys"][0][0] == 0 and d["ys"][0][-1] == 0


def test_script_tag_in_a_name_cannot_break_the_page():
    html = an.line_race_html(IDX, {"</script><b>": [1] * 12})
    assert html.count("</script>") == 2  # the library tag and the page's own script only


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        an.line_race_html(IDX[:1], {"A": [1]})
    with pytest.raises(ValueError):
        an.line_race_html(IDX, {"A": [1, 2, 3]})
    with pytest.raises(ValueError):
        an.bar_race_html(["a", "b"], [("x", [1])])


def test_bar_page_data():
    d = data_of(an.bar_race_html(["a", "b"], [("Jan", [1, 2]), ("Feb", [3, 4])]))
    assert [f["label"] for f in d["frames"]] == ["Jan", "Feb"]
    assert d["ymax"] > 4 and d["horizontal"] is True


# ---------------------------------------------------------------- browser side
MOCK = """<script>
window.__calls = [];
window.__errors = [];
window.addEventListener('error', function(e){ window.__errors.push(String(e.message)); });
function rec(kind, a){ window.__calls.push({k: kind, t: performance.now(), a: JSON.parse(JSON.stringify(a))}); }
function bad(msg){ window.__errors.push(msg); }
var DATE = /^\\d{4}-\\d\\d-\\d\\d \\d\\d:\\d\\d:\\d\\d$/;
function flat(arr, what, dates){
  if (!Array.isArray(arr)) { bad(what + ' must be a list'); return; }
  arr.forEach(function(v){
    if (Array.isArray(v) || (v !== null && typeof v === 'object')) bad(what + ' must be a flat list, got a nested one');
    else if (dates && !DATE.test(v)) bad(what + ' has a date plotly cannot read: ' + v);
    else if (!dates && typeof v !== 'number') bad(what + ' must hold numbers');
  });
}
window.Plotly = {
  newPlot: function(g, d, l, c){
    d.forEach(function(t, i){
      if (t.type === 'scatter') { flat(t.x, 'trace ' + i + ' x', true); flat(t.y, 'trace ' + i + ' y', false); }
    });
    if (l.xaxis && l.xaxis.type === 'date') { l.xaxis.range.forEach(function(r){ if (!DATE.test(r)) bad('axis range not a date string: ' + r); }); }
    rec('newPlot', {n: d.length, layout: l}); return Promise.resolve(); },
  restyle: function(g, u, idx){
    ['x', 'y'].forEach(function(k){
      if (u[k] !== undefined) {
        if (!Array.isArray(idx) || u[k].length !== idx.length) bad('restyle ' + k + ': one list per trace needed');
        else u[k].forEach(function(a){ flat(a, 'restyle ' + k, k === 'x'); });
      }
    });
    rec('restyle', {u: u, i: idx}); return Promise.resolve(); },
  animate: function(g, f, o){
    (f.data || []).forEach(function(t){
      if (t.x !== undefined) flat(t.x, 'frame x', false);
      if (t.y !== undefined) flat(t.y, 'frame y', false);
    });
    rec('animate', {f: f, o: o}); return Promise.resolve(); },
};
</script>"""


@pytest.fixture(scope="module")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # browser not installed
            pytest.skip(f"Chromium is not available: {e}")
        yield b
        b.close()


def run_page(browser, html, wait_ms):
    html = re.sub(r'<script src="[^"]+"[^>]*></script>', lambda m: MOCK, html, count=1)
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_content(html)
    page.wait_for_timeout(wait_ms)
    calls = page.evaluate("window.__calls")
    errors += page.evaluate("window.__errors")
    label = page.evaluate("(document.getElementById('lbl')||{}).textContent || ''")
    page.close()
    assert not errors, errors
    return calls, label


def test_line_is_drawn_smoothly_then_forecast_appears_then_it_loops(browser):
    html = an.line_race_html(IDX, SERIES, forecast=(IDX[-1] + pd.Timedelta(weeks=1), 150, 100, 220),
                             duration_ms=800, pause_ms=300)
    calls, _ = run_page(browser, html, 3200)
    assert calls[0]["k"] == "newPlot" and calls[0]["a"]["n"] == 2 * 2 + 2
    draws = [c for c in calls if c["k"] == "restyle" and "x" in c["a"]["u"] and len(c["a"]["u"]["x"]) == 4]
    lengths = [len(c["a"]["u"]["x"][0]) for c in draws]
    assert len(draws) >= 40, "should update about every screen refresh, not in a few jumps"
    first_cycle = lengths[:lengths.index(12) + 1]
    assert first_cycle == sorted(first_cycle) and first_cycle[-1] == 12      # grows, never shrinks
    assert max(b - a for a, b in zip(first_cycle, first_cycle[1:])) <= 1      # one point at a time
    # the drawing head must glide between weeks, not hop from week to week
    heads = [c["a"]["u"]["x"][2][0] for c in draws[:len(first_cycle)]]
    assert len(set(heads)) >= 30, f"head only visited {len(set(heads))} positions"
    assert len(set(heads)) > 3 * 12
    shown = [c for c in calls if c["k"] == "restyle" and c["a"]["u"].get("visible") is True]
    hidden = [c for c in calls if c["k"] == "restyle" and c["a"]["u"].get("visible") is False]
    assert shown and hidden, "forecast marker appears, then is hidden again when the loop restarts"
    assert shown[0]["t"] > draws[0]["t"]
    assert lengths.count(12) >= 1 and lengths.index(12) < len(lengths) - 1 and 1 in lengths[lengths.index(12):]


def test_line_without_forecast_loops(browser):
    html = an.line_race_html(IDX, SERIES, duration_ms=500, pause_ms=200)
    calls, _ = run_page(browser, html, 2200)
    lengths = [len(c["a"]["u"]["x"][0]) for c in calls if c["k"] == "restyle" and "x" in c["a"]["u"]]
    assert lengths.count(1) >= 2, "restarts from the beginning at least once"
    assert not any(c["a"]["u"].get("visible") is not None for c in calls if c["k"] == "restyle")


def test_line_dates_are_strings_plotly_reads_as_dates(browser):
    html = an.line_race_html(IDX, SERIES, forecast=(IDX[-1] + pd.Timedelta(weeks=1), 150, 100, 220), duration_ms=500, pause_ms=200)
    calls, _ = run_page(browser, html, 1500)
    layout = calls[0]["a"]["layout"]
    assert layout["xaxis"]["type"] == "date" and layout["xaxis"]["range"][0].startswith("2011-01")
    first = [c for c in calls if c["k"] == "restyle" and "x" in c["a"]["u"]][-1]["a"]["u"]["x"][0][0]
    assert first.startswith("2011-01-02")


def test_line_values_follow_the_data(browser):
    html = an.line_race_html(IDX, {"A": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]}, duration_ms=500, pause_ms=5000)
    calls, _ = run_page(browser, html, 1500)
    last = [c for c in calls if c["k"] == "restyle" and "x" in c["a"]["u"]][-1]["a"]["u"]
    assert last["y"][0][-1] == 110 and len(last["y"][0]) == 12
    assert last["y"][1] == [110]                                   # the moving dot sits at the end


def test_bars_glide_through_every_frame_and_loop(browser):
    frames = [("Jan", [1, 5]), ("Feb", [3, 4]), ("Mar", [6, 2])]
    html = an.bar_race_html(["a", "b"], frames, step_ms=250, pause_ms=200)
    calls, label = run_page(browser, html, 2600)
    anim = [c for c in calls if c["k"] == "animate"]
    sent = [c["a"]["f"]["data"][0]["x"] for c in anim]
    assert sent[:3] == [[1, 5], [3, 4], [6, 2]]
    assert len(anim) >= 4 and sent[3] == [1, 5], "loops back to the first frame"
    o = anim[0]["a"]["o"]
    assert o["transition"]["duration"] > 0 and o["transition"]["easing"] == "cubic-in-out"
    assert label in {"Jan", "Feb", "Mar"}


def test_vertical_bars_send_y_values(browser):
    html = an.bar_race_html(["a", "b"], [("W1", [1, 5]), ("W2", [3, 4])], horizontal=False, step_ms=200, pause_ms=100)
    calls, _ = run_page(browser, html, 900)
    anim = [c for c in calls if c["k"] == "animate"]
    assert "y" in anim[0]["a"]["f"]["data"][0]


def test_missing_plotly_shows_a_message_not_a_crash(browser):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_content(re.sub(r'<script src="[^"]+"[^>]*></script>', "", an.line_race_html(IDX, SERIES)))
    page.wait_for_timeout(300)
    assert "could not load" in page.inner_text("body")
    page.close()
    assert not errors
