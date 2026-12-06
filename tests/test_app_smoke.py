"""Smoke test for app.py.

Streamlit and Plotly are replaced by simple stand-ins, so this checks that the app's own
Python (data loading, forecasting, uploads, every page) runs without errors. It does NOT
check how the page looks; that is covered by the manual checklist in TESTING.md.
"""
import io
import os
import runpy
import sys
import types

import pandas as pd
import pytest

from conftest import CODES, make_history

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
PAGES = ["🏠 Overview", "📈 Forecast", "🚚 Reorder Plan", "📊 Sales Insights", "⚖️ Compare",
         "🎬 Simulator", "🔄 Update Data", "⏱️ Replay", "🧪 Testing", "💰 Model Results"]


class Rerun(Exception):
    pass


class Stop(Exception):
    pass


class Any:
    """Accepts any attribute, call or `with` block."""

    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Any()

    def __call__(self, *a, **k):
        return Any()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(())

    def __str__(self):
        return "stub"


class State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


class FakeStreamlit(types.ModuleType):
    def __init__(self, page, uploads, clicks, state):
        super().__init__("streamlit")
        self.page, self.uploads, self.clicks = page, uploads, set(clicks)
        self.session_state = state if state is not None else State()
        self.errors, self.infos, self.html = [], [], []

    @property
    def sidebar(self):
        return self

    @property
    def components(self):
        outer = self

        class V1:
            @staticmethod
            def html(body, height=None, **kw):
                outer.html.append(body)

        return types.SimpleNamespace(v1=V1)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Any()

    def cache_data(self, fn=None, **kw):
        return fn if callable(fn) else (lambda f: f)

    def columns(self, spec, **kw):
        return [Any() for _ in range(spec if isinstance(spec, int) else len(spec))]

    def radio(self, label, options, **kw):
        return self.page

    def selectbox(self, label, options, index=0, **kw):
        return list(options)[index]

    def multiselect(self, label, options, default=None, **kw):
        return list(default or [])

    def slider(self, label, min_value=0, max_value=100, value=None, **kw):
        return min_value if value is None else value

    def number_input(self, label, min_value=None, max_value=None, value=0, **kw):
        return value

    def checkbox(self, label, value=False, **kw):
        return value

    def button(self, label, key=None, **kw):
        return key in self.clicks

    def file_uploader(self, label, type=None, key=None, **kw):
        data = self.uploads.get(key)
        return io.BytesIO(data) if data is not None else None

    def rerun(self):
        raise Rerun()

    def stop(self):
        raise Stop()

    def error(self, msg, **kw):
        self.errors.append(str(msg))

    def info(self, msg, **kw):
        self.infos.append(str(msg))

    def empty(self):
        outer = self

        class Holder(Any):
            def info(self, msg, **kw):
                outer.infos.append(str(msg))

        return Holder()


@pytest.fixture
def project(tmp_path, monkeypatch):
    make_history().to_csv(tmp_path / "history.csv")
    pd.DataFrame({"code": CODES, "product": [f"PRODUCT {c}" for c in CODES]}).to_csv(tmp_path / "forecast.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return tmp_path


def run_app(monkeypatch, page, uploads=None, clicks=(), state=None):
    st = FakeStreamlit(page, uploads or {}, clicks, state)
    plotly = types.ModuleType("plotly")
    for name in ("express", "graph_objects"):
        mod = types.ModuleType(f"plotly.{name}")
        mod.__getattr__ = lambda attr: Any()
        monkeypatch.setitem(sys.modules, f"plotly.{name}", mod)
        setattr(plotly, name, mod)
    monkeypatch.setitem(sys.modules, "plotly", plotly)
    monkeypatch.setitem(sys.modules, "streamlit", st)
    for attempt in range(4):
        try:
            return st, runpy.run_path(APP, run_name="__main__")
        except Rerun:
            st.clicks = set()  # a button click lasts for one run only
    raise AssertionError("app kept rerunning")


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs(project, monkeypatch, page):
    st, g = run_app(monkeypatch, page)
    assert not st.errors
    assert len(g["fc"]) == len(CODES)
    assert (g["d"]["order_qty"] >= 0).all()
    for body in st.html:  # no animated chart may bring back Play or Pause buttons
        assert "Play" not in body and "Pause" not in body and "updatemenus" not in body


def chart_data(body):
    import json
    import re
    return json.loads(re.search(r"/\*DATA\*/(.*?)/\*END\*/", body, re.S).group(1))


def test_animated_charts_get_the_right_data(project, monkeypatch):
    n_weeks = len(make_history())
    st, _ = run_app(monkeypatch, "📈 Forecast")
    d = chart_data(st.html[0])
    assert len(d["x"]) == n_weeks and d["forecast"] is not None
    assert d["forecast"]["lo"] <= d["forecast"]["mid"] <= d["forecast"]["hi"]

    st, _ = run_app(monkeypatch, "📊 Sales Insights")
    line, bars = chart_data(st.html[0]), chart_data(st.html[1])
    assert len(line["ys"]) == len(CODES) and len(line["x"]) == n_weeks
    assert len(bars["cats"]) == len(CODES) and len(bars["frames"]) >= 12

    st, _ = run_app(monkeypatch, "⚖️ Compare")
    line, bars = chart_data(st.html[0]), chart_data(st.html[1])
    assert len(line["ys"]) == 2 and len(bars["cats"]) == 2 and len(bars["frames"]) == n_weeks
    assert bars["frames"][-1]["v"][0] >= bars["frames"][0]["v"][0]   # running totals only grow

    st, _ = run_app(monkeypatch, "🎬 Simulator")
    sim = chart_data(st.html[0])
    assert sim["cats"] == ["Stock left", "Demand", "Lost sales", "Ordered"] and len(sim["frames"]) == 12
    assert sim["horizontal"] is False

    st, _ = run_app(monkeypatch, "🧪 Testing")
    back = chart_data(st.html[0])
    assert len(back["ys"]) == 3 and len(back["x"]) == 8


def test_replay_play_button_runs(project, monkeypatch):
    st, _ = run_app(monkeypatch, "⏱️ Replay", clicks={"play"})
    assert any("average error" in i for i in st.infos)


def test_sales_upload_updates_the_forecast(project, monkeypatch):
    base = pd.read_csv(project / "history.csv", index_col=0, parse_dates=True)
    import forecasting as fx
    csv = fx.sample_sales_upload(base, weeks=2).to_csv(index=False).encode()
    st, g = run_app(monkeypatch, "🔄 Update Data", uploads={"sales_file": csv}, clicks={"apply_sales"})
    assert not st.errors
    assert len(g["history"]) == len(base) + 2
    assert any("Added 2" in m for m in st.session_state["updates"])
    # the other pages use the updated data in the same session
    st2, g2 = run_app(monkeypatch, "📈 Forecast", state=st.session_state)
    assert len(g2["history"]) == len(base) + 2
    assert g2["fc"]["expected"].tolist() != fx.forecast_next_week(base)[0]["expected"].tolist()


def test_bad_sales_file_is_refused_with_a_message(project, monkeypatch):
    st, g = run_app(monkeypatch, "🔄 Update Data", uploads={"sales_file": b"a,b\n1,2\n"}, clicks={"apply_sales"})
    assert any("Missing columns" in e for e in st.errors)
    assert len(g["history"]) == len(make_history())


def test_gap_in_sales_file_is_refused(project, monkeypatch):
    import forecasting as fx
    base = pd.read_csv(project / "history.csv", index_col=0, parse_dates=True)
    late = fx.sample_sales_upload(base, weeks=2)
    late["date"] = (pd.to_datetime(late["date"]) + pd.Timedelta(weeks=3)).dt.strftime("%Y-%m-%d")
    st, g = run_app(monkeypatch, "🔄 Update Data", uploads={"sales_file": late.to_csv(index=False).encode()},
                    clicks={"apply_sales"})
    assert any("gap" in e for e in st.errors)
    assert len(g["history"]) == len(base)


def test_stock_upload_changes_the_reorder_plan(project, monkeypatch):
    csv = f"code,stock\n{CODES[0]},5\n".encode()
    st, _ = run_app(monkeypatch, "🔄 Update Data", uploads={"stock_file": csv}, clicks={"apply_stock"})
    assert st.session_state["stock_base"][CODES[0]] == 5
    st2, g = run_app(monkeypatch, "🚚 Reorder Plan", state=st.session_state)
    assert g["d"].set_index("code").loc[CODES[0], "stock"] == 5
