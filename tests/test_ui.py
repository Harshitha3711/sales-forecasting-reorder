"""Checks for the look-and-feel module (ui.py). It is decoration, so these only guard against breakage."""
import json
import re

import sys
import types

try:
    import streamlit  # noqa: F401
except ImportError:  # the logic here does not need the real Streamlit
    fake = types.ModuleType("streamlit")
    fake.markdown = lambda *a, **k: None
    sys.modules["streamlit"] = fake

import ui


def test_hero_numbers_and_lines_are_filled_in():
    h = ui.hero_html(5, 2, 1234.6)
    assert 'data-n="5"' in h and 'data-n="2"' in h and 'data-n="1235"' in h
    assert "__" not in re.sub(r"__proto__", "", h)


def test_hero_lines_cannot_break_out_of_the_script():
    h = ui.hero_html(1, 0, 0, lines=["</script><b>x"])
    assert h.count("</script>") == 1
    m = re.search(r"var lines=(\[.*?\]),", h)
    assert json.loads(m.group(1).replace("<\\/", "</")) == ["</script><b>x"]


def test_background_script_is_safe_and_runs_once():
    js = ui._BG_JS
    assert js.strip().endswith("})();")
    assert "catch(e){}" in js            # a blocked browser feature must never show an error
    assert "__fxInstalled" in js         # installs only once per browser tab
    assert "prefers-reduced-motion" in js


def test_page_title_escapes_text(monkeypatch):
    out = []
    monkeypatch.setattr(ui.st, "markdown", lambda s, **k: out.append(s), raising=False)
    ui.page_title("<img src=x onerror=1>")
    assert "<img" not in out[0] and "&lt;img" in out[0]
