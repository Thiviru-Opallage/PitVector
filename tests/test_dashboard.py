from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_demo_dashboard_and_controls(tmp_path, monkeypatch):
    monkeypatch.setenv("PITVECTOR_DB", str(tmp_path / "empty.sqlite"))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90
    ).run()
    assert not app.exception
    assert len(app.metric) == 4
    assert app.metric[3].value == "2,000"
    assert len(app.get("plotly_chart")) == 4
    app.select_slider[0].set_value(500)
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[3].value == "500"
