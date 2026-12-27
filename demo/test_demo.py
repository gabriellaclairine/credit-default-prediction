"""Run with the demo's own requirements: pytest demo"""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_demo_runs_and_reacts_to_the_external_scores():
    app = AppTest.from_file(str(Path(__file__).parent / "streamlit_app.py"), default_timeout=60).run()
    sliders = {s.label: s for s in app.slider}
    result = {}
    for value in (0.05, 0.8):
        for name in "AB":
            sliders[f"External credit score {name} (higher is better)"].set_value(value)
        app.run()
        assert not app.exception
        result[value] = app.subheader[0].value
        sliders = {s.label: s for s in app.slider}
    assert "Reject" in result[0.05] and "Approve" in result[0.8]
