"""Smoke test: the dashboard renders and the simulation lab runs without errors."""
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not (ROOT / "models" / "availability_model.pkl").exists(), reason="models not trained")
def test_app_renders_without_exceptions():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "india_stations.csv").exists(), reason="national data not built")
def test_india_mode_renders_or_explains():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    at.radio[0].set_value("Anywhere in India").run()
    assert not at.exception
    # either a recommendation is shown or the user is told why not
    assert at.error or any("recommends" in m.value.lower() for m in at.markdown)


def test_failure_cascade_toggle_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert any("with knock-out" in m.value for m in at.markdown)
