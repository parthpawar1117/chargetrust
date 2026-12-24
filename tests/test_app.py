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
