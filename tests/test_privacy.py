"""Submitted text must never be written to disk or shown to another visitor."""

from pathlib import Path

import inference
from fakes import make_detector
from inference import MAX_CHARS
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
SECRET = "my private medical letter"


def open_app():
    return AppTest.from_file(str(ROOT / "app" / "cloud_app.py"), default_timeout=60).run()


def test_text_is_not_stored_or_shared(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(inference, "load_detector", make_detector)

    first = open_app()
    assert not first.exception
    assert first.text_area[0].max_chars == MAX_CHARS
    first.text_area[0].set_value(SECRET)
    first.button[0].click().run()
    assert not first.exception

    second = open_app()
    assert not second.exception
    for position in range(len(second.button)):
        second.button[position].click().run()
    shown_to_second = "".join(frame.value.to_string() for frame in second.dataframe)
    assert SECRET not in shown_to_second
    assert list(tmp_path.iterdir()) == []

    assert len(first.dataframe) == 1
    assert SECRET not in first.dataframe[0].value.to_string()
    assert len(second.dataframe) == 0
