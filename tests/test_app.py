from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app():
    path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(path), default_timeout=15).run()
    assert not at.exception
    return at


def upload(app, data):
    app.file_uploader[0].upload("orders.csv", data, "text/csv").run()
    assert not app.exception


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_initial_state(app):
    state = app.session_state
    assert state.df is state.dataset_id is state.dataset_name is None
    assert state.messages == [] and state.upload_version == 0
    assert app.text_input[0].disabled


def test_sample_and_navigation(app):
    click(app, "Use sample dataset")
    state = app.session_state
    assert state.dataset_id == "sample_sales" and state.df.shape == (10, 7)
    original = state.df.copy()
    state.messages = ["keep"]
    for page in ("Dataset Explorer", "Data Health", "AI Workspace"):
        app.radio[0].set_value(page).run()
        assert not app.exception
        assert state.df.equals(original) and state.messages == ["keep"]
        if page == "Dataset Explorer":
            assert app.dataframe[0].value.shape == (10, 7)
        elif page == "Data Health":
            assert [metric.value for metric in app.metric] == ["0", "0"]


def test_replace_same_name_and_reset_conversation(app):
    upload(app, b"a,b\n1,2\n1,2\n3,")
    assert [m.value for m in app.metric] == ["3", "2", "1", "1"]
    state = app.session_state
    previous_id = state.dataset_id
    state.messages = ["old"]
    app.run()
    assert state.messages == ["old"]
    upload(app, b"a,b\n4,5")
    assert state.df.values.tolist() == [[4, 5]]
    assert state.dataset_id != previous_id and state.messages == []
    click(app, "Use sample dataset")
    assert state.dataset_name == "sales.csv" and not app.file_uploader[0].value


def test_clear_upload(app):
    upload(app, b"id\n1")
    state = app.session_state
    state.messages = ["old"]
    version = state.upload_version
    click(app, "Clear dataset")
    app.run()
    assert not app.exception and not app.file_uploader[0].value
    assert state.df is state.dataset_name is state.dataset_id is None
    assert state.messages == [] and state.upload_version == version + 1


@pytest.mark.parametrize("bad, reason", [
    (b"a,b\nprivate,2,3", "fields"),
    (b"a,b\nprivate,\x00", "NUL"),
    (b"a,b\nprivate,\xff", "UTF-8"),
    (b"a,b\n", "header"),
    (b'a,b\n"private,2', "quoting"),
])
def test_failed_replacement(app, bad, reason):
    upload(app, b"a,b\n4,5")
    state = app.session_state
    state.messages = ["keep"]
    previous_id = state.dataset_id
    upload(app, bad)
    assert reason in app.error[0].value and "private" not in app.error[0].value
    assert state.df.values.tolist() == [[4, 5]]
    assert state.dataset_id == previous_id and state.dataset_name == "orders.csv"
    assert state.messages == ["keep"]
    assert any("still active" in item.value for item in app.caption)
