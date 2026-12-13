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
    assert app.chat_input[0].disabled
    assert state.chat_history == state.agent_messages == []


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


def navigate(app, page):
    app.radio[0].set_value(page).run()
    assert not app.exception


def test_preview_controls_and_lifecycle(app):
    navigate(app, "Dataset Explorer")
    upload(app, b"name,n\nA.,1\nAb,9\na.,3\nx,4")
    original = app.session_state.df.copy()
    app.text_input[0].input("a.").run()
    app.selectbox[0].select("n").run()
    app.toggle[0].set_value(True).run()
    app.number_input[0].set_value(1).run()
    assert app.dataframe[0].value.values.tolist() == [["a.", 3]]
    assert any("Showing 1 of 4" in c.value for c in app.caption)
    assert app.dataframe[2].value.iloc[0]["Count"] == 4
    navigate(app, "Data Health")
    navigate(app, "Dataset Explorer")
    assert app.text_input[0].value == "a."
    app.multiselect[0].set_value(["name"]).run()
    assert app.selectbox[0].value is None
    assert app.dataframe[0].value.columns.tolist() == ["name"]
    app.text_input[0].input("absent").run()
    assert "No matching" in app.info[0].value
    upload(app, b"bad\n")
    assert app.text_input[0].value == "absent"
    assert app.session_state.df.equals(original)
    app.multiselect[0].set_value([]).run()
    assert "Select columns" in app.info[0].value
    upload(app, b"other\n42")
    assert app.text_input[0].value == ""
    assert app.dataframe[0].value.values.tolist() == [[42]]
    assert app.dataframe[2].value.iloc[0]["Mean"] == 42
    click(app, "Clear dataset")
    assert app.session_state.dashboard_cache == {} and not app.dataframe
    assert app.radio[0].value == "Dataset Explorer"


def test_schema_statistics_and_health(app):
    upload(app, b"n,kind,empty,one\n1,a,,2\n1,a,,\n1,a,,\n1,a,,\n99,,,")
    navigate(app, "Dataset Explorer")
    schema = app.dataframe[1].value.set_index("Column")
    assert schema.loc["kind", ["Missing", "Missing %", "Non-null", "Unique"]].tolist() == [1, 20, 4, 1]
    stats = app.dataframe[2].value.set_index("Column")
    assert stats.loc["empty", "Count"] == 0
    assert stats.loc["empty"].drop("Count").isna().all()
    assert stats["Std dev"].isna()["one"]
    assert stats.loc["n", ["Minimum", "Q1", "Median", "Q3", "Maximum"]].tolist() == [1, 1, 1, 1, 99]
    navigate(app, "Data Health")
    assert [m.value for m in app.metric] == ["10", "2"]
    assert app.dataframe[0].value["Complete"].tolist() == [100, 80, 0, 20]
    assert "kind" in app.text[0].value and "one" in app.text[0].value
    assert app.dataframe[1].value["Outliers"].tolist() == [1, 0, 0]
    app.selectbox[0].select("empty").run()
    assert app.info and not app.get("plotly_chart")
    app.selectbox[0].select("n").run()
    assert not app.exception and len(app.get("plotly_chart")) == 1
    upload(app, b"kind\nred\nblue")
    assert not app.selectbox and not app.get("plotly_chart")
    assert "No numerical" in app.info[0].value
    navigate(app, "Dataset Explorer")
    assert "No numerical" in app.info[0].value


def test_independent_sessions(app):
    other = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    for session, value in [(app, b"1"), (other, b"9")]:
        upload(session, b"n\n" + value)
        navigate(session, "Dataset Explorer")
    click(other, "Clear dataset")
    app.run()
    assert app.dataframe[2].value.iloc[0]["Mean"] == 1
    assert other.session_state.dashboard_cache == {}
