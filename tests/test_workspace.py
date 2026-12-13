"""Exercise the real agent graph and dataset tools without contacting Gemini."""
from pathlib import Path

import pytest
from langchain_core import exceptions as errors
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from streamlit.testing.v1 import AppTest

import agent
from workspace import AnalysisError, analyze, failure_message


class ScriptedModel(FakeMessagesListChatModel):
    prompts: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, **kwargs)


@pytest.fixture(autouse=True)
def model(monkeypatch):
    fake = ScriptedModel(responses=[AIMessage(content="Ready.")])
    monkeypatch.setattr(agent, "get_llm", lambda: fake)
    return fake


def loaded_app():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                            default_timeout=30).run()
    app.button(key="load_sample").click().run()
    assert not app.exception and not app.chat_input[0].disabled
    return app


def ask(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception
    assert not app.error, [e.value for e in app.error]


def call(name, identifier, **args):
    return {"name": name, "id": identifier, "args": args}


def test_live_sales_questions_and_follow_up(model):
    description = """**Dataset overview**
- Total records: 10
- Total features: 7

**Product**
- 5 unique products.

**Category**
- 2 unique categories.

**Region**
- 4 unique regions.

**Quantity**
- Average: 3.7
- Range: 1 to 10

**Price**
- Average: 17,040
- Range: 500 to 45,000

**Revenue**
- Average: 32,590
- Range: 2,500 to 90,000"""
    ranking = """1. Laptop: 225,000
2. Monitor: 75,000
3. Headphones: 10,000
4. Keyboard: 8,400
5. Mouse: 7,500"""
    model.responses = [
        AIMessage(content="", tool_calls=[
            call("inspect_dataset", "dimensions"),
            call("numerical_summary", "summary"),
            *(call("unique_values", name, column=name)
              for name in ("Product", "Category", "Region")),
        ]),
        AIMessage(content=description),
        AIMessage(content="", tool_calls=[
            call("group_and_compare", "group", group_column="Product",
                 value_column="Revenue", operation="sum")
        ]),
        AIMessage(content=ranking),
        AIMessage(content=ranking),
    ]
    app = loaded_app()
    ask(app, "Describe my dataset and its important columns.")
    report = app.session_state.chat_history[-1]["validation"]
    assert report["status"] == "numeric_match" and report["evidence_count"] == 5
    assert [str(v) for v in report["matched_numbers"]] == [
        "10", "7", "5", "2", "4", "3.7", "1", "10", "17040", "500", "45000",
        "32590", "2500", "90000",
    ]
    ask(app, "Compare total revenue by product.")
    report = app.session_state.chat_history[-1]["validation"]
    assert report["status"] == "numeric_match" and report["evidence_count"] == 1
    assert report["matched_numbers"] == [225000, 75000, 10000, 8400, 7500]
    assert not app.warning
    ask(app, "Repeat the comparison")
    assert app.session_state.chat_history[-1]["validation"]["status"] == "no_evidence"
    assert "225000" in app.warning[-1].value


@pytest.mark.parametrize("question,calls,answer,expected", [
    ("Describe my dataset and its important columns.",
     [call("inspect_dataset", "dim"), call("numerical_summary", "stats")],
     "The dataset contains **10 rows** and **7 columns** of data.\n"
     "- **Price**: Minimum **500**, maximum **45,000**, mean **17,040**.\n"
     "- **Revenue**: Mean **32,590**.",
     [10, 7, 500, 45000, 17040, 32590]),
    ("Compare total revenue by product.",
     [call("group_and_compare", "products", group_column="Product",
           value_column="Revenue", operation="sum")],
     "| Product | Total Revenue |\n|---|---:|\n| Laptop | 225,000 |\n"
     "| Monitor | 75,000 |\n| Headphones | 10,000 |\n"
     "| Keyboard | 8,400 |\n| Mouse | 7,500 |",
     [225000, 75000, 10000, 8400, 7500]),
])
def test_sales_answers(model, question, calls, answer, expected):
    model.responses = [AIMessage(content="", tool_calls=calls), AIMessage(content=answer)]
    app = loaded_app()
    ask(app, question)
    report = app.session_state.chat_history[-1]["validation"]
    assert report["evidence_count"] == len(calls)
    assert report["unmatched_numbers"] == []
    assert report["matched_numbers"] == expected
    assert report["status"] == "numeric_match"


def test_chart_placeholder(model):
    from plotly.graph_objects import Figure

    model.responses = [
        AIMessage(content="", tool_calls=[
            call("generate_chart", "products", chart_type="bar", x="Product",
                 y="Revenue", aggregation="sum")
        ]),
        AIMessage(content="svg"),
    ]
    app = loaded_app()
    ask(app, "Chart revenue by product")
    entry = app.session_state.chat_history[-1]
    assert isinstance(entry["charts"][0], Figure)
    assert list(entry["charts"][0].data[0].y) == [225000, 75000, 10000, 8400, 7500]
    assert len(app.get("plotly_chart")) == 1
    assert entry["content"] != "svg"
    app.run()
    assert len(app.get("plotly_chart")) == 1 and len(model.prompts) == 2


def test_follow_up_and_turn_local_validation(model):
    model.responses = [
        AIMessage(content="", tool_calls=[
            call("aggregate_data", "sum", operation="sum", column="Revenue")
        ]),
        AIMessage(content="Total revenue is 325,900."),
        AIMessage(content="Total revenue is 325,900."),
        AIMessage(content="", tool_calls=[call("inspect_dataset", "inspect")]),
        AIMessage(content="There are 999 rows."),
    ]
    app = loaded_app()
    ask(app, "Total revenue?")
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert any("Numbers matched" in c.value for c in app.caption)
    assert any("Selected · aggregate_data" == t.value for t in app.text)
    assert any("Completed · aggregate_data" == t.value for t in app.text)
    app.radio[0].set_value("Data Health").run()
    app.radio[0].set_value("AI Workspace").run()
    ask(app, "Repeat that")
    assert [m.content for m in model.prompts[-1] if isinstance(m, HumanMessage)] == [
        "Total revenue?", "Repeat that"
    ]
    assert len(app.chat_message) == 4
    assert "325900" in app.warning[-1].value
    assert app.session_state.chat_history[-1]["validation"]["status"] == "no_evidence"
    ask(app, "How many rows?")
    assert app.session_state.chat_history[-1]["validation"]["status"] == "needs_review"
    assert "999" in app.warning[-1].value


def test_charts_and_failed_tool(model):
    model.responses = [
        AIMessage(content="", tool_calls=[
            call("generate_chart", "a", chart_type="box", x="Price"),
            call("generate_chart", "b", chart_type="histogram", x="Quantity"),
        ]),
        AIMessage(content=""),
        AIMessage(content="", tool_calls=[
            call("generate_chart", "c", chart_type="box", x="Unknown")
        ]),
        AIMessage(content="Chart generated successfully."),
    ]
    app = loaded_app()
    ask(app, "Plot price and quantity")
    app.run()
    assert len(app.get("plotly_chart")) == 2 and len(model.prompts) == 2
    ask(app, "Plot Unknown")
    assert len(app.get("plotly_chart")) == 2
    assert len(app.session_state.chat_history[1]["charts"]) == 2
    assert not app.session_state.chat_history[-1]["charts"]
    assert any(t.value == "Failed · generate_chart" for t in app.text)
    assert all("generated successfully" not in m.value for m in app.markdown)
    assert app.warning


@pytest.mark.parametrize("error,expected", [
    (RuntimeError("private"), "Analysis failed"),
    (GraphRecursionError("private"), "Execution limit"),
])
def test_failed_turn_preserves_context(monkeypatch, error, expected):
    app = loaded_app()
    ask(app, "Hello")
    previous = list(app.session_state.agent_messages)

    def fail():
        raise error

    monkeypatch.setattr(agent, "get_llm", fail)
    app.chat_input[0].set_value("Try again").run()
    assert not app.exception and expected in app.error[0].value
    assert "private" not in app.error[0].value
    assert app.session_state.agent_messages == previous


def test_conversation_lifecycle_and_isolation(model):
    app = loaded_app()
    other = loaded_app()
    ask(app, "First session")
    assert not other.session_state.chat_history and not other.session_state.agent_messages
    ask(other, "Second session")
    assert all(m.content != "First session" for m in model.prompts[-1])
    app.button(key="new_conversation").click().run()
    assert not app.chat_message and not app.session_state.agent_messages
    assert app.session_state.dataset_id == "sample_sales"
    ask(app, "Next")
    app.file_uploader[0].upload("a.csv", b"a\n", "text/csv").run()
    assert app.error and len(app.chat_message) == 2 and app.session_state.agent_messages
    app.file_uploader[0].upload("a.csv", b"a\n42", "text/csv").run()
    assert not app.chat_message and not app.session_state.agent_messages
    ask(app, "Again")
    app.button(key="clear_dataset").click().run()
    assert app.chat_input[0].disabled and not app.session_state.agent_messages
    assert not app.session_state.chat_history and len(other.session_state.chat_history) == 2


def test_uploaded_csv_supplies_tool_evidence(model):
    app = loaded_app()
    app.file_uploader[0].upload("orders.csv", b"Revenue\n30\n12", "text/csv").run()
    model.responses = [
        AIMessage(content="", tool_calls=[
            call("aggregate_data", "total", operation="sum", column="Revenue")
        ]),
        AIMessage(content="Total revenue is 42."),
    ]
    ask(app, "Sum revenue")
    report = app.session_state.chat_history[-1]["validation"]
    assert report["matched_numbers"] == [42] and report["status"] == "numeric_match"


@pytest.mark.parametrize("aggregation", [None, "mean", "sum"])
def test_bar_matches_requested_totals_and_rejects_boundary(model, aggregation):
    model.responses = [
        AIMessage(content="", tool_calls=[
            call("generate_chart", "chart", chart_type="bar", x="Product", y="Revenue",
                 aggregation=aggregation, title="Unsupported USD cutoff")
        ]),
        AIMessage(content="Headphones are below $10,000. Laptop generated 90,000."),
    ]
    app = loaded_app()
    ask(app, "Generate an interactive bar chart of total revenue by product.")
    entry = app.session_state.chat_history[-1]
    trace = entry["charts"][0].data[0]
    assert len(trace.x) == 5
    assert dict(zip(trace.x, trace.y)) == {
        "Laptop": 225000, "Monitor": 75000, "Headphones": 10000, "Keyboard": 8400, "Mouse": 7500,
    }
    assert "below" not in entry["content"] and "Headphones sum Revenue: 10,000" in entry["content"]
    assert entry["validation"]["status"] == "numeric_match"
    assert any("aggregation=sum" in t.value for t in app.text)
    assert "USD" not in str(entry["charts"][0].layout.title.text)
    app.run()
    assert len(app.get("plotly_chart")) == 1 and len(model.prompts) == 2


@pytest.mark.parametrize("with_chart", [True, False])
def test_fresh_follow_up_analysis(model, with_chart):
    model.responses = [
        AIMessage(content="", tool_calls=[call("inspect_dataset", "inspect")]),
        AIMessage(content="10 rows and 7 columns"),
        AIMessage(content="Mouse had the highest revenue."),
        AIMessage(content="Demand caused the difference."),
        *([AIMessage(content="", tool_calls=[
            call("generate_chart", "extra", chart_type="bar", x="Product", y="Revenue",
                 aggregation="sum")
        ])] if with_chart else []),
        AIMessage(content="Its share was 99%."),
    ]
    app = loaded_app()
    for question in [
        "Describe the dataset.",
        "Which product generated the highest revenue?",
        "Why did Laptop generate the highest revenue?",
        "What is its contribution compared with other products?",
    ]:
        ask(app, question)
        entry = app.session_state.chat_history[-1]
        assert entry["validation"]["status"] == "numeric_match", entry
        assert entry["validation"]["evidence_count"] > 0
    history = app.session_state.chat_history
    assert "Laptop sum Revenue: 225,000" in history[3]["content"]
    assert "Laptop count Revenue: 3" in history[5]["content"]
    assert "Laptop mean Revenue: 75,000" in history[5]["content"]
    assert "Laptop Revenue share: 69.04%" in history[7]["content"]
    assert len([m for m in model.prompts[-1] if isinstance(m, HumanMessage)]) == 4


def test_currency_and_empty_results(model):
    app = loaded_app()
    model.responses = [
        AIMessage(content="", tool_calls=[call("aggregate_data", "a", operation="sum", column="Revenue")]),
        AIMessage(content="Total Revenue: $325,900"),
        AIMessage(content="", tool_calls=[call("filter_data", "f", column="Price", operator=">", value="90000")]),
        AIMessage(content="No matching records."),
    ]
    ask(app, "Sum revenue")
    entry = app.session_state.chat_history[-1]
    assert entry["currency_warning"] and "$" not in entry["content"]
    assert entry["validation"]["status"] == "numeric_match"
    ask(app, "Price over 90000")
    assert any("matched_rows=0" in t.value for t in app.text)
    assert "0 matched rows" in app.session_state.chat_history[-1]["content"]


def test_boundary_follow_up_and_explicit_currency(model):
    model.responses = [
        AIMessage(content="", tool_calls=[
            call("generate_chart", "bar", chart_type="bar", x="Product", y="Revenue")
        ]),
        AIMessage(content="Chart."),
        AIMessage(content="Headphones is below 10,000."),
        AIMessage(content="", tool_calls=[
            call("aggregate_data", "sum", column="Revenue", operation="sum")
        ]),
        AIMessage(content="Total Revenue: $325,900"),
    ]
    app = loaded_app()
    ask(app, "Generate an interactive bar chart of total revenue by product.")
    ask(app, "Explain the 10,000 boundary")
    entry = app.session_state.chat_history[-1]
    assert "below" not in entry["content"] and "Headphones sum Revenue: 10,000" in entry["content"]
    assert entry["validation"]["status"] == "numeric_match"
    ask(app, "Show total revenue in $")
    entry = app.session_state.chat_history[-1]
    assert not entry["currency_warning"] and "$325,900" in entry["content"]


def test_wrong_chart_values_fail_closed(model, monkeypatch):
    import dataset_tools
    from visualization import generate_chart

    def changed_figure(*args):
        fig = generate_chart(*args)
        fig.data[0].y = list(reversed(fig.data[0].y))
        return fig

    monkeypatch.setattr(dataset_tools, "build_chart", changed_figure)
    model.responses = [
        AIMessage(content="", tool_calls=[
            call("generate_chart", "bad", chart_type="bar", x="Product", y="Revenue")
        ]),
        AIMessage(content="Chart created."),
    ]
    app = loaded_app()
    app.chat_input[0].set_value("Generate a bar chart of total revenue by product.").run()
    assert "disagree" in app.error[0].value
    assert not app.get("plotly_chart")


@pytest.mark.parametrize("kind,expected", [
    (errors.ModelRateLimitError, "quota"), (errors.ModelTimeoutError, "timed out"),
    (errors.ModelAuthenticationError, "credentials"), (errors.ModelNotFoundError, "model"),
    (errors.ModelAPIError, "service"), (errors.ModelConnectionError, "connection"),
    (errors.OutputParserException, "process"),
])
def test_safe_provider_errors(kind, expected):
    message = failure_message(kind("private credential"))
    assert expected in message and "private" not in message


def test_invalid_input_and_tool_call(model):
    with pytest.raises(AnalysisError, match="Connect"):
        analyze(None, "Hello", [])
    app = loaded_app()
    with pytest.raises(AnalysisError, match="Enter a question"):
        analyze(app.session_state.df, "   ", [])
    model.responses = [AIMessage(content="", invalid_tool_calls=[
        {"name": "generate_chart", "args": "{", "id": "bad", "error": "private"}
    ])]
    app.chat_input[0].set_value("Plot price").run()
    assert "incomplete tool call" in app.error[0].value
    assert not app.session_state.agent_messages
