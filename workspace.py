"""Session-local conversation and per-answer evidence for the AI Workspace."""

import re
from decimal import Decimal

import streamlit as st
from langchain_core import exceptions as errors
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from session_manager import clear_conversation
from grounding import AnalysisError, grounded_answer, requested_bar
from validator import extract_evidence, validate_result


def failure_message(error):
    """Map provider errors to safe guidance without exposing request details."""
    if isinstance(error, AnalysisError):
        return str(error)
    if isinstance(error, (TimeoutError, errors.ModelTimeoutError)):
        return "Gemini timed out. Retry with a shorter question."
    if isinstance(error, (ConnectionError, errors.ModelConnectionError)):
        return "Could not reach Gemini. Check the connection and retry."
    if isinstance(error, errors.ModelRateLimitError):
        return "Gemini rate limit reached. Wait before retrying or check the project quota."
    if isinstance(error, errors.ModelNotFoundError):
        return "The configured Gemini model is unavailable. Check model access and availability."
    if isinstance(error, (errors.ModelAuthenticationError, errors.ModelPermissionDeniedError)) or (
        isinstance(error, KeyError) and error.args == ("GOOGLE_API_KEY",)
    ):
        return "Gemini access failed. Check the configured credentials and project permissions."
    if isinstance(error, errors.ContextOverflowError):
        return "The conversation is too long. Start a new conversation and narrow the question."
    if isinstance(error, (errors.ModelInvalidRequestError, errors.OutputParserException)):
        return "Gemini could not process the request. Rephrase it using exact column names."
    if isinstance(error, errors.ModelAPIError):
        return "Gemini service error. Retry later or check service availability."
    return "Analysis failed. Try a simpler question or check Gemini configuration."


def _currency(text, question):
    unsupported = False

    def replace(match):
        nonlocal unsupported
        if match[0].casefold() in question.casefold():
            return match[0]
        unsupported = True
        return ""

    cleaned = re.sub(r"[$€£₹¥]|\b(?:USD|INR|EUR|GBP|JPY|dollars?|rupees?|euros?)\b",
                     replace, text, flags=re.I)
    return cleaned, unsupported


def analyze(df, question, history):
    if df is None or df.empty:
        raise AnalysisError("Connect a dataset containing records before asking a question.")
    if not question.strip():
        raise AnalysisError("Enter a question about the active dataset.")
    # Delay provider initialization until the user submits a question.
    from agent import get_agent

    charts = []
    messages = [*history, HumanMessage(content=question)]
    bar = requested_bar(df, question)
    result = get_agent(df, charts, bar_request=bar).invoke(
        {"messages": messages}, config={"recursion_limit": 20}
    )
    conversation = result.get("messages", [])
    # The graph returns the complete transcript. Never reuse old evidence.
    turn = conversation[len(messages):]
    if not turn or not isinstance(turn[-1], AIMessage):
        raise AnalysisError("No complete response arrived. Retry with a narrower question.")
    if turn[-1].tool_calls or turn[-1].invalid_tool_calls:
        raise AnalysisError("Gemini returned an incomplete tool call. Retry with exact column names.")

    replacement = grounded_answer(df, question, history, turn, charts)
    conversation = [*conversation[:len(messages)], *turn]

    evidence = extract_evidence(turn)
    successful = {item["tool_call_id"] for item in evidence}
    activity = []
    details = []
    failed = False
    chart_calls = set()
    for item in evidence:
        data = item["data"]
        fields = ("chart_type", "x", "y", "aggregation", "group_column", "value_column",
                  "column", "operation", "result", "total_groups", "matched_rows", "unique_count")
        values = [f"{key}={data[key]}" for key in fields
                  if isinstance(data.get(key), (str, int, float, Decimal)) and data[key] != ""]
        if values:
            details.append(f"{item['tool']} · " + ", ".join(values))
    for message in turn:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                activity.append(f"Selected · {call['name']}")
                if call["name"] == "generate_chart":
                    chart_calls.add(call["id"])
        elif isinstance(message, ToolMessage):
            ok = message.tool_call_id in successful
            failed |= not ok
            label = "Completed" if ok else "Failed"
            activity.append(f"{label} · {message.name or 'tool'}")

    original = turn[-1].text.strip()
    # Some model answers contain an empty Markdown diagram in place of a chart.
    answer = re.sub(r"(?im)^[ \t]*(?:```svg\s*```|`?svg`?)[ \t]*$", "", original).strip()
    chart_results = {
        item["tool_call_id"] for item in evidence
        if item["tool"] == "generate_chart" and item["data"].get("status") == "success"
    }
    missing_bar = bar is not None and not any(fig.data[0].type == "bar" for fig in charts)
    chart_error = chart_calls != chart_results or len(chart_results) != len(charts) or missing_bar
    if chart_error or (original and not answer and not charts):
        # A model can claim success even after a failed tool call.
        answer = "Some charts could not be generated. Check the chart type and column names."
        chart_error = True
        if len(chart_results) != len(charts) or missing_bar:
            charts = []
    elif replacement:
        answer = replacement
    elif evidence and all(item["tool"] == "filter_data" and item["data"].get("matched_rows") == 0
                          for item in evidence):
        answer = "0 matched rows. Try a broader filter."
    elif failed and not answer:
        answer = "No result was returned. Check the requested columns and operation."
    elif not answer:
        raise AnalysisError("Gemini returned no text. Rephrase the question or start a new conversation.")
    answer, currency_warning = _currency(answer, question)
    if answer != original:
        conversation = [*conversation[:-1], AIMessage(content=answer)]

    return conversation, {
        "role": "assistant", "content": answer, "activity": activity,
        "details": details, "currency_warning": currency_warning,
        "charts": charts, "failed": failed or chart_error,
        "validation": validate_result(answer, evidence, question=question),
    }


def render_message(entry, index):
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            st.text(entry["content"])
            return
        if "error" in entry:
            st.error(entry["error"])
            st.caption("Evidence check · No answer was available to validate.")
            return

        if entry["activity"]:
            with st.expander("Agent activity", expanded=entry["failed"]):
                for event in entry["activity"]:
                    st.text(event)
                for detail in entry.get("details", []):
                    st.text(detail)
        if entry["failed"]:
            st.warning("A tool failed. Check the activity log, column names and requested operation.")
        if entry.get("currency_warning"):
            st.warning("Currency was not established. Values are shown in the dataset’s original units.")
        st.markdown(entry["content"])
        for number, figure in enumerate(entry["charts"]):
            st.caption(f"Interactive chart · {figure.layout.title.text or 'Dataset analysis'}")
            st.plotly_chart(
                figure, key=f"answer_{index}_chart_{number}", width="stretch",
                alt=figure.layout.title.text or "Chart for this question",
            )

        report = entry["validation"]
        labels = {
            "numeric_match": "Numbers matched tool evidence. Other claims remain unchecked.",
            "needs_review": "Review required. Some numbers lack a clear evidence match.",
            "no_evidence": "No successful tool evidence for this answer.",
            "not_applicable": "No supported numerical claims detected.",
        }
        st.caption(f"Evidence check · {labels[report['status']]}")
        if report["unmatched_numbers"]:
            values = ", ".join(map(str, report["unmatched_numbers"]))
            st.warning(f"Unmatched numbers · {values}")


def render_chat(df):
    state = st.session_state
    if df is not None:
        st.button("New conversation", key="new_conversation", icon=":material/add_comment:",
                  on_click=clear_conversation, disabled=not state.chat_history)
        if not state.chat_history:
            st.caption("Ask about trends, compare groups or request a chart. "
                       "Gemini receives your questions and the tool results used for analysis.")

    for index, entry in enumerate(state.chat_history):
        render_message(entry, index)

    replies = st.container()
    prompt = st.chat_input(
        "Ask QueryPilot about your dataset", key="workspace_question",
        disabled=df is None, submit_mode="disable",
    )
    if df is None or not prompt:
        return
    if not prompt.strip():
        st.warning("Enter a question about the active dataset.")
        return

    question = prompt.strip()
    user = {"role": "user", "content": question}
    with replies:
        render_message(user, len(state.chat_history))
        with st.spinner("Analyzing your dataset…"):
            try:
                conversation, response = analyze(df, question, state.agent_messages)
            except GraphRecursionError:
                response = {
                    "role": "assistant",
                    "error": "Execution limit reached. Try a narrower question.",
                }
            except Exception as error:
                # Provider exceptions may contain credentials or private dataset values.
                response = {
                    "role": "assistant",
                    "error": failure_message(error),
                }
            else:
                state.agent_messages = conversation
    state.chat_history.extend([user, response])
    st.rerun()
