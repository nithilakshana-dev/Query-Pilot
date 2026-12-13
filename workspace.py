"""Session-local conversation and per-answer evidence for the AI Workspace."""

import re

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from session_manager import clear_conversation
from validator import extract_evidence, validate_result


def analyze(df, question, history):
    # Delay provider initialization until the user submits a question.
    from agent import get_agent

    charts = []
    messages = [*history, HumanMessage(content=question)]
    result = get_agent(df, charts).invoke(
        {"messages": messages}, config={"recursion_limit": 20}
    )
    conversation = result["messages"]
    # The graph returns the complete transcript. Never reuse old evidence.
    turn = conversation[len(messages):]
    if not turn or not isinstance(turn[-1], AIMessage) or turn[-1].tool_calls:
        raise ValueError("Incomplete agent response")

    evidence = extract_evidence(turn)
    successful = {item["tool_call_id"] for item in evidence}
    activity = []
    failed = False
    chart_calls = set()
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
    chart_error = chart_calls != chart_results or len(chart_results) != len(charts)
    if chart_error or (original and not answer and not charts):
        # A model can claim success even after a failed tool call.
        answer = "Some charts could not be generated. Check the chart type and column names."
        chart_error = True
        if len(chart_results) != len(charts):
            charts = []
    elif not answer and charts:
        answer = "Explore the interactive charts below."
    elif not answer:
        raise ValueError("Empty agent response")
    if answer != original:
        conversation = [*conversation[:-1], AIMessage(content=answer)]

    return conversation, {
        "role": "assistant", "content": answer, "activity": activity,
        "charts": charts, "failed": failed or chart_error,
        "validation": validate_result(answer, evidence),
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
        if entry["failed"]:
            st.warning("A tool failed. Check the activity log before relying on this answer.")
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
    if df is None or not prompt or not prompt.strip():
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
            except Exception:
                # Provider exceptions may contain credentials or private dataset values.
                response = {
                    "role": "assistant",
                    "error": "Analysis failed. Check your Gemini configuration or try again later.",
                }
            else:
                state.agent_messages = conversation
    state.chat_history.extend([user, response])
    st.rerun()
