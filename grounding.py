"""Cross-check explicit grouped requests against the active dataset, turn by turn."""
import math
import re
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from dataset_tools import create_dataset_tools
from validator import extract_evidence, group_request


class AnalysisError(Exception):
    """Only application-authored messages may be displayed to the user."""


def _columns(df, request):
    if request:
        operation, measure, group = request
        names = {str(c).casefold(): c for c in df.columns}
        if measure in names and group in names:
            return operation, names[measure], names[group]


def requested_bar(df, question):
    if re.search(r"\bbar chart\b", question, re.I):
        return _columns(df, group_request(question))


def _ranking(question):
    match = re.fullmatch(
        r"which (.+?) (?:generated|had|has|produced) (?:the )?highest (?:total )?(.+?)\??",
        question.strip().casefold(),
    )
    if match:
        return "sum", match[2], match[1]


def _intent(df, question, history):
    text = question.casefold()
    if request := _ranking(text):
        return "leader", _columns(df, request)
    if re.search(r"\b(contribution|share|why|boundary|threshold)\b", text):
        for message in reversed(history):
            if isinstance(message, HumanMessage):
                request = _ranking(message.text) or group_request(message.text)
                if request and request[0] == "sum":
                    _, measure, group = request
                    if re.search(r"\b(boundary|threshold)\b", text):
                        return "boundary", _columns(df, request)
                    if measure in text or group in text or re.search(r"\b(its|it|that|this)\b", text):
                        if "highest" in text and "why" in text:
                            return "explain", _columns(df, request)
                        if "contribution" in text or "share" in text:
                            return "shares", _columns(df, request)
                if not re.search(r"\bwhy\b", message.text, re.I):
                    break
    return "comparison", _columns(df, group_request(question))


def _groups(df, turn, operation, measure, group):
    args = dict(group_column=group, value_column=measure, operation=operation)
    for item in extract_evidence(turn):
        data = item["data"]
        if item["tool"] == "group_and_compare" and all(data.get(k) == v for k, v in args.items()):
            return data

    # Preserve a real tool call and its result in the transcript. No prior
    # answer, chart title or value from the question is used as evidence.
    tool = next(t for t in create_dataset_tools(df) if t.name == "group_and_compare")
    call = dict(name=tool.name, args=args, id=uuid4().hex, type="tool_call")
    result = tool.invoke(call)
    turn[-1:-1] = [AIMessage(content="", tool_calls=[call]), result]
    evidence = extract_evidence([result])
    if not evidence:
        raise AnalysisError("Grouping failed. Check the column names and numerical values.")
    return evidence[0]["data"]


def _chart_matches(figure, rows, group, measure):
    trace = figure.data[0]
    return (trace.type == "bar" and len(trace.x) == len(trace.y) == len(rows)
            and all(x == row[group] and y == row[measure]
                    for x, y, row in zip(trace.x, trace.y, rows)))


def grounded_answer(df, question, history, turn, charts):
    """Return a factual replacement only for a recognized question or a chart."""
    intent, request = _intent(df, question, history)
    if charts:
        # Do not pass through ungrounded axis interpretations or model-supplied
        # titles. A chart is not itself analytical evidence.
        for figure in charts:
            figure.update_layout(title_text=None, margin_t=30)
        if intent == "comparison":
            if not request or len(charts) != 1 or charts[0].data[0].type != "bar":
                return "Explore the plotted values by hovering over the chart."
            intent = "chart"
    if not request:
        return None
    operation, measure, group = request
    data = _groups(df, turn, operation, measure, group)
    rows = data["records"]
    if not rows:
        raise AnalysisError("No groups were returned. Check the selected columns.")
    if intent == "comparison":
        return None
    if data["total_groups"] != len(rows) or group == measure:
        return "The grouped result is incomplete. Narrow the selection to compare individual groups."
    if (len(charts) == 1 and charts[0].data[0].type == "bar"
            and not _chart_matches(charts[0], rows, group, measure)):
        raise AnalysisError("Chart values disagree with the grouped results. Try a single grouped bar chart.")

    top = rows[0][group]
    if intent == "explain":
        if str(top).casefold() not in question.casefold():
            return "Please name the leading group to examine its results."
        lines = ["The totals reflect the number of non-missing observations and their average. "
                 "The data alone cannot establish a cause."]
        leaders = [row[group] for row in rows[:2]]
        for op in ("sum", "count", "mean"):
            result = _groups(df, turn, op, measure, group)
            for row in result["records"]:
                if row[group] in leaders:
                    lines.append(f"- {row[group]} {op} {measure}: {row[measure]:,}")
        return "\n".join(lines)
    if intent == "shares":
        shares = data.get("shares_percent")
        if not shares or not all(math.isfinite(v) for v in shares):
            return "A percentage contribution requires a finite, nonzero overall total."
        return "\n".join(f"- {r[group]} {measure} share: {v:.2f}%"
                         for r, v in zip(rows, shares))

    lines = []
    if intent == "leader":
        lines.append("Grouped totals, highest first")
    if intent in ("boundary", "chart"):
        lines.append("These are grouped values. Axis ticks do not define a cutoff.")
    lines.extend(f"- {r[group]} {operation} {measure}: {r[measure]:,}" for r in rows)
    return "\n".join(lines)
