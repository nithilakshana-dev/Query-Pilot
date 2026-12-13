"""Deterministic checks for explicit numerical claims, not semantic verification.

Values are compared exactly, except a fractional measurement can be rounded
half-up to the displayed decimal places. Counts, IDs and integer evidence
never use tolerances. Only explicit proportion/ratio units permit % scaling.
"""
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext

from langchain_core.messages import AIMessage, ToolMessage


# Consume dates and compound identifiers before looking for standalone numbers.
_TOKEN = re.compile(r"""
    (?P<skip>\b\d{1,4}([/-])\d{1,2}\2\d{1,4}\b
        |\b[a-z_]\w*[-_]\d+(?:[-_.]\w+)*\b
        |\b\d+(?:\.\d+){2,}\b)
    |(?<![\w.+-])(?<!\d,)
    (?P<number>[+-]?(?:
        (?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?
        |\.\d+)(?:[eE][+-]?\d+)?)
    (?!\w|[.,]\d|-\w)
    (?:\s*(?P<unit>%|percentage\s+points?\b|pp\b|percent(?:age)?\b))?
""", re.X | re.I)
_LABEL = re.compile(r"\b(25|50|75)%\s*(?:percentile\b|quartile\b|(?=[:=]))", re.I)
_BAD_GROUPING = re.compile(r"(?<![\w,])\d+(?:,\d+)+(?![\w,])")
_NONFINITE = re.compile(r"(?<!\w)[+-]?(?:nan|inf(?:inity)?|∞)(?!\w)", re.I)


def _tokens(text):
    for match in _TOKEN.finditer(text):
        if match["number"]:
            yield match


def _number(raw):
    try:
        number = Decimal(str(raw).replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def _public(number):
    # Preserve integer precision and fractional scale in the Python API.
    if number.as_tuple().exponent == 0:
        return int(number)
    return number


def extract_numbers(text):
    """Return unscaled magnitudes. Validation also keeps token spelling and unit."""
    return [_public(n) for token in _tokens(text)
            if (n := _number(token["number"])) is not None]


def collect_numbers(data):
    """Legacy inspection helper. Labels and booleans are not measurements."""
    if isinstance(data, dict):
        data = list(data.values())
    if isinstance(data, list):
        return [n for item in data for n in collect_numbers(item)]
    if type(data) in (int, float, Decimal) and _number(data) is not None:
        return [data]
    return []


def _tool_payload(content):
    """Decode a single result, never mine numbers from prose or mixed blocks."""
    if isinstance(content, list):
        if len(content) != 1:
            return None
        content = content[0]
        if isinstance(content, dict):
            if content.get("type") == "text":
                content = content.get("text")
            elif content.get("type") == "json":
                content = content.get("json")
            else:
                return None
    if isinstance(content, str):
        try:
            content = json.loads(content, parse_float=Decimal)
        except (ValueError, InvalidOperation):
            return None
    return content if isinstance(content, dict) else None


def extract_evidence(messages):
    """Retain successful JSON payloads and link calls to their original arguments."""
    calls = {}
    evidence = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("id"):
                    calls[call["id"]] = call
        if not isinstance(message, ToolMessage) or message.status != "success":
            continue
        data = _tool_payload(message.content)
        if not data or "error" in data:
            continue
        if data.get("status") in ("error", "failed") or data.get("success") is False:
            continue
        call = calls.get(message.tool_call_id, {})
        if message.name and call and message.name != call["name"]:
            continue
        name = message.name or call.get("name")
        if not name:
            continue
        evidence.append({
            "tool": name,
            "tool_call_id": message.tool_call_id,
            "args": call.get("args", {}),
            "data": data,
        })
    return evidence


@dataclass(frozen=True)
class Fact:
    tool: str
    call_id: str | None
    field: str
    value: Decimal
    column: str = ""
    operation: str = ""
    group: str = ""
    unit: str = ""
    metadata: bool = False


_OPS = {
    "sum": r"sum|total", "mean": r"mean|average|avg", "median": "median",
    "min": r"min(?:imum)?|lowest", "max": r"max(?:imum)?|highest",
    "std": r"std|standard deviation", "count": r"count",
    "nunique": r"unique|distinct|nunique|unique count|distinct count",
    "25%": "q25", "50%": "q50", "75%": "q75",
    "lower_bound": "lower bound", "upper_bound": "upper bound",
    "outlier_count": r"outliers?|outlier count", "missing": r"missing(?: values?)?",
}
_META = {
    "rows": r"rows?|records?", "total_rows": r"rows?|records?",
    "columns": r"columns?", "total_columns": r"columns?",
    "duplicate_rows": r"duplicates?|duplicate (?:rows?|records?)",
    "total_missing_values": r"missing values?", "missing_rows": r"missing rows?",
    "valid_rows": r"valid rows?|orders?", "matched_rows": r"matched rows?|matches",
    "returned_rows": "returned rows?", "total_groups": "groups?",
    "returned_groups": "returned groups?", "returned_values": "returned values?",
}
_FIELDS = {
    "inspect_dataset": ("rows", "columns", "duplicate_rows"),
    "check_data_quality": ("total_rows", "total_columns", "duplicate_rows", "total_missing_values"),
    "aggregate_data": ("valid_rows", "missing_rows"),
    "filter_data": ("matched_rows", "returned_rows"),
    "group_and_compare": ("total_groups", "returned_groups"),
    "unique_values": ("returned_values",),
}


def _facts(item):
    tool, data = item["tool"], item["data"]
    args = item.get("args") or {}

    def fact(field, value, column="", operation="", group="", unit="", metadata=False):
        if type(value) not in (int, float, Decimal):
            return
        n = _number(value)
        if n is None or not all(isinstance(s, str) for s in (column, operation, unit)):
            return
        if metadata or operation in ("count", "nunique", "missing", "outlier_count"):
            if n < 0 or n != n.to_integral_value():
                return
            unit = "count"
        yield Fact(tool, item.get("tool_call_id"), field, n, column, operation,
                   str(group), unit.lower(), metadata)

    if tool == "generate_chart":
        return
    if not isinstance(data, dict):
        if tool == "aggregate_data":
            yield from fact("result", data, unit=item.get("unit", ""))
        return

    col = data.get("column", args.get("column", ""))
    operation = data.get("operation", args.get("operation", ""))
    unit = data.get("unit", item.get("unit", ""))
    for key in _FIELDS.get(tool, ()):
        if key in data:
            yield from fact(key, data[key], metadata=True)

    if data.get("truncated") or item.get("truncated"):
        return
    if tool == "aggregate_data":
        if (isinstance(operation, str) and (not operation or operation in _OPS)
                and all(args.get(k, data[k]) == data[k] for k in ("column", "operation") if k in data)):
            yield from fact("result", data.get("result"), col, operation, unit=unit)
    elif tool in ("inspect_dataset", "check_data_quality"):
        missing = data.get("missing_values", data.get("missing_by_column"))
        if isinstance(missing, dict):
            for column, value in missing.items():
                yield from fact("missing_values", value, column, "missing")
    elif tool in ("numerical_summary", "detect_outliers"):
        for column, stats in data.items():
            if isinstance(stats, dict):
                for key in stats.keys() & _OPS.keys():
                    yield from fact(key, stats[key], column, key)
                if tool == "numerical_summary" and "50%" in stats:
                    yield from fact("50%", stats["50%"], column, "median")
    elif tool == "unique_values":
        yield from fact("unique_count", data.get("unique_count"), col, "nunique")
        values = data.get("values")
        if isinstance(values, list) and data.get("unique_count", len(values)) == len(values):
            for value in values:
                yield from fact("values", value, col, "member")
    elif tool in ("group_and_compare", "filter_data", "sort_data"):
        rows = data.get("records")
        if not isinstance(rows, list):
            return
        if tool == "group_and_compare":
            if any(data.get(k, len(rows)) != len(rows) for k in ("total_groups", "returned_groups")):
                return
            if any(args[k] != data[k] for k in ("group_column", "value_column", "operation")
                   if k in args and k in data):
                return
        group = data.get("group_column", args.get("group_column"))
        measure = data.get("value_column", args.get("value_column"))
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                continue
            if tool == "group_and_compare":
                if not all(isinstance(k, str) for k in (group, measure, operation)):
                    continue
                if operation not in _OPS or row.get(group) in (None, ""):
                    continue
                key = measure if group != measure else f"{measure}_{operation}"
                yield from fact(key, row.get(key), measure, operation, row[group], unit)
            else:
                # A returned row is evidence for its own cells, never a global aggregate.
                for column, value in row.items():
                    yield from fact(column, value, column, "cell", str(index))


def _mentions(text, label):
    return re.search(r"(?<!\w)" + re.escape(label.casefold()) + r"(?!\w)", text)


def _fits(context, fact):
    """Accept a small vocabulary of explicit claims. Unknown qualifiers need review."""
    if fact.metadata:
        label = _META[fact.field]
        if fact.field in ("rows", "columns", "total_rows", "total_columns"):
            context = re.sub(r"^(?:this |your )?(?:dataset|data set|file) "
                             r"(?:contains|has|consists of|includes|comprises|with) ", "", context)
            context = context.removesuffix(" of data")
        return bool(re.fullmatch(rf"(?:total )?(?:{label})", context))
    if not context:
        return fact.field == "result" and not fact.group

    if fact.group:
        group = ("row " if fact.operation == "cell" else "") + fact.group.casefold()
        found = _mentions(context, group)
        if not found:
            return False
        context = context[:found.start()] + " " + context[found.end():]

    column = _mentions(context, fact.column) if fact.column else None
    if column:
        context = context[:column.start()] + " " + context[column.end():]
    elif not fact.group and fact.column and context not in ("ratio", "proportion"):
        return False

    context = re.sub(r"\b(?:of|for|in|on|the|by|has|with|was|is|are)\b", " ", context)
    context = " ".join(context.split())
    if fact.operation == "member":
        return column and context in ("includes", "contains")
    if fact.operation == "cell":
        return column and not context
    if fact.operation.endswith("%") and not context:
        return False
    if not context:
        return (column or fact.group) and fact.operation in ("", "sum", "mean", "median", "min", "max")
    if fact.unit in ("ratio", "proportion", "%", "percentage", "percent") and context in ("ratio", "proportion"):
        return True
    return bool(fact.operation and re.fullmatch(_OPS[fact.operation], context))


def _matches(token, fact, context):
    claim, actual = _number(token["number"]), fact.value
    if claim is None:
        return False
    suffix = (token["unit"] or "").lower()
    points = suffix == "pp" or "point" in suffix
    unit = fact.unit.replace("_", " ")
    shift = 0
    if points or unit in ("pp", "percentage point", "percentage points"):
        if not (points and unit in ("pp", "percentage point", "percentage points")):
            return False
    elif suffix:
        if unit in ("ratio", "proportion"):
            shift = 2
        elif unit not in ("%", "percent", "percentage"):
            return False
    elif unit in ("%", "percent", "percentage"):
        if not re.search(r"\b(?:ratio|proportion)\b", context):
            return False
        shift = -2

    if shift:
        # Adjust the exponent directly, without rounding long decimals.
        sign, digits, exponent = actual.as_tuple()
        try:
            actual = Decimal((sign, digits, exponent + shift))
        except InvalidOperation:
            return False

    if claim == actual:
        return True
    if (unit in ("count", "id", "identifier") or re.search(r"(?:^|[ _])id$", fact.column, re.I)
            or actual == actual.to_integral_value() or claim.as_tuple().exponent >= 0):
        return False
    try:
        with localcontext() as ctx:
            ctx.prec = max(28, len(claim.as_tuple().digits) + 2)
            return actual.quantize(claim, rounding=ROUND_HALF_UP) == claim
    except InvalidOperation:
        return False


_SPLIT = re.compile(r"(?:[,;]\s+|[;\n]|(?<!\d),|\.\s+|\b(?:and|across|while|but)\b)", re.I)


def _claim_lines(answer, evidence):
    """Restore labels shared by Markdown cells and by statistics in one list."""
    groups = set()
    columns = set()
    for item in evidence:
        data = item["data"]
        if not isinstance(data, dict):
            continue
        if item["tool"] == "group_and_compare":
            group = data.get("group_column", item.get("args", {}).get("group_column"))
            if isinstance(group, str):
                groups.add(group.casefold())
        elif item["tool"] == "numerical_summary":
            columns.update(k.casefold() for k in data if isinstance(k, str))

    headers = None
    for line in answer.splitlines():
        line = re.sub(r"^\s*[-*•+]\s+(?=[^\d\s])", "", line).strip()
        line = line.replace("**", "").replace("`", "")
        if "|" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            if headers and len(cells) == len(headers):
                # Keep the row label AND the measure. A matching value in a
                # different row or under another heading is not proof.
                for label, value in zip(headers[1:], cells[1:]):
                    yield f"{cells[0]} {label} {value}"
                continue
            key = cells[0].casefold()
            if (len(cells) > 1 and not any(_tokens(line))
                    and (groups == {key} or (columns and key in ("column", "statistic", "metric")))):
                headers = cells
                continue
        headers = None
        # A label only scopes a list of statistics, never an unrelated
        # measurement or the next sentence.
        for sentence in re.split(r"\.\s+", line):
            shared = None
            for clause in _SPLIT.split(sentence):
                label, sep, body = clause.partition(":")
                if sep and label.strip().casefold() in columns:
                    shared = label
                    clause = body
                elif shared and not re.match(
                    r"^(?:min(?:imum)?|max(?:imum)?|mean|average|median|std|count)\b",
                    clause.strip(), re.I
                ):
                    shared = None
                yield f"{shared} {clause}" if shared else clause


def _claims(answer, evidence):
    # Percentile labels are selectors. They cannot prove a numerical measurement.
    text = _LABEL.sub(r"q\1", "\n".join(_claim_lines(answer, evidence)))
    text = re.sub(r"\b(25|50|75)th percentile\b", r"q\1", text, flags=re.I)
    text = re.sub(r"\b(?:returned )?row (\d+)\b", r"row_\1", text, flags=re.I)
    for clause in _SPLIT.split(text):
        tokens = list(_tokens(clause))
        for token in tokens:
            context = clause[:token.start()] + " " + clause[token.end():]
            context = re.sub(r"\brow_(\d+)\b", r"row \1", context, flags=re.I)
            context = re.sub(r"[:=*?!.]", " ", context.casefold())
            context = re.sub(r"\b(?:the|there|is|are|was|were|equals|approximately)\b", " ", context)
            yield token, " ".join(context.split()), len(tokens) > 1


def validate_result(answer, evidence):
    evidence = [
        item for item in evidence
        if isinstance(item, dict) and item.get("tool") and "data" in item
        and item.get("status") not in ("error", "failed") and isinstance(item.get("args", {}), dict)
        and not (isinstance(item["data"], dict) and (
            "error" in item["data"] or item["data"].get("success") is False
            or item["data"].get("status") in ("error", "failed")
        ))
    ]
    facts = [fact for item in evidence for fact in _facts(item)]
    matched, unmatched = [], []
    for token, context, ambiguous in _claims(answer, evidence):
        candidates = [fact for fact in facts if _fits(context, fact)]
        # Resolve context before testing the number. Never cherry-pick a matching call.
        identities = {(f.column, f.operation, f.group, f.unit, f.value) for f in candidates}
        ok = (not ambiguous and len(identities) == 1
              and all(_matches(token, f, context) for f in candidates))
        value = _number(token["number"])
        (matched if ok else unmatched).append(_public(value) if value is not None else token[0])
    unmatched.extend(m.group() for m in _NONFINITE.finditer(answer))
    unmatched.extend(m.group() for m in _BAD_GROUPING.finditer(answer)
                     if not _TOKEN.fullmatch(m.group()))
    if not evidence:
        status = "no_evidence"
    elif unmatched:
        status = "needs_review"
    elif matched:
        status = "numeric_match"
    else:
        status = "not_applicable"
    return {
        "status": status,
        "tools_used": [item["tool"] for item in evidence],
        "matched_numbers": matched,
        "unmatched_numbers": unmatched,
        "evidence_count": len(evidence),
    }
