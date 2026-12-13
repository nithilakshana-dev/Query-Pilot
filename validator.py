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


_ORDERED = re.compile(r"^[ \t]*\d{1,9}[.)][ \t]+(?=\S)", re.M)


def extract_numbers(text):
    """Return unscaled magnitudes. Validation also keeps token spelling and unit."""
    return [_public(n) for token in _tokens(_ORDERED.sub("", text))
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


def _failed(data):
    return ("error" in data or data.get("status") in ("error", "failed")
            or data.get("success") is False)


def _tool_payload(content, tool):
    """Decode a single result, never mine numbers from prose or mixed blocks."""
    if isinstance(content, list) and len(content) == 1:
        content = content[0]
        if isinstance(content, dict):
            if _failed(content):
                return None
            if content.get("type") == "text":
                content = content.get("text")
            elif content.get("type") == "json":
                content = content.get("json")
            elif tool == "group_and_compare" and "records" not in content:
                content = [content]
    if isinstance(content, str):
        try:
            content = json.loads(content, parse_float=Decimal)
        except (ValueError, InvalidOperation):
            return None
    if isinstance(content, list) and tool == "group_and_compare":
        content = {"records": content}
    if not isinstance(content, dict) or _failed(content):
        return None
    if tool == "group_and_compare":
        rows = content.get("records")
        if not isinstance(rows, list) or any(not isinstance(r, dict) or _failed(r) for r in rows):
            return None
    return content


def extract_evidence(messages):
    """Retain successful JSON payloads and link calls to their original arguments."""
    calls = {}
    evidence = []
    seen = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("id"):
                    calls[call["id"]] = call
        if not isinstance(message, ToolMessage) or message.status != "success":
            continue
        call = calls.get(message.tool_call_id, {})
        if message.name and call and message.name != call["name"]:
            continue
        name = message.name or call.get("name")
        data = _tool_payload(message.content, name)
        if not name or not data:
            continue
        item = {
            "tool": name,
            "tool_call_id": message.tool_call_id,
            "args": call.get("args", {}),
            "data": data,
        }
        # Ignore exact replays, but retain conflicting results for ambiguity checks.
        if seen.get(message.tool_call_id) != item:
            evidence.append(item)
            seen[message.tool_call_id] = item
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
    group_column: str = ""


_OPS = {
    "sum": r"sum|total", "mean": r"mean|average|avg", "median": "median",
    "min": r"min(?:imum)?|lowest", "max": r"max(?:imum)?|highest",
    "std": r"std|standard deviation", "count": r"count",
    "nunique": r"unique|distinct|nunique|unique count|distinct count",
    "25%": r"q25|q1|first quartile|1st quartile|lower quartile",
    "50%": r"q50|q2|second quartile|2nd quartile",
    "75%": r"q75|q3|third quartile|3rd quartile|upper quartile",
    "lower_bound": "lower bound", "upper_bound": "upper bound",
    "outlier_count": r"outliers?|outlier count", "missing": r"missing(?: values?)?",
}
_META = {
    "rows": r"rows?|records?", "total_rows": r"rows?|records?",
    "columns": r"columns?|features?", "total_columns": r"columns?|features?",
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

    def fact(field, value, column="", operation="", group="", unit="", metadata=False,
             group_column=""):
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
                   str(group), unit.lower(), metadata, group_column)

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
        counts = data.get("unique_counts")
        if isinstance(counts, dict):
            for column, value in counts.items():
                yield from fact("unique_counts", value, column, "nunique")
        missing = data.get("missing_values", data.get("missing_by_column"))
        if isinstance(missing, dict):
            for column, value in missing.items():
                yield from fact("missing_values", value, column, "missing")
    elif tool in ("numerical_summary", "detect_outliers"):
        for column, stats in data.items():
            if isinstance(stats, dict) and not _failed(stats):
                for key in stats.keys() & _OPS.keys():
                    yield from fact(key, stats[key], column, key)
                if tool == "numerical_summary" and "50%" in stats:
                    yield from fact("50%", stats["50%"], column, "median")
    elif tool == "unique_values":
        if not col or args.get("column", col) != col:
            return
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
                yield from fact(key, row.get(key), measure, operation, row[group], unit,
                                group_column=group)
                shares = data.get("shares_percent")
                if (operation == "sum" and isinstance(shares, list)
                        and len(shares) == len(rows) and key in row):
                    yield from fact("shares_percent", shares[index - 1], measure, "share",
                                    row[group], "percent", group_column=group)
            else:
                # A returned row is evidence for its own cells, never a global aggregate.
                for column, value in row.items():
                    yield from fact(column, value, column, "cell", str(index))


def _mentions(text, label):
    return re.search(r"(?<!\w)" + re.escape(label.casefold()) + r"(?!\w)", text)


def _plural(name):
    return name[:-1] + "ies" if name.endswith("y") else name + "s"


def _fits(context, fact, requested=None):
    """Accept a small vocabulary of explicit claims. Unknown qualifiers need review."""
    if fact.metadata:
        label = _META[fact.field]
        if fact.field in ("rows", "columns", "total_rows", "total_columns"):
            context = re.sub(r"^(?:this |your )?(?:dataset|data set|file) "
                             r"(?:contains|has|consists of|includes|comprises|with) ", "", context)
            context = context.removesuffix(" of data")
            context = context.removeprefix("dataset dimensions ")
            context = context.removeprefix("number of ")
        return bool(re.fullmatch(rf"(?:total )?(?:{label})", context))
    if not context:
        return fact.field == "result" and not fact.group

    if fact.group:
        if fact.group_column:
            context = context.removesuffix(" by " + fact.group_column.casefold())
        group = ("row " if fact.operation == "cell" else "") + fact.group.casefold()
        found = _mentions(context, group)
        if not found:
            return False
        context = context[:found.start()] + " " + context[found.end():]
        if requested and fact.group_column and not context.strip():
            return True

    column = _mentions(context, fact.column) if fact.column else None
    if not column and fact.column and fact.operation in ("nunique", "count"):
        name = fact.column.casefold()
        column = _mentions(context, _plural(name))
    if column:
        context = context[:column.start()] + " " + context[column.end():]
    elif not fact.group and fact.column and context not in ("ratio", "proportion"):
        return False

    context = re.sub(r"\b(?:of|for|in|on|the|by|has|with|was|is|are)\b", " ", context)
    context = " ".join(context.split())
    if fact.operation == "nunique" and column:
        return bool(re.fullmatch(r"(?:number )?(?:unique|distinct|nunique)(?: values?| count)?", context))
    if fact.operation == "member":
        return column and context in ("includes", "contains")
    if fact.operation == "share":
        return context in ("share", "contribution")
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


_STAT = re.compile(
    r"^(?:min(?:imum)?|max(?:imum)?|mean|average|avg|median|std|standard deviation|"
    r"count|range|q[123]|(?:first|second|third|lower|upper|1st|2nd|3rd) quartile|"
    r"missing(?: values?)?|(?:25|50|75)th percentile|nunique|(?:unique|distinct)(?: values?)?)\b"
    r"|^(?:25|50|75)%(?=\s*[:=])", re.I
)


def _plain_line(line):
    line = _ORDERED.sub("", line).strip()
    line = re.sub(r"^(?:[-*•+]|#{1,6})\s+", "", line)
    line = line.replace("**", "").replace("`", "")
    line = re.sub(r"(?<!\w)(\*|__?)(\S.*?)\1(?!\w)", r"\2", line)
    line = re.sub(r"[$€£₹¥]\s*(?=[+-]?(?:\d|\.\d))", "", line)
    return line.replace("→", ":").replace("->", ":").strip()


def _range_claims(line):
    """Expand only an explicit two-endpoint range, keeping endpoint order."""
    match = re.fullmatch(
        r"(.*?)\branges?\b\s*(?:of\s+|from\s+|[:=]\s*)?"
        r"(.+?)\s*(?:\bto\b|[–—-])\s*(.+?)\.?", line, re.I
    )
    if match:
        column, low, high = match.groups()
        endpoints = [_TOKEN.fullmatch(v) for v in (low, high)]
        if all(token and token["number"] for token in endpoints):
            return [f"{column} minimum {low}", f"{column} maximum {high}"]
    return [line]


def _type_matches(actual, label):
    """Handle human-readable names only for compatible inspected dtypes."""
    if not actual:
        return False
    if label == actual:
        return True
    if re.fullmatch(r"u?int(?:8|16|32|64)", actual):
        return label in ("int", "integer", "numeric", "numerical")
    if re.fullmatch(r"float(?:16|32|64)", actual):
        return label in ("float", "numeric", "numerical")
    return actual in ("str", "string") and label in ("str", "string", "text")


def _description_lines(answer, columns):
    """Keep consecutive key/value fields with their explicit column heading."""
    pending = None
    for raw in answer.splitlines():
        line = _plain_line(raw)
        if pending is not None:
            key = re.match(r"^([\w ]+?|(?:25|50|75)%)\s*[:=]", line)
            if key and not pending.endswith((".", "!", "?")) and key[1].casefold() not in columns and (
                key[1].casefold() in ("dtype", "values", "statistics")
                or _STAT.match(key[1].replace("_", " ") + ":")
            ):
                pending += (" " if pending.endswith((":", ",", ";")) else ", ") + line
                continue
            yield pending
            pending = None
        label, sep, body = line.partition(":")
        body = body.strip()
        if sep and label.strip().casefold() in columns and (
            not body or _STAT.match(body.replace("_", " "))
            or re.match(r"(?:dtype|statistics)\s*[:=]|[a-z]\w*\s*(?:[,;]|$)", body, re.I)
        ):
            pending = line
        else:
            yield line
    if pending is not None:
        yield pending


_COUNT_EXAMPLES = re.compile(
    r"(?P<label>\b(?:unique|distinct) values?|"
    r"\b(?:(?:unique|distinct) count|nunique)\s*[:=]\s*\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:,\s*values\s*[:=])?\s*\((?P<names>[^()]*)\)", re.I
)


def _normalize_fields(line, examples):
    """Keep the count, stripping only examples supported by this column's tool result."""
    line = re.sub(r"\b(unique|distinct)_count\b(?=\s*[:=])", r"\1 count", line, flags=re.I)
    line = re.sub(r",(?=(?:[a-z_][\w ]*|(?:25|50|75)%)\s*[:=])", ", ", line, flags=re.I)
    column = line.partition(":")[0].strip().casefold()
    known = examples.get(column, ())

    def checked_label(match):
        names = match["names"].casefold()
        members = re.split(r",\s*(?:and )?|\s+and\s+", names)
        if not any(_tokens(names)) and all(v.strip() in known for v in members):
            return match["label"]
        # Keep unsupported examples attached to the count for review.
        return f"{match['label']} ({names})"

    return _COUNT_EXAMPLES.sub(checked_label, line)


def _claim_lines(answer, evidence):
    """Restore labels shared by Markdown cells and by statistics in one list."""
    groups = set()
    columns = set()
    examples = {}
    types = {}
    for item in evidence:
        data = item["data"]
        if not isinstance(data, dict):
            continue
        if item["tool"] == "inspect_dataset" and isinstance(data.get("data_types"), dict):
            types.update({k.casefold(): v.casefold() for k, v in data["data_types"].items()
                          if isinstance(k, str) and isinstance(v, str)})
            columns.update(types)
        elif item["tool"] == "group_and_compare":
            group = data.get("group_column", item.get("args", {}).get("group_column"))
            if isinstance(group, str):
                groups.add(group.casefold())
        elif item["tool"] == "numerical_summary":
            columns.update(k.casefold() for k in data if isinstance(k, str))
        elif item["tool"] in ("unique_values", "aggregate_data"):
            column = data.get("column", item.get("args", {}).get("column"))
            if isinstance(column, str):
                columns.add(column.casefold())
                if item["tool"] == "unique_values" and isinstance(data.get("values"), list):
                    examples[column.casefold()] = {str(v).casefold() for v in data["values"]}

    headers = None
    section = None
    group_heading = None
    for line in _description_lines(answer, columns):
        if not line:
            headers = None
            continue
        # Both "Price: int64, Statistics: ..." and "Price: int64 (...)"
        # require a compatible type from the current inspection.
        typed = (re.fullmatch(r"([^:]+?)\s*:\s*(?:dtype\s*[:=]\s*)?([a-z]\w*)\s*[,;]\s*(.+)", line, re.I)
                 or re.fullmatch(r"(.+?)\s*:\s*(\w+)\s*\((.*)\)\.?", line))
        if typed:
            if not _type_matches(types.get(typed[1].casefold()), typed[2].casefold()):
                # Never reattach a conflicting or unverified type to later statistics.
                section = headers = group_heading = None
                yield line
                continue
            line = f"{typed[1]}: {typed[3]}"
        line = _normalize_fields(line, examples)
        heading = line.rstrip(":").strip()
        prefix, paren, details = line.partition("(")
        if paren and prefix.strip().casefold() in columns and details.endswith(")"):
            line = f"{prefix.strip()}: {details[:-1]}"
        if groups and not any(_tokens(heading)) and group_request(heading):
            group_heading = heading
            section = headers = None
            continue
        if group_heading:
            label, sep, value = line.partition(":")
            if sep and _TOKEN.fullmatch(value.strip().removesuffix(".")):
                yield f"{label} {group_heading} {value}"
                continue
            group_heading = None
        if heading.casefold() in columns and not any(_tokens(heading)):
            section = heading
            headers = None
            continue
        if section and (_STAT.match(line) or re.match(r"[\d,]+\s+(unique|distinct)\b", line, re.I)):
            line = f"{section}: {line}"
        else:
            section = None
        if "|" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            if headers and len(cells) == len(headers):
                # Keep the row label AND the measure. A matching value in a
                # different row or under another heading is not proof.
                for label, value in zip(headers[1:], cells[1:]):
                    yield from _range_claims(f"{cells[0]} {label} {value}")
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
                new_column = bool(sep) and label.strip().casefold() in columns
                if new_column:
                    shared = label.strip()
                    clause = body
                # A nested Statistics: heading introduces fields of the same
                # column. Unrecognized fields must still end the shared scope.
                if shared:
                    clause = re.sub(r"^\s*statistics\s*:\s*", "", clause, flags=re.I)
                    if not new_column and not _STAT.match(clause.strip()):
                        shared = None
                if shared and _mentions(clause.casefold(), _plural(shared.casefold())):
                    # "Product: 5 unique products" already names the scoped field.
                    yield clause
                else:
                    yield from _range_claims(f"{shared} {clause.strip()}" if shared else clause)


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


def _successful_items(items):
    for item in items:
        if (not isinstance(item, dict) or not item.get("tool") or _failed(item)
                or "data" not in item or not isinstance(item.get("args", {}), dict)):
            continue
        data = item["data"]
        if isinstance(data, (dict, list, str)):
            data = _tool_payload(data, item["tool"])
            if not data:
                continue
            item = {**item, "data": data}
        yield item


def group_request(question):
    """A question can constrain abbreviated answers, never supply a value."""
    match = re.search(
        r"\b(total|sum|average|avg|mean|median|minimum|min|maximum|max|count|"
        r"standard deviation|std|distinct count) (?:of )?([\w ]+?) by ([\w ]+)[.?!]*$",
        question.strip().casefold()
    )
    if match:
        label, measure, group = match.groups()
        operation = next(key for key, pattern in _OPS.items() if re.fullmatch(pattern, label))
        return operation, measure.strip(), group.strip()


def validate_result(answer, evidence, *, question=""):
    evidence = list(_successful_items(evidence))
    requested = group_request(question)
    facts = [fact for item in evidence for fact in _facts(item)]
    if requested:
        facts = [f for f in facts if not f.group_column or
                 (f.operation, f.column.casefold(), f.group_column.casefold()) == requested]
    matched, unmatched = [], []
    for token, context, ambiguous in _claims(answer, evidence):
        candidates = [fact for fact in facts if _fits(context, fact, requested)]
        # Resolve context before testing the number. Never cherry-pick a matching call.
        identities = {(f.column, f.operation, f.group_column, f.group, f.unit, f.value)
                      for f in candidates}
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
