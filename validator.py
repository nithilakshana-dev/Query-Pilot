
import re
import json
import math

from langchain_core.messages import ToolMessage


def extract_numbers(text):
    pattern = r"[-+]?\d[\d,]*(?:\.\d+)?"

    return [
        float(value.replace(",", ""))
        for value in re.findall(pattern, text)
    ]


def collect_numbers(data):
    numbers = []

    if isinstance(data, bool):
        return numbers

    if isinstance(data, (int, float)):
        if math.isfinite(data):
            numbers.append(float(data))

    elif isinstance(data, dict):
        for key, value in data.items():
            if key in {"25%", "50%", "75%"}:
                numbers.append(float(key.rstrip("%")))
            numbers.extend(collect_numbers(value))

    elif isinstance(data, list):
        for value in data:
            numbers.extend(collect_numbers(value))

    return numbers


def extract_evidence(messages):
    evidence = []

    for message in messages:
        if isinstance(message, ToolMessage):
            try:
                data = json.loads(message.content)

                if isinstance(data, dict) and "error" in data:
                    continue

                if message.status == "error":
                    continue

                evidence.append({
                    "tool": message.name,
                    "data": data
                })

            except (ValueError, TypeError):
                continue

    return evidence


def validate_result(answer, evidence):
    answer_numbers = extract_numbers(answer)

    evidence_numbers = []

    for item in evidence:
        evidence_numbers.extend(
            collect_numbers(item["data"])
        )

    matched = []
    unmatched = []

    for number in answer_numbers:
        found = any(
            math.isclose(
                number, value,
                rel_tol=1e-9,
                abs_tol=0.005
            )
            for value in evidence_numbers
        )

        if found:
            matched.append(number)
        else:
            unmatched.append(number)

    if not evidence:
        status = "no_evidence"

    elif not answer_numbers:
        status = "not_applicable"

    elif unmatched:
        status = "needs_review"

    else:
        status = "numeric_match"

    return {
        "status": status,
        "tools_used": [
            item["tool"] for item in evidence
        ],
        "matched_numbers": matched,
        "unmatched_numbers": unmatched,
        "evidence_count": len(evidence)
    }
