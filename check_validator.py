
from pprint import pprint
from validator import validate_result, extract_evidence
from langchain_core.messages import ToolMessage
import json


messages = [
    ToolMessage(
        name="aggregate_data",
        tool_call_id="test_001",
        content=json.dumps({
            "column": "Revenue",
            "operation": "sum",
            "result": 325900,
            "valid_rows": 10,
            "missing_rows": 0
        })
    )
]

evidence = extract_evidence(messages)

tests = [
    (
        "Correct answer",
        "The total revenue is 325,900.",
        evidence,
        "numeric_match"
    ),
    (
        "Incorrect answer",
        "The total revenue is 352,900.",
        evidence,
        "needs_review"
    ),
    (
        "Multiple correct numbers",
        "Revenue is 325,900 across 10 orders.",
        evidence,
        "numeric_match"
    ),
    (
        "Partially incorrect answer",
        "Revenue is 325,900 across 15 orders.",
        evidence,
        "needs_review"
    ),
    (
        "No tool evidence",
        "The total revenue is 325,900.",
        [],
        "no_evidence"
    ),
    (
        "Non-numerical answer",
        "The dataset contains sales information.",
        evidence,
        "not_applicable"
    )
]

for name, answer, source, expected in tests:
    print(f"\n--- {name.upper()} ---")

    result = validate_result(answer, source)

    pprint(result)

    assert result["status"] == expected

print("\nAll validation tests passed!")
