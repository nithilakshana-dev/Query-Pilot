
from agent import get_agent
from dataset import load_dataset
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from validator import extract_evidence, validate_result


def main():
    df = load_dataset("data/sales.csv")

    charts = []
    agent = get_agent(df, charts)

    print("=" * 50)
    print("QUERY PILOT - AI DATA ANALYSIS AGENT")
    print("=" * 50)
    print(f"Dataset loaded: {len(df)} rows")
    print("Type 'exit' to close QueryPilot.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("QueryPilot closed.")
            break

        if not question:
            continue

        try:
            charts.clear()

            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": question
                        }
                    ]
                },
                config={"recursion_limit": 20}
            )

            print("\n--- AGENT ACTIVITY ---")

            for message in result["messages"]:

                if isinstance(message, AIMessage):
                    for call in message.tool_calls:
                        print(f"Tool selected: {call['name']}")
                        print(f"Arguments: {call['args']}")

                elif isinstance(message, ToolMessage):
                    print(f"Tool completed: {message.name}")

            # Extract answer and evidence
            answer = result["messages"][-1].text
            evidence = extract_evidence(result["messages"])
            validation = validate_result(answer, evidence)

            # Display answer
            print("\nQueryPilot:")
            print(answer)

            # Display validation results
            print("\n--- RESULT VALIDATION ---")
            print("Status:", validation["status"])
            print("Tools used:", validation["tools_used"])
            print("Evidence count:", validation["evidence_count"])

            if validation["status"] == "needs_review":
                print("Review required: a claim is ambiguous or lacks matching evidence.")
                print(
                    "Unmatched values:",
                    validation["unmatched_numbers"]
                )

            elif validation["status"] == "numeric_match":
                print("Numbers matched tool evidence. This does not verify the entire answer.")

            elif validation["status"] == "no_evidence":
                print("No successful tool evidence available.")

            else:
                print("No supported numerical claims detected.")

            # Display generated charts
            if charts:
                print("\n--- VISUALIZATION ---")
                print(f"Generated {len(charts)} chart(s).")

                for fig in charts:
                    fig.show()

        except GraphRecursionError:
            print("Analysis stopped: execution limit reached.")

        except Exception as e:
            print(f"Analysis failed: {e}")


if __name__ == "__main__":
    main()
