
from agent import get_agent
from dataset import load_dataset
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError


def main():
    df = load_dataset("data/sales.csv")
    agent = get_agent(df)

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

            print("\nQueryPilot:")
            print(result["messages"][-1].text)

        except GraphRecursionError:
            print("Analysis stopped: execution limit reached.")

        except Exception as e:
            print(f"Analysis failed: {e}")


if __name__ == "__main__":
    main()
