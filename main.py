
from agent import get_agent


def main():
    agent = get_agent()

    question = "Calculate the average of 80, 90, 75 and 95."

    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 10}
    )

    for message in result["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    main()
