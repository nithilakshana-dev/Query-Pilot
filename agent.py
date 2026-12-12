
from langchain.agents import create_agent
from llm import get_llm
from tools import calculate_average, calculate_total, find_maximum


def get_agent():
    return create_agent(
        model=get_llm(),
        tools=[
            calculate_average,
            calculate_total,
            find_maximum
        ],
        system_prompt=(
            "You are QueryPilot, an AI data analysis assistant. "
            "Always use the appropriate tools for calculations. "
            "Never invent numerical results."
        )
    )
