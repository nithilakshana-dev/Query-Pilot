
from langchain_core.tools import tool


@tool
def calculate_average(numbers: list[float]) -> float:
    """Calculate the arithmetic average of a list of numbers."""
    return sum(numbers) / len(numbers)


@tool
def calculate_total(numbers: list[float]) -> float:
    """Calculate the sum of a list of numbers."""
    return sum(numbers)


@tool
def find_maximum(numbers: list[float]) -> float:
    """Find the largest number in a list."""
    return max(numbers)
