from langchain_core.tools import tool

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b

@tool
def subtract(a: float, b: float) -> float:
    """Subtract second number from first number"""
    return a - b

@tool
def add(a: float, b: float) -> float:
    """Add two numbers"""
    return a + b

@tool
def divide(a: float, b: float) -> float:
    """Divide the first number by the second number."""

    print("DIVIDE TOOL EXECUTED")

    if b == 0:
        raise ValueError("Cannot divide by zero.")

    return a / b