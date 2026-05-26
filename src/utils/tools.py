"""
Custom tools that LLM models can use/call
"""

from langchain.tools import tool
from pydantic import BaseModel, Field


class AddInput(BaseModel):
    a: float = Field(description="first number")
    b: float = Field(description="second number")


class MultiplyInput(BaseModel):
    a: float = Field(description="first number")
    b: float = Field(description="second number")


class DivideInput(BaseModel):
    a: float = Field(description="first number")
    b: float = Field(description="second number")


@tool(args_schema=MultiplyInput)
def multiply(a: float, b: float) -> float:
    """ Multiply `a` and `b` """
    return a * b


@tool(args_schema=AddInput)
def add(a: float, b: float) -> float:
    """ adds `a` and `b` """
    return a + b


@tool(args_schema=DivideInput)
def divide(a: float, b: float) -> float:
    """ Divide `a` by `b` """
    return a / b


tools = [multiply, add, divide]
tools_name_dict = {tool.name: tool for tool in tools}