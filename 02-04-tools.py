from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()


# 直接加注释  传工具名和描述
@tool("get_weather", description="Get weather info")
def get_weather(location: str) -> str:
    return f"Weather info for {location}"


# 直接加注释  无需入参任何数据  函数名即工具名 函数注释即描述 函数入参即入参
@tool()
def get_weather(location: str) -> str:
    """get weather info"""
    return f"Weather info for {location}"


@tool()
def get_weather(location: str) -> str:
    """
    get weather info
    Args:
        location: the location to get the weather info
    """
    return f"Weather info for {location}"


class CalculatorInput(BaseModel):
    """calculator input"""
    num1: float = Field(title="num1", description="The first number")
    num2: float = Field(title="num2", description="The second number")
    symbol: Literal["+", "-", "*", "/"] = Field(
        default="+",
        title="symbol",
        description="The symbol"
    )


@tool(args_schema=CalculatorInput)
def calculator(num1: float, num2: float, symbol: str) -> float:
    match symbol:
        case "+":
            return num1 + num2
        case "-":
            return num1 - num2
        case "*":
            return num1 * num2
        case "/":
            if num2 == 0:
                raise ValueError("除数不能为零")
            return num1 / num2
        case _:
            raise ValueError(f"不支持的运算符: {symbol}，仅支持 + - * /")


# response = calculator.invoke({"num1": 1, "num2": 2, "symbol": "+"})
# print(response)

agent = create_agent(
    model="deepseek-chat",
    tools=[calculator]
)

for message, metadata in agent.stream(
        {"messages": [HumanMessage(content="2和3 相加 和相减 分别是多少？")]},
        stream_mode="messages",
):
    if message.content:
        print(message.content, end="", flush=True)
