from openai import OpenAI
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent

import json
import os

load_dotenv()


@tool
def get_current_weather(location: str) -> str:
    """Get the current weather in a given location"""

    return f"Current weather in {location} is sunny"


@tool
def get_current_local_time(location: str) -> str:
    """Get the current local time in a given location"""

    return f"Current local time in {location} is 12:00 PM"


agent = create_agent(
    "deepseek-chat",
    tools=[get_current_weather, get_current_local_time],
)

print("开始调用大模型")
response = agent.invoke({
    "messages": [
        {"role": "user", "content": "杭州今天天气如何？"}
    ]
})

print(json.dumps(response, indent=2, ensure_ascii=False, default=str))
