from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from dotenv import load_dotenv
from langchain.tools import tool
import base64

import os

load_dotenv()


@tool
def get_current_weather(location: str) -> str:
    """
    Get the current weather in a given location
    Args:
        location: the location to get the current weather
    """

    return f"Current weather in {location} is sunny"


if __name__ == "__main__":
    # 初始化model
    model = init_chat_model(
        model="qwen-max",
        model_provider="openai",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL")
    )

    # 创建agent
    agent = create_agent(model=model, tools=[get_current_weather])

    # 调用
    response = agent.invoke({
        "messages": [
            SystemMessage("你是一个热心的AI助手"),
            HumanMessage("你好，我是虎哥"),
            AIMessage("你好，虎哥，很高兴认识你"),
            HumanMessage("北京今天天气如何")
        ]
    })
    for message in response['messages']:
        message.pretty_print()

# 多模态支持图片的模型
# https://docs.langchain.com/oss/python/langchain/messages#multimodal

if __name__ == "__main__":
    # 初始化model
    model = init_chat_model(
        model="qwen3.8-omni-flash",  # 去百炼平台搜索支持图片的模型
        model_provider="openai",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL")
    )

    # 创建agent
    agent = create_agent(model=model)

    # 原始图片URL
    # messages = HumanMessage([
    #     {"type": "text", "text": "描述这张图片的内容"},
    #     {"type": "image",
    #      "url": "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/zh-CN/20241022/emyrja/dog_and_girl.jpeg"},
    # ])

    # 图片base64
    path = "./assent/image.png"
    img_b64 = base64.b64encode(open(path, "rb").read()).decode("utf-8")
    messages = HumanMessage([
        {"type": "text", "text": "描述这张图片的内容"},
        {
            "type": "image",
            "base64": img_b64,
            "mime_type": "image/jpeg",
        },
    ])

    response = agent.invoke(
        {"messages": [messages]},
        stream_mode="messages")

    for message, metadata in response:
        if message.content:
            print(message.content, end="", flush=True)
