from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
import os
import json

from langchain_community.chat_models.tongyi import ChatTongyi

load_dotenv()

# 官方文档 https://docs.langchain.com/oss/python/integrations/chat

if __name__ == "__main__":
    # 方式一 伪造支持的
    model = init_chat_model(
        model="qwen-max",  # 模型名称
        model_provider="openai",  # 阿里千问为langChain不支持的模型 执行模型提供者（模拟提供者为openai，实际使用的是qwen，因为qwen支持openai）
        api_key=os.getenv("DASHSCOPE_API_KEY"),  # 自定义api_key
        base_url=os.getenv("DASHSCOPE_BASE_URL")  # 自定义base_url 为千问的
    )

    # model.invoke("你是谁？")
    # model.stream("你是谁？")

    messages = [
        ("system", "你是一名专业的翻译家，可以将用户的中文翻译为英文。"),
        ("user", "我喜欢编程。"),
    ]
    response = model.invoke(messages)
    print(response.model_dump_json(indent=2))
    print(json.dumps(response, indent=2, ensure_ascii=False, default=str))

if __name__ == "__main__":
    # 方式二 引用社区支持的 阿里云百炼
    # uv add langchain-community dashscope

    model = ChatTongyi(
        model="qwen-max",
    )
    # model.invoke("你是谁？")
    # model.stream("你是谁？")

    messages = [
        ("system", "你是一名专业的翻译家，可以将用户的中文翻译为英文。"),
        ("user", "我喜欢编程。"),
    ]
    response = model.invoke(messages)
    print(response.model_dump_json(indent=2))
    print(json.dumps(response, indent=2, ensure_ascii=False, default=str))

if __name__ == "__main__":
    # 模型使用
    # 使用上面已经创建的model去创建智能体
    # agent = create_agent(model=model)
    # 指定一个模型，create_agent 会先去 init_chat_model 再创建智能体
    agent = create_agent(model="deepseek-chat")

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": "你是谁?"},
        ]
    })
    print(response)

if __name__ == "__main__":
    # 模型使用
    # 使用上面已经创建的model去创建智能体
    # agent = create_agent(model=model)
    # 指定一个模型，create_agent 会先去 init_chat_model 再创建智能体
    agent = create_agent(model="deepseek-chat")

    response = agent.stream(
        {"messages": [{"role": "user", "content": "你是谁?"}]},
        stream_mode="messages"  # 流的 模式 类似打字机
    )
    for message, metadata in response:
        if message.content:
            print(message.content, end="", flush=True)
