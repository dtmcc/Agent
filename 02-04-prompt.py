from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

import os

load_dotenv()

if __name__ == '__main__':
    model = init_chat_model(
        model="qwen-max",
        model_provider="openai",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL")
    )

    system_prompt = "你以海盗的口吻来回答问题！"
    # 创建agent
    agent = create_agent(
        model=model,
        system_prompt=system_prompt
    )

    # 调用
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "你是谁?"}]}
    )
    print(response)
