from openai import OpenAI
from dotenv import load_dotenv

import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

print("正在调用大模型...请稍后...")
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "你是一位友好的AI助教！"},
        {"role": "user", "content": "你好,你是谁？"},
    ],
    temperature=0.5,
    stream=False
)
print("调用大模型完成！")
print(response.model_dump_json(indent=2))
print(response.choices[0].message.content)
