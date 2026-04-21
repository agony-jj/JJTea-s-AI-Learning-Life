import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model = "Qwen/Qwen2.5-7B-Instruct",
    temperature = 0.7,
    max_tokens=512
)

# 2. 发射信号（向大模型提问）
print("正在呼叫大模型，请稍候...\n")
response = llm.invoke("你好！如果我是一名刚接触 LangChain 的大学生，请用一句话给我打个气！")

# 3. 打印返回的有效载荷
print("🤖 模型回复：")
print(response.content)