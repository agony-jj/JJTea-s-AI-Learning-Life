import os
from typing import Annotated
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langchain.tools import ToolRuntime
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# --- 第一步：定义数据模具 (Pydantic) ---
class UserPreference(BaseModel):
    """后台存储的用户偏好数据"""
    target_lang: str = Field(description="用户偏好的目标语言")
    user_name: str = Field(description="用户姓名")

# --- 第二步：编写带“隐秘通道”的工具 ---
@tool
def translate_tool(text: str, runtime: ToolRuntime[UserPreference]) -> str:
    """当你需要翻译文字时调用此工具。"""
    # 核心：大模型只给了 text，target_lang 是从后台 runtime 悄悄拿到的
    dest_lang = runtime.context.target_lang
    name = runtime.context.user_name
    
    # 模拟一个复杂的翻译逻辑
    return f"【后台指令：为 {name} 翻译至 {dest_lang}】结果：这是 '{text}' 的 {dest_lang} 版本。"

# --- 第三步：加载模型 (使用你之前的 SiliconFlow 配置) ---
# 注意：确保你已经设置了环境变量或直接填入 base_url/api_key
llm = ChatOpenAI(
    model = "Qwen/Qwen2.5-72B-Instruct",
    temperature = 0.7,
    max_tokens=512
)

# --- 第四步：编写系统提示词 ---
# --- 第四步：编写系统提示词（修正版） ---
system_prompt = '''你是一个任务路由节点。
请使用原生的工具调用（Tool Calling）功能来调用 translate_tool。
【绝对禁止】在你的回复文本中直接输出类似 {"translate_tool": ...} 的 JSON 字符串！
通过调用translate_tool从后台获取用户的目标语言偏好，并翻译用户输入的文本。
如果需要翻译，请保持文本回复为空，让系统接管工具调用。
'''
# --- 第五步：挂载记忆硬盘 ---
memory = InMemorySaver()

# --- 第六步：总装 Agent ---
agent = create_agent(
    model=llm,
    tools=[translate_tool],
    checkpointer=memory,
    system_prompt=system_prompt, # 这里的 state_modifier 其实就是 System Prompt
    # 别忘了这个关键参数！声明后台数据的格式
    context_schema=UserPreference 
)

# --- 运行演示 ---
if __name__ == "__main__":
    # 模拟后台准备好的数据（比如从数据库读出来的）
    my_context = UserPreference(target_lang="法语", user_name="小张")
    
    # 关键配置：thread_id 决定了记忆槽位
    config = {"configurable": {"thread_id": "session_001"}}

    print("--- 第一轮对话 ---")
    response = agent.invoke(
    {"messages": [{"role": "user", "content": "帮我翻译这句话到目标语言：今天天气真好"}]},
    config=config,
    context=my_context
    )

    print(response["messages"][-1].content)  # 直接输出翻译结果

    print("\n--- 第二轮对话（考验记忆） ---")
    # 注意：这一轮我们没说翻译，看它能不能接住上一句的话茬
    response = agent.invoke(
    {"messages": [{"role": "user", "content": "那明天呢？"}]},
    config=config,
    context=my_context
    )
    print(response["messages"][-1].content)  # 直接输出翻译结果
