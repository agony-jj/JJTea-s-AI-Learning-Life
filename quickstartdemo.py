import os
from typing import Annotated
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain.tools import ToolRuntime
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy


# ==========================================
# 前置准备：API 与模型配置
# ==========================================
# SILICON_API_KEY = "你的API_KEY" # 请替换为你的真实 Key

# 1. 对话大模型 (决策大脑)
llm = ChatOpenAI(
    model="internlm/internlm2_5-7b-chat", 
    temperature=0.01, # 调低温度，确保严谨
    # base_url="https://api.siliconflow.cn/v1",
    # api_key=SILICON_API_KEY
)

# 2. 向量嵌入模型 (用于 RAG 检索)
embeddings = OpenAIEmbeddings(
    model="BAAI/bge-m3", # SiliconFlow 提供的免费高质量 Embedding 模型
    # base_url="https://api.siliconflow.cn/v1",
    # api_key=SILICON_API_KEY
)

# ==========================================
# 区域一：记忆区 (RAG 知识库构建)
# ==========================================
# 模拟一份公司的报销制度文档
policy_docs = [
    Document(page_content="公司出差打车报销限额为每天 100 元，超出部分需自理。"),
    Document(page_content="出差餐饮补贴每天 200 元，无需发票。"),
    Document(page_content="购买办公用品需提前通过系统提交申请，直接报销不予通过。")
]
# 将文档存入内存向量库
vectorstore = FAISS.from_documents(policy_docs, embeddings)
retriever = vectorstore.as_retriever()

# ==========================================
# 区域二：工具区 (Skill 与 Runtime)
# ==========================================
# 1. 定义后台注入的数据格式 (Pydantic 替代 dataclass)
class EmployeeContext(BaseModel):
    """后台存储的当前登录员工信息"""
    employee_id: str = Field(description="员工工号")
    department: str = Field(description="所属部门")

# 2. 工具 A：查阅知识库 (RAG Tool)
@tool
def search_company_policy(query: str) -> str:
    """当你被问到公司规章制度、报销额度时，必须调用此工具进行查询。"""
    results = retriever.invoke(query)
    # 将检索到的制度拼接成字符串返回给大模型
    return "【公司制度查询结果】：\n" + "\n".join([doc.page_content for doc in results])

# 3. 工具 B：执行动作 (携带 Runtime 后台注入)
@tool
def submit_reimbursement(amount: float, category: str, runtime: ToolRuntime[EmployeeContext]) -> str:
    """当用户明确要求提交报销时，调用此工具。"""
    # 核心：大模型不知道 emp_id，这是系统直接从 Context 里塞进来的！
    emp_id = runtime.context.employee_id
    dept = runtime.context.department
    
    # 模拟写入数据库的操作
    return f"【系统回执】：已成功为 {dept} 部门的员工 {emp_id} 提交 [{category}] 报销，金额 {amount} 元。"

# ==========================================
# 区域三：决策区 (组装 Agent)
# ==========================================

# 定义 Agent 的标准输出格式
class FinalResponse(BaseModel):
    """Agent 的标准结构化输出格式"""
    friendly_reply: str = Field(description="给用户的友好文字回复，说明处理结果")
    approval_status: str = Field(description="当前的审批动作状态，例如：'已拦截(超额)'、'已合规提交'、'仅解答疑问'")
    referenced_policy: str | None = Field(default=None, description="如果查询了公司制度，请提取相关的核心制度原文填入此处，否则留空")

# 系统提示词
SYSTEM_PROMPT = """你是一个严谨的公司行政审批助手。
你有两个工具：
1. search_company_policy：用于查询公司制度。遇到不懂的规定，先查阅它。
2. submit_reimbursement：用于帮用户提交报销。

规则：
- 用户的报销请求如果超出制度限额，请委婉拒绝，并告知公司规定。
- 如果符合规定，直接调用 submit_reimbursement 工具。
- 不要向用户询问工号或部门，系统会自动处理。"""

# 挂载短期记忆
checkpointer = InMemorySaver()

# 总装 Agent
agent = create_agent(
    model=llm,
    tools=[search_company_policy, submit_reimbursement],
    checkpointer=checkpointer,
    system_prompt=SYSTEM_PROMPT,
    context_schema=EmployeeContext, # 声明注入格式
    response_format=ToolStrategy(FinalResponse) # 声明输出格式
)

# ==========================================
# 最终测试：启动交互
# ==========================================
# ==========================================
# 最终测试：启动交互
# ==========================================
if __name__ == "__main__":
    # 模拟系统后台获取到的当前登录用户数据
    current_user = EmployeeContext(employee_id="EMP-9527", department="研发部")
    
    # 定义对话线程 (短期记忆槽)
    config = {"configurable": {"thread_id": "chat_001"}}

    print("\n--- 第一轮：询问规定 (触发 RAG) ---")
    response_1 = agent.invoke(
        {"messages": [{"role": "user", "content": "我今天打车花了 150 块钱，能报销吗？"}]},
        config=config,
        context=current_user
    )
    print("AI回复:", response_1['structured_response'])

    print("\n--- 第二轮：执行合规动作 (触发 Tool + Runtime) ---")
    response_2 = agent.invoke(
        {"messages": [{"role": "user", "content": "那帮我按最高限额提交打车报销吧。"}]},
        config=config,
        context=current_user
    )
    print("AI回复:", response_2['structured_response'])

    print("\n--- 第三轮：考验记忆力 ---")
    response_3 = agent.invoke(
        {"messages": [{"role": "user", "content": "我刚才报销的是什么类目来着？"}]},
        config=config,
        context=current_user
    )
    print("AI回复:", response_3['structured_response'])