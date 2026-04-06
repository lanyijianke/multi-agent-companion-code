"""
工厂模式智能体创建器 (Factory Pattern Agent Creator)
统一创建带有人设的智能体节点

设计原则：
- 工厂方法：一处修改，全局生效
- DRY原则：不需要在每个节点重复相同的人设加载代码
- 易于扩展：新增智能体只需调用 create_agent_node("new_role")

使用示例：
    from utils.agent_factory import create_agent_node
    
    # 快速创建一个新的智能体节点
    presales_node = create_agent_node("presales", tools=[lookup_policy])
    
    # 在 graph.py 中注册
    workflow.add_node("presales", presales_node)
"""
from langchain_core.messages import SystemMessage, AIMessage
from state import AgentState
from utils.model_factory import get_chat_model
from utils.personality import get_agent_persona


def create_agent_node(role_key: str, tools: list = None, extra_instructions: str = "", temperature: float = 0.7):
    """
    工厂方法：创建带有特定人设的智能体节点
    
    这是智能体节点工厂的设计模式实现。
    
    Args:
        role_key: 智能体角色标识 ("presales", "aftersales", "complaint")
        tools: 可选的工具列表，会自动绑定到模型
        extra_instructions: 额外的业务指令，会追加到系统提示词
        temperature: 模型温度，默认0.7
    
    Returns:
        agent_node: 可直接注册到 StateGraph 的节点函数
        
    Example:
        >>> from tools.rag_tool import lookup_policy
        >>> presales = create_agent_node("presales", tools=[lookup_policy])
        >>> workflow.add_node("presales", presales)
    """
    # 获取人格配置
    persona_prompt = get_agent_persona(role_key)
    
    # 初始化模型
    llm = get_chat_model(temperature=temperature)
    if tools:
        llm = llm.bind_tools(tools)
    
    def agent_node(state: AgentState):
        """动态生成的智能体节点"""
        messages = state["messages"]
        
        # 构建系统消息：人设 + 额外指令
        system_content = f"""你是一名专业的电商客服智能体。

{persona_prompt}

{extra_instructions}

【核心原则】
- 保持角色一致性，不要打破人设
- 回复要简洁专业，不要啰嗦
- 如需调用工具，请明确调用
"""
        system_msg = SystemMessage(content=system_content)
        
        # 调用模型
        response = llm.invoke([system_msg] + list(messages))
        
        return {"messages": [response]}
    
    # 保存元数据便于调试
    agent_node.__name__ = f"{role_key}_node"
    agent_node.__doc__ = f"Factory-created node for {role_key}"
    
    return agent_node


def create_tool_confirming_agent(role_key: str, tools: list, sensitive_tools: list = None, temperature: float = 0):
    """
    创建带有敏感工具确认机制的智能体节点
    
    当检测到敏感工具调用时，会暂停并请求用户确认。
    
    Args:
        role_key: 智能体角色标识
        tools: 工具列表
        sensitive_tools: 需要人工确认的敏感工具名称列表
        temperature: 模型温度
        
    Returns:
        agent_node: 带有工具确认逻辑的节点函数
    """
    if sensitive_tools is None:
        sensitive_tools = ["process_refund"]
    
    persona_prompt = get_agent_persona(role_key)
    llm = get_chat_model(temperature=temperature)
    llm_with_tools = llm.bind_tools(tools)
    
    def agent_node(state: AgentState):
        messages = state["messages"]
        
        system_msg = SystemMessage(content=f"""你是一名专业的电商客服智能体。
        
{persona_prompt}

【工具使用说明】
- 你可以调用工具来完成任务
- 涉及资金变动的操作（如退款）会触发人工确认流程
""")
        
        response = llm_with_tools.invoke([system_msg] + list(messages))
        
        # 检查是否有敏感工具调用
        if response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call["name"] in sensitive_tools:
                    confirmation_msg = AIMessage(
                        content=f"⚠️ 敏感操作确认：\n我即将执行 {tool_call['name']}。\n参数: {tool_call['args']}\n\n您确认要继续吗？"
                    )
                    return {
                        "messages": [confirmation_msg],
                        "pending_tool_call": tool_call
                    }
        
        return {"messages": [response]}
    
    agent_node.__name__ = f"{role_key}_confirming_node"
    return agent_node
