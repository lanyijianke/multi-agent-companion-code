from langchain_core.prompts import ChatPromptTemplate
from state import AgentState, DialogContext
from utils.model_factory import get_chat_model

# 初始化大模型 (火山引擎 Doubao)
# temperature=0 以获得最稳定的结构化输出
llm = get_chat_model(temperature=0)

# 定义协调者的系统提示词
# 定义协调者的系统提示词
coordinator_prompt = ChatPromptTemplate.from_template(
    """你是一名电商客服协调员。你的任务是分析用户的最新消息，并**严格输出 JSON 格式**的结果。

    提取规则：
    1. intent (用户意图): 
       - 'consult': 咨询政策、运费、商品信息、闲聊等
       - 'refund': 申请退款、退换货
       - 'complaint': 投诉、不满、要求赔偿
       - 'query_order': 查询订单、物流、"我的订单"、"转售后"
       - 'agree': 同意方案、确认、"好的"、"听你的"、"行吧"
    
    2. confidence (置信度): 0.0 到 1.0 之间的数值。反映你对意图识别的把握。
    
    3. needs_clarification (需要澄清): 布尔值。
       - 如果用户请求模糊（如只说"售后"但不清楚是查单还是退款），或置信度 < 0.8，请设为 true。

    4. next_node (路由决策):
       - "presales": 咨询、售前问题、闲聊
       - "aftersales": 订单查询、物流、退款、退货
       - "complaint": 投诉、极度不满、要求赔偿 (sentiment='negative'时优先)
       - "intent_clarify": 意图模糊 (needs_clarification=true时必须选此项)
       - "end": 结束对话

    5. sentiment (用户情绪): 'positive', 'neutral', 'negative'
    
    指导原则：
    - 优先考虑 needs_clarification，若为 True 则 route 到 intent_clarify。
    - 若 sentiment 为 negative，优先 route 到 complaint。
    - 否则根据 intent 选择 presales 或 aftersales。
    
    用户消息: {messages}
    """
)

# 使用 with_structured_output 强制输出 DialogContext 结构
coordinator_model = coordinator_prompt | llm.with_structured_output(DialogContext)

async def coordinator_node(state: AgentState, config):  # 【Modified】Async
    """协调者节点：分析意图和情感，更新 DialogContext"""
    last_message = state["messages"][-1]
    
    # 【New】Ensure user_profile is in state (from config)
    user_profile = state.get("user_profile")
    if not user_profile:
        user_profile = config.get("configurable", {}).get("user_profile")
    
    # 打印日志便于观察
    print(f"\n[Coordinator] Analyzing message: {last_message.content}")
    
    # 【新增】记录起始时间（用于性能监控）
    import time
    start_time = time.time()
    
    # 调用模型进行分析 (Async)
    # Note: coordinator_model (Runnable) has ainvoke
    analysis = await coordinator_model.ainvoke({"messages": [last_message]})
    
    # 【新增】计算耗时
    elapsed_ms = (time.time() - start_time) * 1000
    
    # 【新增】记录指标和成本
    try:
        from utils.metrics_collector import get_global_metrics
        from utils.cost_tracker import get_global_cost_tracker
        
        # analysis 可能是 dict 或 DialogContext 对象
        # 统一处理为 dict 访问方式
        intent = analysis.get("intent") if isinstance(analysis, dict) else analysis.intent
        sentiment = analysis.get("sentiment") if isinstance(analysis, dict) else analysis.sentiment
        next_node = analysis.get("next_node") if isinstance(analysis, dict) else analysis.next_node
        # 兼容旧代码，如果没有 semantic routing，则 fallback 到 rules
        if not next_node: 
             # Fallback logic could go here, but prompt should handle it.
             pass
        
        # 记录意图和情感分布
        metrics = get_global_metrics()
        metrics.increment("intent", intent)
        metrics.increment("sentiment", sentiment)
        metrics.record_timing("coordinator_analysis", elapsed_ms)
        
        # 记录成本（估算）
        cost_tracker = get_global_cost_tracker()
        cost = cost_tracker.track_llm_call(
            model=llm.model_name,  # 【Modified】Use dynamic model name
            input_text=str(state["messages"]),
            output_text=str(analysis),
            metadata={"node": "coordinator"}
        )
        
        print(f"[Coordinator] Result: {analysis} (耗时: {elapsed_ms:.0f}ms, 成本: ¥{cost:.4f})")
    except Exception as e:
        # 如果工具模块不可用或出错，优雅降级
        print(f"[Coordinator] Result: {analysis}")
        import traceback
        traceback.print_exc()
    
    # 返回更新的 DialogContext 和 user_profile (如果之前为空)
    return {"dialog_context": analysis, "user_profile": user_profile}
