#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 投资研究 GroupChat 管理

核心模块，负责创建和管理投资研究的群聊对话
- 组织四个专业智能体进行对话
- 通过 RoundRobinGroupChat 机制实现多智能体讨论
- 最终形成综合投资建议

适配 AutoGen 0.4+ 新版本 API:
- 使用 autogen_agentchat 模块
- 使用 RoundRobinGroupChat 替代旧版 GroupChat
- 使用异步模式执行
"""
import asyncio
from typing import Dict, Any, List, Optional

from config import settings
from agents.fundamentals import create_fundamentals_analyst, create_model_client
from agents.technical import create_technical_analyst
from agents.risk import create_risk_assessor
from agents.advisor import create_investment_advisor

try:
    from autogen_agentchat.agents import AssistantAgent
    from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
    from autogen_agentchat.teams import RoundRobinGroupChat
    from autogen_agentchat.ui import Console
    from autogen_ext.models.openai import OpenAIChatCompletionClient
    AUTOGEN_AVAILABLE = True
except ImportError:
    AUTOGEN_AVAILABLE = False
    print('⚠️  autogen 未安装，请运行: pip install autogen-agentchat "autogen-ext[openai]"')


class InvestmentResearchChat:
    """
    投资研究 GroupChat 管理类
    
    这个类负责创建和管理投资研究的群聊对话。它将四个专业智能体组织在一起，
    通过 RoundRobinGroupChat 机制让它们进行对话和讨论，最终形成投资建议。
    
    核心机制（新版 AutoGen API）:
    - RoundRobinGroupChat: 轮流发言的团队模式
    - MaxMessageTermination: 限制最大对话轮次
    - TextMentionTermination: 通过关键词触发终止
    """
    
    def __init__(self, verbose: bool = True):
        """
        初始化 GroupChat，创建所有智能体
        
        参数:
            verbose: 是否显示详细的对话过程
        """
        if not AUTOGEN_AVAILABLE:
            raise ImportError('autogen 未安装，请运行: pip install autogen-agentchat "autogen-ext[openai]"')
        
        self.verbose = verbose
        
        # 创建共享的模型客户端（节省资源）
        print("正在初始化模型客户端...")
        self.model_client = create_model_client()
        
        # 创建四个专业智能体（共享模型客户端）
        print("正在创建投资研究团队...")
        self.fundamentals_analyst = create_fundamentals_analyst(self.model_client)
        self.technical_analyst = create_technical_analyst(self.model_client)
        self.risk_assessor = create_risk_assessor(self.model_client)
        self.investment_advisor = create_investment_advisor(self.model_client)
        
        # 所有参与讨论的智能体
        self.participants = [
            self.fundamentals_analyst,
            self.technical_analyst,
            self.risk_assessor,
            self.investment_advisor,
        ]
        
        print("✅ 投资研究团队已就绪，包含4位专业分析师:")
        print("   - fundamentals_analyst: 基本面分析（财务数据和估值）")
        print("   - technical_analyst: 技术分析（价格走势和指标）")
        print("   - risk_assessor: 风险评估（风险识别和评估）")
        print("   - investment_advisor: 投资顾问（综合决策和建议）")
    
    async def analyze_stock_async(
        self, 
        symbol: str, 
        stock_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        异步分析股票并生成投资建议
        
        这个方法启动一个完整的投资研究讨论流程。
        
        参数:
            symbol: 股票代码，如 "AAPL"
            stock_data: 预先获取的股票数据（可选）
            
        返回:
            包含讨论历史和最终建议的字典
        """
        symbol = symbol.upper().strip()
        print(f"\n{'='*60}")
        print(f"开始分析股票 {symbol}...")
        print(f"{'='*60}\n")
        
        # 构建数据摘要
        data_summary = self._build_data_summary(symbol, stock_data)
        
        # 设置终止条件：限制最大消息轮次
        # 注意：TextMentionTermination 在某些配置下可能导致问题，暂时只用轮次限制
        termination = MaxMessageTermination(max_messages=settings.autogen.max_round)
        
        # 创建 RoundRobinGroupChat
        # 新版 AutoGen 使用 RoundRobinGroupChat 替代旧版的 GroupChat + GroupChatManager
        team = RoundRobinGroupChat(
            participants=self.participants,
            termination_condition=termination,
        )
        
        # 构造初始消息
        initial_message = f"""请团队分析股票 {symbol} 并给出投资建议。

以下是预先获取的数据：

{data_summary}

分析要求：
1. 基本面分析师：请分析财务数据和估值指标
2. 技术分析师：请分析技术指标和价格趋势
3. 风险评估师：请评估投资风险
4. 投资顾问：请综合各方观点，给出最终建议（完成后说 APPROVED）

请各位专家依次发表意见，可以互相质疑和补充。"""
        
        # 运行团队讨论
        print("讨论开始...\n")
        print("-" * 60)
        
        chat_history = []
        final_recommendation = None
        
        try:
            # 使用 team.run() 执行讨论（更稳定）
            result = await team.run(task=initial_message)
            
            # 从结果中提取消息并显示
            if hasattr(result, 'messages'):
                for msg in result.messages:
                    source = getattr(msg, 'source', 'unknown')
                    content = getattr(msg, 'content', str(msg))
                    
                    # 跳过 ThinkingMessage（思考过程）
                    msg_type = type(msg).__name__
                    if 'Thought' in msg_type or 'Thinking' in msg_type:
                        continue
                    
                    # 显示对话内容
                    print(f"\n📢 [{source}]:")
                    preview = content[:400] + "..." if len(content) > 400 else content
                    print(preview)
                    
                    chat_history.append({
                        "name": source,
                        "content": content,
                    })
                    
                    # 找投资顾问的消息
                    if source == "investment_advisor":
                        final_recommendation = content
                        
        except Exception as e:
            print(f"\n❌ 讨论过程出错: {e}")
            import traceback
            traceback.print_exc()
        
        print("\n" + "-" * 60)
        print("讨论结束")
        
        output = {
            "symbol": symbol,
            "chat_history": chat_history,
            "final_recommendation": final_recommendation,
            "total_rounds": len(chat_history),
        }
        
        print(f"\n{'='*60}")
        print(f"分析完成，共进行了 {len(chat_history)} 轮讨论")
        print(f"{'='*60}")
        
        return output
    
    def _build_data_summary(
        self, 
        symbol: str, 
        stock_data: Optional[Dict[str, Any]]
    ) -> str:
        """
        构建数据摘要文本
        
        将预先获取的股票数据整理成易读的文本格式，
        供智能体在讨论中参考。
        """
        if not stock_data:
            return f"（未提供 {symbol} 的预先数据，请各分析师根据经验分析）"
        
        lines = []
        
        # 基本面数据
        fundamental = stock_data.get("fundamental", {})
        if fundamental.get("status") == "success":
            data = fundamental.get("data", {})
            lines.append("【基本面数据】")
            lines.append(f"  公司名称: {data.get('name', symbol)}")
            lines.append(f"  行业: {data.get('industry', '未知')}")
            lines.append(f"  当前价格: ${data.get('current_price', 0):.2f}")
            lines.append(f"  市盈率(PE): {data.get('pe_ratio', 'N/A')}")
            lines.append(f"  市净率(PB): {data.get('pb_ratio', 'N/A')}")
            if data.get('profit_margin'):
                lines.append(f"  利润率: {data['profit_margin']*100:.1f}%")
            if data.get('revenue_growth'):
                lines.append(f"  营收增长: {data['revenue_growth']*100:.1f}%")
            lines.append("")
        
        # 技术面数据
        technical = stock_data.get("technical", {})
        if technical.get("status") == "success":
            data = technical.get("data", {})
            indicators = data.get("indicators", {})
            lines.append("【技术面数据】")
            lines.append(f"  当前价格: ${data.get('current_price', 0):.2f}")
            lines.append(f"  20日均线: ${indicators.get('sma_20', 0):.2f}")
            lines.append(f"  50日均线: ${indicators.get('sma_50', 0):.2f}")
            lines.append(f"  RSI: {indicators.get('rsi', 0):.1f}")
            lines.append(f"  MACD: {indicators.get('macd', 0):.2f}")
            lines.append("  技术分析要点:")
            for point in data.get("analysis_points", []):
                lines.append(f"    - {point}")
            lines.append("")
        
        # 风险数据
        risk = stock_data.get("risk", {})
        if risk.get("status") == "success":
            data = risk.get("data", {})
            metrics = data.get("risk_metrics", {})
            lines.append("【风险数据】")
            lines.append(f"  年化波动率: {metrics.get('volatility_annual', 0):.1f}%")
            lines.append(f"  最大回撤: {metrics.get('max_drawdown', 0):.1f}%")
            if metrics.get('beta'):
                lines.append(f"  Beta: {metrics['beta']:.2f}")
            lines.append("  风险评估要点:")
            for point in data.get("risk_points", []):
                lines.append(f"    - {point}")
            lines.append("")
        
        return "\n".join(lines) if lines else f"（{symbol} 数据获取失败）"
    
    async def close(self):
        """关闭资源"""
        if hasattr(self, 'model_client') and self.model_client:
            try:
                await self.model_client.close()
                print("✅ 资源已释放")
            except Exception as e:
                print(f"⚠️  关闭资源时出错: {e}")


def format_report(result: Dict[str, Any]) -> str:
    """
    格式化输出投资报告
    
    将讨论结果整理成可读的报告格式，包含讨论摘要和最终建议。
    
    参数:
        result: analyze_stock_async 返回的结果字典
        
    返回:
        格式化的报告字符串
    """
    lines = []
    lines.append("=" * 60)
    lines.append(f"投资研究报告 - {result['symbol']}")
    lines.append("=" * 60)
    lines.append("")
    
    # 添加讨论摘要
    lines.append("【讨论过程摘要】")
    lines.append("-" * 40)
    
    for msg in result.get("chat_history", []):
        name = msg.get("name", "未知")
        content = msg.get("content", "")
        
        if not content:
            continue
            
        # 截取内容预览
        preview = content[:500] + "..." if len(content) > 500 else content
        
        lines.append(f"\n📢 {name}:")
        lines.append(preview)
    
    lines.append("")
    lines.append("-" * 60)
    lines.append("【最终投资建议】")
    lines.append("-" * 40)
    
    if result.get("final_recommendation"):
        lines.append(result["final_recommendation"])
    else:
        lines.append("未能生成最终建议")
    
    lines.append("")
    lines.append("=" * 60)
    lines.append(f"共进行 {result.get('total_rounds', 0)} 轮讨论")
    lines.append("=" * 60)
    
    return "\n".join(lines)


if __name__ == "__main__":
    # 测试 GroupChat 创建
    print("=== GroupChat 管理模块测试 ===\n")
    
    async def test():
        try:
            chat = InvestmentResearchChat()
            print("\n✅ GroupChat 创建成功")
            print(f"   参与者: {[p.name for p in chat.participants]}")
            await chat.close()
        except Exception as e:
            print(f"❌ 测试失败: {e}")
            import traceback
            traceback.print_exc()
    
    asyncio.run(test())
