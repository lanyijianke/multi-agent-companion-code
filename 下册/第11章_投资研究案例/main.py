#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 投资研究智能体协作系统

主程序入口，演示如何使用 AutoGen 构建对话驱动的投资研究系统

功能点:
- 多智能体群聊讨论（RoundRobinGroupChat）
- 基本面、技术面、风险评估多角度分析
- 综合投资建议生成

使用方法:
    python main.py
    
    或指定股票代码:
    python main.py AAPL

适配 AutoGen 0.4+ 新版本 API
"""
import os
import sys
import asyncio
from datetime import datetime
from pathlib import Path

from tools import (
    get_stock_info,
    calculate_technical_indicators,
    calculate_risk_metrics,
)


async def main():
    """
    运行投资研究系统（异步版本）
    """
    # 延迟导入，避免在 autogen 未安装时报错
    from research_chat import InvestmentResearchChat, format_report
    
    print("=" * 60)
    print("  投资研究智能体协作系统 - AutoGen 对话驱动演示")
    print("=" * 60)
    print()
    
    # 创建研究团队
    try:
        chat = InvestmentResearchChat()
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        print("\n请检查:")
        print("1. model_configs.json 是否配置正确")
        print('2. 依赖是否已安装: pip install autogen-agentchat "autogen-ext[openai]" yfinance pandas ta')
        return
    
    # 获取股票代码
    if len(sys.argv) > 1:
        symbol = sys.argv[1].upper().strip()
    else:
        print("\n支持的演示股票: AAPL (苹果), MSFT (微软), GOOGL (谷歌)")
        symbol = input("请输入股票代码 (默认 AAPL): ").strip().upper()
        if not symbol:
            symbol = "AAPL"
    
    print(f"\n正在获取 {symbol} 的数据...\n")
    
    # 预先获取股票数据
    stock_data = {
        "fundamental": get_stock_info(symbol),
        "technical": calculate_technical_indicators(symbol),
        "risk": calculate_risk_metrics(symbol),
    }
    
    # 显示获取到的数据状态
    for key, value in stock_data.items():
        status = "✅" if value.get("status") == "success" else "❌"
        print(f"  {status} {key}: {value.get('status', 'unknown')}")
    
    print("\n正在启动多智能体讨论...\n")
    
    # 执行分析
    try:
        result = await chat.analyze_stock_async(symbol, stock_data)
    except Exception as e:
        print(f"❌ 分析过程出错: {e}")
        import traceback
        traceback.print_exc()
        await chat.close()
        return
    
    # 输出报告
    report = format_report(result)
    print("\n" + report)
    
    # 保存报告：默认写入 output/ 子目录（相对于 main.py 所在目录），
    # 也可通过环境变量 REPORT_DIR 指定其它位置
    output_dir = Path(os.getenv("REPORT_DIR", Path(__file__).parent / "output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = output_dir / f"{timestamp}_report_{symbol}.txt"
    try:
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n📄 报告已保存到 {report_file}")
    except Exception as e:
        print(f"⚠️  报告保存失败: {e}")
    
    # 关闭资源
    await chat.close()


def demo_without_autogen():
    """
    不依赖 AutoGen 的演示模式
    
    当 AutoGen 未安装或配置不完整时，展示工具函数的基本功能
    """
    print("=" * 60)
    print("  投资研究工具演示 (无 AutoGen 模式)")
    print("=" * 60)
    print()
    
    from tools import (
        get_stock_info,
        calculate_technical_indicators,
        calculate_risk_metrics,
    )
    
    symbol = "AAPL"
    print(f"分析股票: {symbol}\n")
    
    # 基本面数据
    print("【基本面数据】")
    info = get_stock_info(symbol)
    if info["status"] == "success":
        data = info["data"]
        print(f"  公司名称: {data['name']}")
        print(f"  当前价格: ${data['current_price']:.2f}")
        print(f"  市盈率: {data['pe_ratio']}")
        print(f"  市净率: {data['pb_ratio']}")
        if data.get('profit_margin'):
            print(f"  利润率: {data['profit_margin']*100:.1f}%")
    print()
    
    # 技术指标
    print("【技术指标】")
    tech = calculate_technical_indicators(symbol)
    if tech["status"] == "success":
        data = tech["data"]
        print(f"  RSI: {data['indicators']['rsi']:.1f}")
        print(f"  MACD: {data['indicators']['macd']:.2f}")
        for point in data["analysis_points"]:
            print(f"  • {point}")
    print()
    
    # 风险指标
    print("【风险指标】")
    risk = calculate_risk_metrics(symbol)
    if risk["status"] == "success":
        data = risk["data"]
        print(f"  年化波动率: {data['risk_metrics']['volatility_annual']:.1f}%")
        print(f"  最大回撤: {data['risk_metrics']['max_drawdown']:.1f}%")
        for point in data["risk_points"]:
            print(f"  • {point}")
    
    print("\n" + "=" * 60)
    print("提示: 安装 autogen-agentchat 后可体验完整的多智能体讨论功能")
    print('安装命令: pip install autogen-agentchat "autogen-ext[openai]"')
    print("=" * 60)


if __name__ == "__main__":
    try:
        from autogen_agentchat.agents import AssistantAgent
        asyncio.run(main())
    except ImportError:
        print("⚠️  autogen 未安装，将运行工具演示模式\n")
        demo_without_autogen()
