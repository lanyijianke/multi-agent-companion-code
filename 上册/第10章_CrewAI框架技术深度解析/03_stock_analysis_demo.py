#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ==================================================================================
# [股票分析] - CrewAI版本
# ==================================================================================
# 本示例对应书中第10章第4节，展示CrewAI在工具调用方面的能力。
#
# 架构：
# 1. 数据研究员(researcher)：通过工具获取股票基本面和价格数据
# 2. 技术分析师(analyst)：基于数据解读估值和趋势
# 3. 投资顾问(advisor)：综合分析给出投资建议
#
# 运行方式：
#   export OPENAI_API_KEY="sk-your-key"
#   python 03_stock_analysis_demo.py AAPL
# ==================================================================================

import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool


# ==================================================================================
# [模型配置]
# ==================================================================================
def build_llm(temperature: float = 0.2):
    """创建 CrewAI LLM 客户端。

    优先级：
    1. 项目根目录 model_configs.json 中 MODEL_PROVIDER 指定的 provider（默认 volc_engine）
    2. 环境变量 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
    """
    config_path = None
    for parent in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        candidate = parent / "model_configs.json"
        if candidate.exists():
            config_path = candidate
            break

    provider = os.getenv("MODEL_PROVIDER", "volc_engine")

    if config_path is not None:
        cfg = json.loads(config_path.read_text(encoding="utf-8")).get(provider, {})
        if cfg.get("api_key"):
            return LLM(
                model=f"openai/{cfg['model']}",
                base_url=cfg.get("base_url"),
                api_key=cfg["api_key"],
                temperature=temperature,
            )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("错误：未找到模型配置。请在项目根目录配置 model_configs.json，或设置环境变量 OPENAI_API_KEY。")
        sys.exit(1)

    model_name = os.getenv("OPENAI_MODEL", "gpt-4")
    kwargs = {"model": model_name, "api_key": api_key, "temperature": temperature}
    if os.getenv("OPENAI_BASE_URL"):
        kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
    return LLM(**kwargs)

# ==================================================================================
# 步骤1：定义数据工具
# ==================================================================================

# 尝试导入 yfinance，未安装时使用模拟数据
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("⚠️  yfinance 未安装，将使用模拟数据。安装命令: pip install yfinance")

# 模拟数据，用于演示和测试（无需网络访问）
MOCK_DATA = {
    "AAPL": {
        "公司名称": "Apple Inc.", "所属行业": "Technology",
        "当前价格": 178.50, "市值": "2.8万亿", "市盈率(TTM)": 28.5,
        "市净率": 45.3, "利润率": "25.3%", "营收增长率": "8.2%",
        "一年前价格": 138.72, "区间涨跌幅": "28.7%", "年化波动率": "25.3%",
        "52周最高": 199.62, "52周最低": 164.08, "日均成交量": 50000000,
    },
    "MSFT": {
        "公司名称": "Microsoft Corporation", "所属行业": "Technology",
        "当前价格": 378.90, "市值": "2.81万亿", "市盈率(TTM)": 35.2,
        "市净率": 12.1, "利润率": "36.2%", "营收增长率": "12.7%",
        "一年前价格": 310.50, "区间涨跌幅": "22.0%", "年化波动率": "22.1%",
        "52周最高": 384.30, "52周最低": 309.45, "日均成交量": 25000000,
    },
    "GOOGL": {
        "公司名称": "Alphabet Inc.", "所属行业": "Communication Services",
        "当前价格": 141.80, "市值": "1.78万亿", "市盈率(TTM)": 24.3,
        "市净率": 6.2, "利润率": "24.1%", "营收增长率": "11.5%",
        "一年前价格": 120.20, "区间涨跌幅": "18.0%", "年化波动率": "28.7%",
        "52周最高": 153.78, "52周最低": 115.35, "日均成交量": 30000000,
    },
}


@tool
def get_stock_info(symbol: str) -> str:
    """获取股票的基本面信息，包括公司名称、所属行业、当前价格、
    市值、市盈率、市净率、利润率和营收增长率。

    参数:
        symbol: 股票代码，如 AAPL、MSFT、GOOGL
    """
    symbol = symbol.upper().strip()

    if not YFINANCE_AVAILABLE:
        if symbol in MOCK_DATA:
            d = MOCK_DATA[symbol]
            result = {k: v for k, v in d.items()
                      if k in ["公司名称", "所属行业", "当前价格", "市值",
                               "市盈率(TTM)", "市净率", "利润率", "营收增长率"]}
            result["股票代码"] = symbol
            return str(result) + "\n(注：使用模拟数据)"
        return f"模拟数据中不包含 {symbol}，支持: {list(MOCK_DATA.keys())}"

    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        result = {
            "股票代码": symbol,
            "公司名称": info.get("longName", "未知"),
            "所属行业": info.get("sector", "未知"),
            "当前价格": info.get("currentPrice", "N/A"),
            "市值": info.get("marketCap", "N/A"),
            "市盈率(TTM)": info.get("trailingPE", "N/A"),
            "市净率": info.get("priceToBook", "N/A"),
            "利润率": info.get("profitMargins", "N/A"),
            "营收增长率": info.get("revenueGrowth", "N/A"),
        }
        return str(result)
    except Exception as e:
        if symbol in MOCK_DATA:
            d = MOCK_DATA[symbol]
            result = {k: v for k, v in d.items()
                      if k in ["公司名称", "所属行业", "当前价格", "市值",
                               "市盈率(TTM)", "市净率", "利润率", "营收增长率"]}
            result["股票代码"] = symbol
            return str(result) + f"\n(注：真实数据获取失败，使用模拟数据: {e})"
        return f"获取数据失败: {e}"


@tool
def get_price_history(symbol: str) -> str:
    """获取股票近一年的历史价格统计，包括区间涨跌幅、
    年化波动率、最高价、最低价和日均成交量。

    参数:
        symbol: 股票代码，如 AAPL、MSFT、GOOGL
    """
    symbol = symbol.upper().strip()

    if not YFINANCE_AVAILABLE:
        if symbol in MOCK_DATA:
            d = MOCK_DATA[symbol]
            result = {k: v for k, v in d.items()
                      if k in ["当前价格", "一年前价格", "区间涨跌幅",
                               "年化波动率", "52周最高", "52周最低", "日均成交量"]}
            result["股票代码"] = symbol
            return str(result) + "\n(注：使用模拟数据)"
        return f"模拟数据中不包含 {symbol}，支持: {list(MOCK_DATA.keys())}"

    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period="1y")
        if hist.empty:
            return f"无法获取 {symbol} 的历史数据"

        latest = hist["Close"].iloc[-1]
        start = hist["Close"].iloc[0]
        returns = (latest - start) / start * 100
        daily_returns = hist["Close"].pct_change().dropna()
        volatility = daily_returns.std() * (252 ** 0.5) * 100

        result = {
            "股票代码": symbol,
            "当前价格": round(float(latest), 2),
            "一年前价格": round(float(start), 2),
            "区间涨跌幅": f"{returns:.1f}%",
            "年化波动率": f"{volatility:.1f}%",
            "52周最高": round(float(hist["High"].max()), 2),
            "52周最低": round(float(hist["Low"].min()), 2),
            "日均成交量": int(hist["Volume"].mean()),
        }
        return str(result)
    except Exception as e:
        if symbol in MOCK_DATA:
            d = MOCK_DATA[symbol]
            result = {k: v for k, v in d.items()
                      if k in ["当前价格", "一年前价格", "区间涨跌幅",
                               "年化波动率", "52周最高", "52周最低", "日均成交量"]}
            result["股票代码"] = symbol
            return str(result) + f"\n(注：真实数据获取失败，使用模拟数据: {e})"
        return f"获取历史数据失败: {e}"


# ==================================================================================
# 步骤2：定义智能体
# ==================================================================================

def create_crew(symbol: str) -> Crew:
    """创建股票分析Crew"""
    llm = build_llm()

    # 数据研究员——需要工具获取数据
    researcher = Agent(
        role='股票数据研究员',
        goal='获取并整理目标股票的基本面数据和价格走势',
        backstory="""你是一名严谨的金融数据研究员。你的工作是通过工具
        获取准确的市场数据，并以结构化的方式整理呈现，供分析师进一步解读。
        你只呈现事实数据，不做主观判断。""",
        tools=[get_stock_info, get_price_history],
        llm=llm,
        verbose=True
    )

    # 技术分析师——基于研究员的数据做分析
    analyst = Agent(
        role='股票技术分析师',
        goal='基于数据解读股票的估值水平和价格走势',
        backstory="""你是一名经验丰富的技术分析师，擅长解读财务指标和
        价格数据。你能从市盈率、波动率等数字中提炼出有价值的洞察，
        并指出潜在的风险和机会。""",
        llm=llm,
        verbose=True
    )

    # 投资顾问——综合分析给出建议
    advisor = Agent(
        role='投资顾问',
        goal='综合数据研究和技术分析，给出平衡的投资建议',
        backstory="""你是一名理性的投资顾问。你不会给出"强烈买入"或
        "立即卖出"这样的极端建议，而是客观分析利弊，给出有理有据的
        投资评级和风险提示。""",
        llm=llm,
        verbose=True
    )

    # ==================================================================================
    # 步骤3：定义任务
    # ==================================================================================

    task_research = Task(
        description=f'获取{symbol}的基本面数据和近一年价格走势，'
                    f'整理成结构化的数据报告。',
        expected_output='包含基本面指标和价格统计的完整数据报告',
        agent=researcher
    )

    task_analysis = Task(
        description=f'基于数据研究员提供的数据，分析{symbol}的估值水平和价格走势。'
                    f'重点关注：当前估值是否合理、价格走势的趋势和波动特征、'
                    f'与行业平均水平的比较。',
        expected_output='包含估值分析、趋势判断和风险评估的技术分析报告',
        agent=analyst,
        context=[task_research]
    )

    task_advice = Task(
        description=f'综合数据报告和技术分析，给出{symbol}的投资评级和建议。'
                    f'需包含：投资评级（买入/持有/卖出）、核心理由、'
                    f'主要风险因素、建议的操作策略。',
        expected_output='包含评级、理由和风险提示的投资建议报告',
        agent=advisor,
        context=[task_research, task_analysis]
    )

    # ==================================================================================
    # 步骤4：组装Crew
    # ==================================================================================

    crew = Crew(
        agents=[researcher, analyst, advisor],
        tasks=[task_research, task_analysis, task_advice],
        process=Process.sequential,
        verbose=True
    )

    return crew


# ==================================================================================
# 主入口
# ==================================================================================

if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    print(f"\n{'='*60}")
    print(f"  股票分析系统 - CrewAI工具调用示例")
    print(f"  分析标的: {symbol}")
    print(f"{'='*60}\n")

    crew = create_crew(symbol)
    result = crew.kickoff()

    print(f"\n{'='*60}")
    print("  最终投资建议")
    print(f"{'='*60}")
    print(result)
