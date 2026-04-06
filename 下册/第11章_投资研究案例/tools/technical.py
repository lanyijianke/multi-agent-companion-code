#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 技术指标工具

提供技术分析和风险评估所需的指标计算功能
- calculate_technical_indicators: 计算 MACD、RSI、均线等技术指标
- calculate_risk_metrics: 计算波动率、最大回撤等风险指标

使用 ta 库进行技术指标计算，yfinance 获取价格数据
"""
from typing import Dict, Any, List

# 尝试导入依赖库
try:
    import yfinance as yf
    import pandas as pd
    import ta
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    DEPENDENCIES_AVAILABLE = False
    print(f"⚠️  部分依赖未安装: {e}")
    print("   安装命令: pip install yfinance pandas ta")


# 模拟技术指标数据
MOCK_TECHNICAL_DATA = {
    "AAPL": {
        "current_price": 178.50,
        "sma_20": 175.30,
        "sma_50": 172.80,
        "macd": 1.25,
        "macd_signal": 0.85,
        "macd_histogram": 0.40,
        "rsi": 58.5,
        "bb_upper": 185.20,
        "bb_middle": 175.30,
        "bb_lower": 165.40,
        "analysis_points": [
            "价格站上均线系统，短期和中期趋势向上",
            "MACD金叉，短期动能向上",
            "RSI为58.5，处于中性区域"
        ]
    },
    "MSFT": {
        "current_price": 378.90,
        "sma_20": 372.50,
        "sma_50": 365.20,
        "macd": 2.80,
        "macd_signal": 2.15,
        "macd_histogram": 0.65,
        "rsi": 62.3,
        "bb_upper": 390.50,
        "bb_middle": 372.50,
        "bb_lower": 354.50,
        "analysis_points": [
            "价格站上均线系统，短期和中期趋势向上",
            "MACD金叉，短期动能向上",
            "RSI为62.3，接近超买区域"
        ]
    },
    "GOOGL": {
        "current_price": 141.80,
        "sma_20": 138.50,
        "sma_50": 135.20,
        "macd": 0.95,
        "macd_signal": 1.20,
        "macd_histogram": -0.25,
        "rsi": 52.1,
        "bb_upper": 148.30,
        "bb_middle": 138.50,
        "bb_lower": 128.70,
        "analysis_points": [
            "价格站上均线系统，短期和中期趋势向上",
            "MACD死叉，短期动能向下",
            "RSI为52.1，处于中性区域"
        ]
    },
}

MOCK_RISK_DATA = {
    "AAPL": {
        "volatility_annual": 25.3,
        "max_drawdown": -18.5,
        "downside_volatility": 18.2,
        "beta": 1.25,
        "risk_points": [
            "年化波动率25.3%，波动性中等",
            "最大回撤-18.5%，风险可控",
            "Beta值1.25，对市场波动敏感度适中"
        ]
    },
    "MSFT": {
        "volatility_annual": 22.8,
        "max_drawdown": -15.2,
        "downside_volatility": 16.5,
        "beta": 1.05,
        "risk_points": [
            "年化波动率22.8%，波动性中等",
            "最大回撤-15.2%，风险较低",
            "Beta值1.05，与市场波动基本同步"
        ]
    },
    "GOOGL": {
        "volatility_annual": 28.5,
        "max_drawdown": -22.3,
        "downside_volatility": 20.8,
        "beta": 1.15,
        "risk_points": [
            "年化波动率28.5%，波动性中等",
            "最大回撤-22.3%，历史上有一定下跌风险",
            "Beta值1.15，对市场波动敏感度略高"
        ]
    },
}


def calculate_technical_indicators(symbol: str, period: str = "6mo") -> Dict[str, Any]:
    """
    计算核心技术指标
    
    这个函数计算投资分析中常用的技术指标，包括移动平均线、MACD、RSI、
    布林带等。技术分析师使用这些指标来判断趋势和买卖时机。
    
    参数:
        symbol: 股票代码
        period: 分析周期，如 "3mo"、"6mo"、"1y"
        
    返回:
        包含各种技术指标的字典
    """
    symbol = symbol.upper().strip()
    
    # 如果依赖不可用，使用模拟数据
    if not DEPENDENCIES_AVAILABLE:
        return _get_mock_technical(symbol)
    
    try:
        stock = yf.Ticker(symbol)
        df = stock.history(period=period)
        
        if df.empty or len(df) < 50:
            # 数据不足，使用模拟数据
            if symbol in MOCK_TECHNICAL_DATA:
                return _get_mock_technical(symbol)
            return {"status": "error", "message": f"无法获取 {symbol} 的足够数据进行技术分析"}
        
        close = df["Close"]
        
        # 计算移动平均线
        sma_20 = ta.trend.sma_indicator(close, window=20).iloc[-1]
        sma_50 = ta.trend.sma_indicator(close, window=50).iloc[-1]
        
        # 计算 MACD
        macd_indicator = ta.trend.MACD(close)
        macd_value = macd_indicator.macd().iloc[-1]
        macd_signal = macd_indicator.macd_signal().iloc[-1]
        macd_hist = macd_indicator.macd_diff().iloc[-1]
        
        # 计算 RSI
        rsi = ta.momentum.RSIIndicator(close).rsi().iloc[-1]
        
        # 计算布林带
        bollinger = ta.volatility.BollingerBands(close)
        bb_upper = bollinger.bollinger_hband().iloc[-1]
        bb_lower = bollinger.bollinger_lband().iloc[-1]
        bb_middle = bollinger.bollinger_mavg().iloc[-1]
        
        current_price = close.iloc[-1]
        
        # 生成技术面分析要点
        analysis_points = _generate_technical_analysis(
            current_price, sma_20, sma_50, macd_value, macd_signal, rsi
        )
        
        result = {
            "symbol": symbol,
            "current_price": float(current_price),
            "indicators": {
                "sma_20": float(sma_20),
                "sma_50": float(sma_50),
                "macd": float(macd_value),
                "macd_signal": float(macd_signal),
                "macd_histogram": float(macd_hist),
                "rsi": float(rsi),
                "bb_upper": float(bb_upper),
                "bb_middle": float(bb_middle),
                "bb_lower": float(bb_lower),
            },
            "analysis_points": analysis_points,
        }
        
        return {"status": "success", "data": result}
        
    except Exception as e:
        if symbol in MOCK_TECHNICAL_DATA:
            print(f"⚠️  真实数据计算失败，使用模拟数据: {e}")
            return _get_mock_technical(symbol)
        return {"status": "error", "message": f"计算技术指标时出错: {str(e)}"}


def _generate_technical_analysis(
    price: float, sma_20: float, sma_50: float, 
    macd: float, macd_signal: float, rsi: float
) -> List[str]:
    """生成技术面分析要点"""
    points = []
    
    # 均线分析
    if price > sma_20 > sma_50:
        points.append("价格站上均线系统，短期和中期趋势向上")
    elif price < sma_20 < sma_50:
        points.append("价格跌破均线系统，短期和中期趋势向下")
    elif price > sma_20:
        points.append("价格高于20日均线，短期趋势向上")
    else:
        points.append("价格低于20日均线，短期趋势向下")
    
    # MACD 分析
    if macd > macd_signal:
        points.append("MACD金叉，短期动能向上")
    else:
        points.append("MACD死叉，短期动能向下")
    
    # RSI 分析
    if rsi > 70:
        points.append(f"RSI为{rsi:.1f}，处于超买区域，注意回调风险")
    elif rsi < 30:
        points.append(f"RSI为{rsi:.1f}，处于超卖区域，可能存在反弹机会")
    else:
        points.append(f"RSI为{rsi:.1f}，处于中性区域")
    
    return points


def _get_mock_technical(symbol: str) -> Dict[str, Any]:
    """获取模拟技术指标数据"""
    if symbol not in MOCK_TECHNICAL_DATA:
        return {
            "status": "error",
            "message": f"模拟数据中不包含 {symbol}，支持的股票: {list(MOCK_TECHNICAL_DATA.keys())}"
        }
    
    mock = MOCK_TECHNICAL_DATA[symbol]
    
    result = {
        "symbol": symbol,
        "current_price": mock["current_price"],
        "indicators": {
            "sma_20": mock["sma_20"],
            "sma_50": mock["sma_50"],
            "macd": mock["macd"],
            "macd_signal": mock["macd_signal"],
            "macd_histogram": mock["macd_histogram"],
            "rsi": mock["rsi"],
            "bb_upper": mock["bb_upper"],
            "bb_middle": mock["bb_middle"],
            "bb_lower": mock["bb_lower"],
        },
        "analysis_points": mock["analysis_points"],
    }
    
    return {"status": "success", "data": result, "note": "使用模拟数据"}


def calculate_risk_metrics(symbol: str, period: str = "1y") -> Dict[str, Any]:
    """
    计算风险相关指标
    
    这个函数计算投资风险评估所需的核心指标，包括波动率、最大回撤、
    Beta值等。风险评估师使用这些指标来评估投资风险。
    
    参数:
        symbol: 股票代码
        period: 分析周期
        
    返回:
        包含风险指标的字典
    """
    symbol = symbol.upper().strip()
    
    # 如果依赖不可用，使用模拟数据
    if not DEPENDENCIES_AVAILABLE:
        return _get_mock_risk(symbol)
    
    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period=period)
        
        if hist.empty or len(hist) < 20:
            if symbol in MOCK_RISK_DATA:
                return _get_mock_risk(symbol)
            return {"status": "error", "message": f"无法获取 {symbol} 的足够数据进行风险分析"}
        
        close = hist["Close"]
        daily_returns = close.pct_change().dropna()
        
        # 计算波动率（年化）
        volatility = daily_returns.std() * (252 ** 0.5) * 100
        
        # 计算最大回撤
        cumulative = (1 + daily_returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # 计算下行波动率
        negative_returns = daily_returns[daily_returns < 0]
        downside_volatility = negative_returns.std() * (252 ** 0.5) * 100 if len(negative_returns) > 0 else 0
        
        # 获取 Beta（如果可用）
        info = stock.info
        beta = info.get("beta")
        
        # 风险评估要点
        risk_points = _generate_risk_analysis(volatility, max_drawdown, beta)
        
        result = {
            "symbol": symbol,
            "risk_metrics": {
                "volatility_annual": float(volatility),
                "max_drawdown": float(max_drawdown),
                "downside_volatility": float(downside_volatility),
                "beta": beta,
            },
            "risk_points": risk_points,
        }
        
        return {"status": "success", "data": result}
        
    except Exception as e:
        if symbol in MOCK_RISK_DATA:
            print(f"⚠️  真实数据计算失败，使用模拟数据: {e}")
            return _get_mock_risk(symbol)
        return {"status": "error", "message": f"计算风险指标时出错: {str(e)}"}


def _generate_risk_analysis(volatility: float, max_drawdown: float, beta: float = None) -> List[str]:
    """生成风险分析要点"""
    points = []
    
    # 波动率分析
    if volatility > 40:
        points.append(f"年化波动率{volatility:.1f}%，属于高波动股票，风险较大")
    elif volatility > 25:
        points.append(f"年化波动率{volatility:.1f}%，波动性中等")
    else:
        points.append(f"年化波动率{volatility:.1f}%，波动性较低，相对稳定")
    
    # 最大回撤分析
    if max_drawdown < -30:
        points.append(f"最大回撤{max_drawdown:.1f}%，历史上有较大下跌风险")
    elif max_drawdown < -20:
        points.append(f"最大回撤{max_drawdown:.1f}%，有一定下跌风险")
    else:
        points.append(f"最大回撤{max_drawdown:.1f}%，风险相对可控")
    
    # Beta 分析
    if beta:
        if beta > 1.5:
            points.append(f"Beta值{beta:.2f}，对市场波动敏感度较高")
        elif beta > 1.0:
            points.append(f"Beta值{beta:.2f}，对市场波动敏感度适中")
        else:
            points.append(f"Beta值{beta:.2f}，波动性低于市场平均")
    
    return points


def _get_mock_risk(symbol: str) -> Dict[str, Any]:
    """获取模拟风险指标数据"""
    if symbol not in MOCK_RISK_DATA:
        return {
            "status": "error",
            "message": f"模拟数据中不包含 {symbol}，支持的股票: {list(MOCK_RISK_DATA.keys())}"
        }
    
    mock = MOCK_RISK_DATA[symbol]
    
    result = {
        "symbol": symbol,
        "risk_metrics": {
            "volatility_annual": mock["volatility_annual"],
            "max_drawdown": mock["max_drawdown"],
            "downside_volatility": mock["downside_volatility"],
            "beta": mock["beta"],
        },
        "risk_points": mock["risk_points"],
    }
    
    return {"status": "success", "data": result, "note": "使用模拟数据"}


if __name__ == "__main__":
    # 测试技术指标计算
    print("=== 技术指标工具测试 ===\n")
    
    for symbol in ["AAPL", "MSFT"]:
        print(f"--- {symbol} 技术指标 ---")
        tech = calculate_technical_indicators(symbol)
        if tech["status"] == "success":
            data = tech["data"]
            print(f"  当前价格: ${data['current_price']:.2f}")
            print(f"  RSI: {data['indicators']['rsi']:.1f}")
            print(f"  分析要点:")
            for point in data["analysis_points"]:
                print(f"    - {point}")
        else:
            print(f"  错误: {tech['message']}")
        print()
    
    print("--- AAPL 风险指标 ---")
    risk = calculate_risk_metrics("AAPL")
    if risk["status"] == "success":
        data = risk["data"]
        print(f"  年化波动率: {data['risk_metrics']['volatility_annual']:.1f}%")
        print(f"  最大回撤: {data['risk_metrics']['max_drawdown']:.1f}%")
        print(f"  风险要点:")
        for point in data["risk_points"]:
            print(f"    - {point}")
