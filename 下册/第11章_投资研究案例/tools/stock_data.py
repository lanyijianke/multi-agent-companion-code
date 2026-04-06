#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 股票数据工具

提供股票基本信息和历史价格数据的获取功能
- get_stock_info: 获取股票基本信息和估值数据
- get_price_history: 获取历史价格数据和统计信息

使用 yfinance 作为数据源，支持全球主要市场的股票
"""
from typing import Dict, Any

# 尝试导入 yfinance，如果未安装则使用模拟数据
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("⚠️  yfinance 未安装，将使用模拟数据。安装命令: pip install yfinance")


# 模拟数据，用于演示和测试
MOCK_STOCK_DATA = {
    "AAPL": {
        "name": "Apple Inc.",
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "current_price": 178.50,
        "market_cap": 2800000000000,
        "pe_ratio": 28.5,
        "forward_pe": 26.2,
        "pb_ratio": 45.3,
        "profit_margin": 0.253,
        "revenue_growth": 0.082,
        "52week_high": 199.62,
        "52week_low": 164.08,
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "sector": "Technology",
        "industry": "Software - Infrastructure",
        "current_price": 378.90,
        "market_cap": 2810000000000,
        "pe_ratio": 35.2,
        "forward_pe": 31.8,
        "pb_ratio": 12.1,
        "profit_margin": 0.362,
        "revenue_growth": 0.127,
        "52week_high": 384.30,
        "52week_low": 309.45,
    },
    "GOOGL": {
        "name": "Alphabet Inc.",
        "sector": "Communication Services",
        "industry": "Internet Content & Information",
        "current_price": 141.80,
        "market_cap": 1780000000000,
        "pe_ratio": 24.3,
        "forward_pe": 21.5,
        "pb_ratio": 6.2,
        "profit_margin": 0.241,
        "revenue_growth": 0.115,
        "52week_high": 153.78,
        "52week_low": 115.35,
    },
}


def get_stock_info(symbol: str) -> Dict[str, Any]:
    """
    获取股票基本信息和实时估值数据
    
    这个函数从 Yahoo Finance 获取股票的核心财务指标，包括当前价格、
    市值、市盈率、市净率等。这些数据是基本面分析的基础。
    
    参数:
        symbol: 股票代码，如 "AAPL"、"MSFT"
        
    返回:
        包含股票基本信息的字典，格式:
        {
            "status": "success" | "error",
            "data": {...} | None,
            "message": str (仅在 error 时)
        }
    """
    symbol = symbol.upper().strip()
    
    # 如果 yfinance 不可用，使用模拟数据
    if not YFINANCE_AVAILABLE:
        return _get_mock_stock_info(symbol)
    
    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        
        # 检查是否获取到有效数据
        if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
            # 尝试使用模拟数据
            if symbol in MOCK_STOCK_DATA:
                return _get_mock_stock_info(symbol)
            return {"status": "error", "message": f"无法获取 {symbol} 的数据，请检查股票代码是否正确"}
        
        result = {
            "symbol": symbol,
            "name": info.get("longName") or info.get("shortName") or symbol,
            "sector": info.get("sector", "未知"),
            "industry": info.get("industry", "未知"),
            "current_price": info.get("currentPrice") or info.get("regularMarketPrice", 0),
            "market_cap": info.get("marketCap", 0),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "pb_ratio": info.get("priceToBook"),
            "profit_margin": info.get("profitMargins"),
            "revenue_growth": info.get("revenueGrowth"),
            "52week_high": info.get("fiftyTwoWeekHigh", 0),
            "52week_low": info.get("fiftyTwoWeekLow", 0),
        }
        
        return {"status": "success", "data": result}
        
    except Exception as e:
        # 出错时尝试使用模拟数据
        if symbol in MOCK_STOCK_DATA:
            print(f"⚠️  真实数据获取失败，使用模拟数据: {e}")
            return _get_mock_stock_info(symbol)
        return {"status": "error", "message": f"获取数据时出错: {str(e)}"}


def _get_mock_stock_info(symbol: str) -> Dict[str, Any]:
    """获取模拟股票数据"""
    if symbol not in MOCK_STOCK_DATA:
        return {
            "status": "error", 
            "message": f"模拟数据中不包含 {symbol}，支持的股票: {list(MOCK_STOCK_DATA.keys())}"
        }
    
    data = MOCK_STOCK_DATA[symbol].copy()
    data["symbol"] = symbol
    
    return {"status": "success", "data": data, "note": "使用模拟数据"}


def get_price_history(symbol: str, period: str = "1y") -> Dict[str, Any]:
    """
    获取历史价格数据和统计信息
    
    这个函数下载指定周期的历史价格数据，并计算基础统计指标，
    如收益率、波动率等。这些数据用于技术分析和风险评估。
    
    参数:
        symbol: 股票代码
        period: 时间周期，如 "1mo"、"3mo"、"6mo"、"1y"
        
    返回:
        包含历史价格统计的字典
    """
    symbol = symbol.upper().strip()
    
    # 如果 yfinance 不可用，返回模拟统计
    if not YFINANCE_AVAILABLE:
        return _get_mock_price_history(symbol, period)
    
    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period=period)
        
        if hist.empty:
            # 尝试使用模拟数据
            if symbol in MOCK_STOCK_DATA:
                return _get_mock_price_history(symbol, period)
            return {"status": "error", "message": f"无法获取 {symbol} 的历史数据"}
        
        # 计算基础统计
        latest_price = hist["Close"].iloc[-1]
        start_price = hist["Close"].iloc[0]
        returns = (latest_price - start_price) / start_price * 100
        
        # 计算年化波动率
        daily_returns = hist["Close"].pct_change().dropna()
        volatility = daily_returns.std() * (252 ** 0.5) * 100
        
        result = {
            "symbol": symbol,
            "period": period,
            "latest_price": float(latest_price),
            "start_price": float(start_price),
            "period_return": float(returns),
            "volatility_annual": float(volatility),
            "high": float(hist["High"].max()),
            "low": float(hist["Low"].min()),
            "avg_volume": float(hist["Volume"].mean()),
            "data_points": len(hist),
        }
        
        return {"status": "success", "data": result}
        
    except Exception as e:
        if symbol in MOCK_STOCK_DATA:
            print(f"⚠️  真实数据获取失败，使用模拟数据: {e}")
            return _get_mock_price_history(symbol, period)
        return {"status": "error", "message": f"获取历史数据时出错: {str(e)}"}


def _get_mock_price_history(symbol: str, period: str) -> Dict[str, Any]:
    """获取模拟历史价格统计"""
    if symbol not in MOCK_STOCK_DATA:
        return {
            "status": "error",
            "message": f"模拟数据中不包含 {symbol}"
        }
    
    mock = MOCK_STOCK_DATA[symbol]
    current = mock["current_price"]
    
    # 根据周期模拟不同的收益率
    period_returns = {
        "1mo": 2.5,
        "3mo": 8.2,
        "6mo": 15.3,
        "1y": 28.7,
    }
    
    return_pct = period_returns.get(period, 20.0)
    start_price = current / (1 + return_pct / 100)
    
    result = {
        "symbol": symbol,
        "period": period,
        "latest_price": current,
        "start_price": round(start_price, 2),
        "period_return": return_pct,
        "volatility_annual": 25.3,  # 模拟波动率
        "high": mock["52week_high"],
        "low": mock["52week_low"],
        "avg_volume": 50000000,
        "data_points": {"1mo": 21, "3mo": 63, "6mo": 126, "1y": 252}.get(period, 252),
    }
    
    return {"status": "success", "data": result, "note": "使用模拟数据"}


if __name__ == "__main__":
    # 测试数据获取
    print("=== 股票数据工具测试 ===\n")
    
    for symbol in ["AAPL", "MSFT", "INVALID"]:
        print(f"--- {symbol} ---")
        info = get_stock_info(symbol)
        if info["status"] == "success":
            data = info["data"]
            print(f"  名称: {data['name']}")
            print(f"  当前价格: ${data['current_price']:.2f}")
            print(f"  市盈率: {data['pe_ratio']}")
        else:
            print(f"  错误: {info['message']}")
        print()
