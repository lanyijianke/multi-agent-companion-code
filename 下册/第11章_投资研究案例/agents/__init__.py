#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 智能体模块

定义投资研究团队的四个专业智能体:
- 基本面分析师: 专注财务数据和估值分析
- 技术分析师: 专注价格走势和技术指标
- 风险评估师: 专注风险识别和评估
- 投资顾问: 综合各方观点给出建议

适配 AutoGen 0.4+ 新版本 API
"""
from .fundamentals import create_fundamentals_analyst, create_model_client
from .technical import create_technical_analyst
from .risk import create_risk_assessor
from .advisor import create_investment_advisor

__all__ = [
    "create_fundamentals_analyst",
    "create_technical_analyst",
    "create_risk_assessor",
    "create_investment_advisor",
    "create_model_client",
]
