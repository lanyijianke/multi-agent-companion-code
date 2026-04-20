#!/usr/bin/env python3
"""
测试 mcp_server 模块
"""

import json
import os
import sys
from requests import Response
from unittest.mock import patch


sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_tools.mcp_server import get_weather


def _build_wttr_response(weather_text: str) -> Response:
    response = Response()
    response.status_code = 200
    response.headers["content-type"] = "application/text"
    payload = {
        "current_condition": [{
            "lang_zh": [{"value": weather_text}],
            "temp_C": "14",
            "FeelsLikeC": "12",
            "humidity": "77",
            "windspeedKmph": "24",
        }]
    }
    response._content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    response.encoding = "ISO-8859-1"
    return response


def test_get_weather_decodes_chinese_text_from_utf8_response():
    """测试天气工具会修正错误编码，保留中文天气描述"""
    mocked_response = _build_wttr_response("多云")

    with patch("model_tools.mcp_server.requests.get", return_value=mocked_response):
        result = json.loads(get_weather("北京"))

    assert result["location"] == "北京"
    assert result["weather"] == "多云"
