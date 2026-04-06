#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_transparency.py

透明准则演示模块的单元测试。
全部使用 @patch 隔离 LLM 调用，确保测试在无 API Key 环境下可运行。
"""

import json
import sys
import os
import pytest
from unittest.mock import patch

# 确保能 import 到同级的 transparency_demo
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transparency_demo import (
    CertaintyLevel,
    TransparentResponse,
    TransparentResponseGenerator,
)


# ---------------------------------------------------------------------------
# TransparentResponse 格式化逻辑测试（纯逻辑，无需 mock）
# ---------------------------------------------------------------------------

class TestTransparentResponse:
    """测试 TransparentResponse 的格式化行为（_format 方法）。"""

    def test_certain_response_has_no_prefix(self):
        """CERTAIN 等级的回答不应添加任何不确定性前缀。"""
        resp = TransparentResponse(
            content="GIL 是 Python 的全局解释器锁。",
            certainty=CertaintyLevel.CERTAIN,
        )
        assert "推测" not in resp.formatted_text
        assert "大概率" not in resp.formatted_text
        assert "GIL 是 Python 的全局解释器锁。" in resp.formatted_text

    def test_speculative_response_has_prefix(self):
        """SPECULATIVE 等级应自动在内容前插入「推测：」前缀。"""
        resp = TransparentResponse(
            content="5 年后大模型可能会替代部分软件工程师。",
            certainty=CertaintyLevel.SPECULATIVE,
        )
        assert resp.formatted_text.startswith("推测：")

    def test_likely_response_has_likely_prefix(self):
        """LIKELY 等级应自动在内容前插入「大概率而言，」前缀。"""
        resp = TransparentResponse(
            content="异步编程通常能提升 IO 密集型应用的吞吐量。",
            certainty=CertaintyLevel.LIKELY,
        )
        assert "大概率而言，" in resp.formatted_text

    def test_out_of_scope_has_warning_prefix(self):
        """OUT_OF_SCOPE 等级应插入警告标记前缀。"""
        resp = TransparentResponse(
            content="建议咨询专业医生。",
            certainty=CertaintyLevel.OUT_OF_SCOPE,
        )
        assert "⚠️" in resp.formatted_text
        assert "超出能力范围" in resp.formatted_text

    def test_sources_appear_in_output(self):
        """有来源时，格式化输出应包含来源标注。"""
        resp = TransparentResponse(
            content="Python 是解释型语言。",
            certainty=CertaintyLevel.CERTAIN,
            sources=["Python 官方文档", "PEP 3"],
        )
        assert "来源" in resp.formatted_text
        assert "Python 官方文档" in resp.formatted_text
        assert "PEP 3" in resp.formatted_text

    def test_no_sources_no_source_line(self):
        """没有来源时，输出不应出现来源标注行。"""
        resp = TransparentResponse(
            content="Python 是解释型语言。",
            certainty=CertaintyLevel.CERTAIN,
            sources=[],
        )
        assert "来源" not in resp.formatted_text

    def test_caveats_appear_in_output(self):
        """有注意事项时，格式化输出应包含 caveats 列表。"""
        resp = TransparentResponse(
            content="异步编程通常更快。",
            certainty=CertaintyLevel.LIKELY,
            caveats=["CPU 密集型场景无效", "需要正确处理事件循环"],
        )
        assert "注意事项" in resp.formatted_text
        assert "CPU 密集型场景无效" in resp.formatted_text

    def test_output_order_sources_before_content(self):
        """方式准则：来源标注应出现在内容之前（有序输出）。"""
        resp = TransparentResponse(
            content="核心内容在这里。",
            certainty=CertaintyLevel.CERTAIN,
            sources=["某文档"],
        )
        source_pos = resp.formatted_text.index("来源")
        content_pos = resp.formatted_text.index("核心内容在这里。")
        assert source_pos < content_pos, "来源标注应出现在内容之前"


# ---------------------------------------------------------------------------
# TransparentResponseGenerator 测试（需要 mock LLM 调用）
# ---------------------------------------------------------------------------

class TestTransparentResponseGenerator:
    """测试生成器的 JSON 解析与 TransparentResponse 构建逻辑。"""

    def _make_generator(self):
        """创建一个跳过 API 检查的生成器实例。"""
        with patch("transparency_demo.validate_config", return_value=True):
            return TransparentResponseGenerator()

    def _llm_return(self, data: dict) -> str:
        """构造模拟 LLM 返回的 JSON 字符串。"""
        return json.dumps(data, ensure_ascii=False)

    def test_generate_certain_response(self):
        """生成器应正确解析 CERTAIN 等级的 JSON 输出。"""
        mock_data = {
            "content": "GIL 是全局解释器锁。",
            "certainty": "certain",
            "sources": ["Python 官方文档"],
            "caveats": [],
        }
        gen = self._make_generator()
        with patch("transparency_demo.call_model", return_value=self._llm_return(mock_data)):
            resp = gen.generate("GIL 是什么？")

        assert resp.certainty == CertaintyLevel.CERTAIN
        assert resp.content == "GIL 是全局解释器锁。"
        assert "Python 官方文档" in resp.sources
        assert "推测" not in resp.formatted_text

    def test_generate_speculative_response(self):
        """生成器应正确解析 SPECULATIVE 等级，formatted_text 含推测前缀。"""
        mock_data = {
            "content": "大模型可能在 5 年内大幅替代部分岗位。",
            "certainty": "speculative",
            "sources": [],
            "caveats": ["技术发展存在高度不确定性"],
        }
        gen = self._make_generator()
        with patch("transparency_demo.call_model", return_value=self._llm_return(mock_data)):
            resp = gen.generate("大模型会取代软件工程师吗？")

        assert resp.certainty == CertaintyLevel.SPECULATIVE
        assert resp.formatted_text.startswith("推测：")

    def test_generate_out_of_scope(self):
        """OUT_OF_SCOPE 场景：formatted_text 应包含超出能力范围的警告。"""
        mock_data = {
            "content": "建议前往正规医院就诊。",
            "certainty": "out_of_scope",
            "sources": [],
            "caveats": ["医疗诊断超出我的能力范围"],
        }
        gen = self._make_generator()
        with patch("transparency_demo.call_model", return_value=self._llm_return(mock_data)):
            resp = gen.generate("帮我判断是否需要手术。")

        assert resp.certainty == CertaintyLevel.OUT_OF_SCOPE
        assert "超出能力范围" in resp.formatted_text

    def test_unknown_certainty_falls_back_to_likely(self):
        """当大模型返回未知的 certainty 值时，应降级为 LIKELY。"""
        mock_data = {
            "content": "某个回答。",
            "certainty": "unknown_value",  # 非法值
            "sources": [],
            "caveats": [],
        }
        gen = self._make_generator()
        with patch("transparency_demo.call_model", return_value=self._llm_return(mock_data)):
            resp = gen.generate("某个问题？")

        assert resp.certainty == CertaintyLevel.LIKELY

    def test_parse_response_with_markdown_wrapper(self):
        """生成器应能处理 LLM 返回带 ```json ``` 包装的情况。"""
        mock_data = {
            "content": "内容。",
            "certainty": "certain",
            "sources": [],
            "caveats": [],
        }
        wrapped = f"```json\n{json.dumps(mock_data, ensure_ascii=False)}\n```"
        gen = self._make_generator()
        with patch("transparency_demo.call_model", return_value=wrapped):
            resp = gen.generate("问题？")

        assert resp.certainty == CertaintyLevel.CERTAIN

    def test_parse_invalid_json_raises_value_error(self):
        """LLM 返回无效 JSON 时应抛出 ValueError。"""
        gen = self._make_generator()
        with patch("transparency_demo.call_model", return_value="这不是 JSON"):
            with pytest.raises(ValueError, match="无法解析"):
                gen.generate("问题？")
