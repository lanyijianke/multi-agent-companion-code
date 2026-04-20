"""
制作者-检查者模式测试套件

测试覆盖:
1. JSON 解析器的鲁棒性
2. AuditRecord 和 SessionState 数据模型
3. 检查者审计逻辑
"""

import pytest
import json
from datetime import datetime, timedelta
from unittest.mock import MagicMock, AsyncMock

# 导入待测试的模块
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import maker_checker_scratch_demo as maker_checker_demo

from maker_checker_scratch_demo import (
    AuditStatus,
    AuditRecord,
    SessionState,
    AdvancedChecker,
    CommitteeChecker,
    FactCheckerTool,
    FailureCategory,
    Maker,
)


# ============================================================================
# 第一部分：JSON 解析器测试
# ============================================================================

class TestJsonParser:
    """测试检查者的 JSON 解析能力"""
    
    @pytest.fixture
    def checker(self):
        """创建一个测试用的 AdvancedChecker 实例"""
        mock_client = MagicMock()
        return AdvancedChecker(mock_client)
    
    def test_parse_clean_json(self, checker):
        """测试解析干净的 JSON"""
        response = '{"status": "pass", "suggestions": []}'
        result = checker._parse_json(response)
        
        assert result["status"] == "pass"
        assert result["suggestions"] == []
    
    def test_parse_json_with_markdown_code_block(self, checker):
        """测试解析包含 Markdown 代码块的 JSON"""
        response = '''
这是审计结果:
```json
{"status": "fail", "suggestions": ["字数超限"]}
```
以上是审计意见。
'''
        result = checker._parse_json(response)
        
        assert result["status"] == "fail"
        assert "字数超限" in result["suggestions"]
    
    def test_parse_json_with_prefix_suffix(self, checker):
        """测试解析前后有多余文字的 JSON"""
        response = '审计结果如下：{"status": "pass", "suggestions": []}，请查收。'
        result = checker._parse_json(response)
        
        assert result["status"] == "pass"
    
    def test_parse_invalid_json(self, checker):
        """测试解析无效 JSON 返回空字典"""
        response = "这不是一个有效的 JSON 响应"
        result = checker._parse_json(response)
        
        assert result == {}
    
    def test_parse_empty_response(self, checker):
        """测试解析空响应"""
        result = checker._parse_json("")
        assert result == {}
    
    def test_parse_json_with_generic_code_block(self, checker):
        """测试解析通用代码块包裹的 JSON"""
        response = '''
```
{"status": "pass", "suggestions": ["表现优秀"]}
```
'''
        result = checker._parse_json(response)
        
        assert result["status"] == "pass"
        assert "表现优秀" in result["suggestions"]


# ============================================================================
# 第二部分：数据模型测试
# ============================================================================

class TestAuditRecord:
    """测试审计记录数据模型"""
    
    def test_create_audit_record(self):
        """测试创建基本审计记录"""
        record = AuditRecord(
            round_index=1,
            content="测试内容",
            is_pass=True,
            suggestions=[]
        )
        
        assert record.round_index == 1
        assert record.content == "测试内容"
        assert record.is_pass is True
        assert record.status == AuditStatus.PENDING
    
    def test_audit_record_with_suggestions(self):
        """测试带建议的审计记录"""
        suggestions = ["建议1", "建议2"]
        record = AuditRecord(
            round_index=2,
            content="待修改内容",
            is_pass=False,
            suggestions=suggestions,
            status=AuditStatus.FAILED
        )
        
        assert record.is_pass is False
        assert len(record.suggestions) == 2
        assert record.status == AuditStatus.FAILED
    
    def test_audit_record_timestamps(self):
        """测试审计记录时间戳"""
        record = AuditRecord(
            round_index=1,
            content="测试",
            is_pass=True,
        )
        
        # created_at 是 ISO 格式字符串，由 default_factory 自动生成
        assert isinstance(record.created_at, str)
        datetime.fromisoformat(record.created_at)  # 确保可以解析


class TestSessionState:
    """测试会话状态数据模型"""
    
    def test_create_session_state(self):
        """测试创建基本会话状态"""
        state = SessionState(requirement="写一段文案")
        
        assert state.requirement == "写一段文案"
        assert state.final_content == ""
        assert state.audit_history == []
        assert state.is_success is False
    
    def test_duration_seconds(self):
        """测试执行时长计算"""
        state = SessionState(requirement="测试")
        # duration_seconds 是 @property，通过 audit_history 的时间戳计算
        assert state.duration_seconds == 0.0
    
    def test_duration_seconds_with_history(self):
        """测试有审计历史时的执行时长"""
        state = SessionState(requirement="测试")
        state.audit_history.append(AuditRecord(
            round_index=1, content="test1", is_pass=False
        ))
        # 此时只有一条记录，时长应为 0(start==end)
        assert state.duration_seconds >= 0.0
    
    def test_summary_output(self):
        """测试摘要输出格式"""
        state = SessionState(
            requirement="写一段文案",
            final_content="最终文案内容",
            total_rounds=2,
            max_rounds=3,
            is_success=True,
        )
        
        # 添加一条审计记录
        state.audit_history.append(AuditRecord(
            round_index=1,
            content="初稿内容",
            is_pass=False,
            suggestions=["需要修改"]
        ))
        state.audit_history.append(AuditRecord(
            round_index=2,
            content="最终文案内容",
            is_pass=True,
            suggestions=[]
        ))
        
        summary = state.summary()
        
        assert "Maker-Checker" in summary
        assert "审计通过" in summary
        assert "2/3" in summary
    
    def test_summary_output_failed(self):
        """测试失败状态的摘要输出"""
        state = SessionState(
            requirement="写一段文案",
            final_content="未通过的内容",
            is_success=False,
        )
        
        summary = state.summary()
        
        assert "未能通过" in summary


# ============================================================================
# 第三部分：智能体逻辑测试
# ============================================================================

class TestAdvancedChecker:
    """测试高级检查者智能体"""
    
    def test_checker_initialization(self):
        """测试检查者初始化"""
        mock_client = MagicMock()
        checker = AdvancedChecker(mock_client)
        
        assert checker.client == mock_client
        assert checker.tool is not None
    
    def test_checker_has_system_prompt(self):
        """测试检查者有系统提示词"""
        mock_client = MagicMock()
        checker = AdvancedChecker(mock_client)
        
        assert len(checker.system_prompt) > 0
        assert "审计" in checker.system_prompt or "验证" in checker.system_prompt


class TestFactCheckerTool:
    """测试事实核查工具"""

    def test_dolphin_correction_statement_should_pass(self):
        """纠错表述不应被误判为事实错误"""
        tool = FactCheckerTool()

        is_valid, evidence = tool.verify_claim("海豚不是鱼类，而是哺乳动物。")

        assert is_valid is True
        assert "Verified" in evidence


class TestCommitteeChecker:
    """测试委员会检查者"""

    @pytest.mark.asyncio
    async def test_compliance_violation_is_instruction_failure(self):
        """合规绝对化用语应归类为指令遵循失效"""
        checker = CommitteeChecker(MagicMock())

        record = await checker.check("行业第一，卓越之选", round_index=1)

        assert record.is_pass is False
        assert record.failure_category == FailureCategory.INSTRUCTION_FOLLOWING


class TestRoundComparisonSummary:
    """测试轮次对比结论"""

    def test_advanced_maker_more_rounds_has_explicit_summary(self):
        """AdvancedMaker 轮次更多时应给出明确说明"""
        summary = maker_checker_demo.summarize_round_comparison(
            basic_rounds=1, advanced_rounds=2
        )

        assert "反而增加了轮次" in summary


class TestMaker:
    """测试制作者智能体"""
    
    @pytest.mark.asyncio
    async def test_create_initial_content(self):
        """测试生成初始内容"""
        mock_client = MagicMock()
        mock_client.call_model = MagicMock(return_value="  生成的内容  ")
        
        maker = Maker(mock_client)
        result = await maker.create("写一段文案")
        
        assert result == "生成的内容"
        mock_client.call_model.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_create_with_feedback(self):
        """测试基于反馈修订"""
        mock_client = MagicMock()
        mock_client.call_model = MagicMock(return_value="修订后的内容")
        
        maker = Maker(mock_client)
        result = await maker.create("写一段文案", feedback=["需要更简洁"])
        
        assert result == "修订后的内容"
        # 验证 prompt 中包含反馈信息
        call_args = mock_client.call_model.call_args
        assert "需要更简洁" in call_args.kwargs.get("prompt", call_args.args[0] if call_args.args else "")


# ============================================================================
# 运行测试
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
