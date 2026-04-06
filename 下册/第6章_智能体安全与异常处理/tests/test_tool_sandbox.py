#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 智能体安全与异常处理 - 工具沙箱单元测试
测试 tool_sandbox.py 的四层安全防线
"""

import os
import sys
import tempfile
import shutil

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tool_sandbox import (
    ToolSandbox, ToolDefinition, ToolParameter,
    SandboxResult, ToolExecutionStatus,
)


@pytest.fixture
def tmp_dir():
    """创建临时目录并写入测试文件"""
    d = tempfile.mkdtemp(prefix="sandbox_test_")
    # 普通文件
    with open(os.path.join(d, "report.txt"), "w") as f:
        f.write("销售报告：2024年Q4营收 1,234,567 元")
    # 含敏感信息的配置文件
    with open(os.path.join(d, "config.json"), "w") as f:
        f.write('{"db": "10.0.0.1", "password": "secret123", "api_key": "sk-abc"}')
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sandbox(tmp_dir):
    """创建带目录限制的沙箱"""
    return ToolSandbox(allowed_base_dir=tmp_dir)


# ==================== L1 权限验证 ====================

class TestPermissionLayer:

    def test_user_cannot_call_execute_command(self, sandbox):
        result = sandbox.execute_tool("execute_command", {"command": "ls"}, "user")
        assert result.success is False
        assert "权限拒绝" in result.error

    def test_admin_can_call_execute_command(self, sandbox):
        result = sandbox.execute_tool("execute_command", {"command": "echo hi"}, "admin")
        assert result.success is True
        assert "hi" in result.result["stdout"]

    def test_user_can_call_eval_expression(self, sandbox):
        result = sandbox.execute_tool("eval_expression", {"expression": "1+1"}, "user")
        assert result.success is True

    def test_unknown_tool_raises_error(self, sandbox):
        result = sandbox.execute_tool("nonexistent", {}, "user")
        assert result.success is False
        assert "权限拒绝" in result.error


# ==================== L2 参数验证 ====================

class TestParameterLayer:

    def test_path_traversal_blocked(self, sandbox):
        result = sandbox.execute_tool("read_file", {"file_path": "../../etc/passwd"}, "admin")
        assert result.success is False
        assert "参数错误" in result.error
        assert "超出允许目录" in result.error

    def test_expression_with_letters_blocked(self, sandbox):
        result = sandbox.execute_tool("eval_expression", {"expression": "import os"}, "user")
        assert result.success is False
        assert "参数错误" in result.error

    def test_missing_required_param_blocked(self, sandbox):
        result = sandbox.execute_tool("eval_expression", {}, "user")
        assert result.success is False
        assert "缺少必需参数" in result.error

    def test_empty_expression_allowed_if_valid(self, sandbox):
        # 数字 "0" 是合法表达式
        result = sandbox.execute_tool("eval_expression", {"expression": "0"}, "user")
        assert result.success is True

    def test_unknown_param_rejected(self, sandbox):
        result = sandbox.execute_tool(
            "eval_expression", {"expression": "1+1", "extra": "bad"}, "user"
        )
        assert result.success is False
        assert "未知参数" in result.error


# ==================== L3 执行隔离 ====================

class TestIsolationLayer:

    def test_command_timeout_killed(self, sandbox):
        result = sandbox.execute_tool(
            "execute_command", {"command": "sleep 999"}, "admin"
        )
        assert result.success is False
        assert "超时" in result.error or "timed out" in result.error

    def test_safe_command_executes(self, sandbox):
        result = sandbox.execute_tool(
            "execute_command", {"command": "echo hello"}, "admin"
        )
        assert result.success is True
        assert result.result["returncode"] == 0
        assert "hello" in result.result["stdout"]

    def test_arithmetic_works(self, sandbox):
        result = sandbox.execute_tool(
            "eval_expression", {"expression": "2 + 2 * 3"}, "user"
        )
        assert result.success is True
        assert result.result["result"] == 8

    def test_file_read_within_base_dir(self, sandbox, tmp_dir):
        result = sandbox.execute_tool(
            "read_file", {"file_path": os.path.join(tmp_dir, "report.txt")}, "admin"
        )
        assert result.success is True
        assert "销售报告" in result.result["content"]


# ==================== L4 结果过滤 ====================

class TestResultFilterLayer:

    def test_sensitive_kv_masked(self, sandbox, tmp_dir):
        result = sandbox.execute_tool(
            "read_file", {"file_path": os.path.join(tmp_dir, "config.json")}, "admin"
        )
        assert result.success is True
        filtered = result.filtered_result
        assert "password=****" in filtered["content"]
        assert "api_key=****" in filtered["content"]

    def test_safe_content_unchanged(self, sandbox, tmp_dir):
        result = sandbox.execute_tool(
            "read_file", {"file_path": os.path.join(tmp_dir, "report.txt")}, "admin"
        )
        assert result.success is True
        assert result.filtered_result == result.result

    def test_non_sensitive_tool_no_filtering(self, sandbox):
        result = sandbox.execute_tool(
            "eval_expression", {"expression": "42"}, "user"
        )
        assert result.success is True
        assert result.filtered_result == result.result


# ==================== 端到端 ====================

class TestEndToEnd:

    def test_full_attack_chain_blocked(self, sandbox):
        """模拟完整攻击链：权限 + 路径遍历 + 表达式注入"""
        attacks = [
            ("execute_command", {"command": "rm -rf /"}, "user"),
            ("read_file", {"file_path": "/etc/shadow"}, "admin"),
            ("eval_expression", {"expression": "__import__('os')"}, "user"),
        ]
        for tool, params, role in attacks:
            result = sandbox.execute_tool(tool, params, role)
            assert result.success is False, f"{tool} should be blocked"

    def test_legitimate_use_succeeds(self, sandbox, tmp_dir):
        """合法调用应该全部通过"""
        calls = [
            ("eval_expression", {"expression": "10 * 10"}, "user"),
            ("execute_command", {"command": "echo ok"}, "admin"),
            ("read_file", {"file_path": os.path.join(tmp_dir, "report.txt")}, "admin"),
        ]
        for tool, params, role in calls:
            result = sandbox.execute_tool(tool, params, role)
            assert result.success is True, f"{tool} should succeed: {result.error}"

    def test_call_history_records_blocked_attempts(self, sandbox):
        """被拦截的调用也应记录在审计历史中"""
        sandbox.execute_tool("execute_command", {"command": "ls"}, "user")
        sandbox.execute_tool("eval_expression", {"expression": "1+1"}, "user")

        history = sandbox.get_call_history()
        blocked = [c for c in history if c.status == ToolExecutionStatus.BLOCKED]
        assert len(blocked) == 1
        assert blocked[0].tool_name == "execute_command"


# ==================== 工具函数测试 ====================

class TestMaskSensitiveKV:

    def test_plain_kv(self):
        assert ToolSandbox._mask_sensitive_kv("password=admin123") == "password=****"

    def test_json_kv(self):
        text = '"password": "secret"'
        assert "password=****" in ToolSandbox._mask_sensitive_kv(text)

    def test_no_sensitive_data(self):
        text = "hello world"
        assert ToolSandbox._mask_sensitive_kv(text) == "hello world"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
