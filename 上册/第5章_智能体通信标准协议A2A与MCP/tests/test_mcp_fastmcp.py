#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 MCP FastMCP演示 - 单元测试

覆盖：资源读取、工具执行（安全模式/危险字符拦截）、系统指标查询。
断言匹配中文输出，与 mcp_fastmcp_demo.py 实际返回值保持一致。
"""

import pytest
import sys
import os
import platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_fastmcp_demo import get_system_logs, execute_command, get_metrics


# ===================== 资源测试：get_system_logs =====================

class TestResourceGetSystemLogs:
    def test_returns_string(self):
        """资源返回值应为字符串类型"""
        result = get_system_logs()
        assert isinstance(result, str)

    def test_contains_content(self):
        """日志资源应返回非空文本"""
        result = get_system_logs()
        assert result.strip()

    def test_not_error_response(self):
        """在当前环境可读日志时，不应返回错误提示"""
        result = get_system_logs()
        assert "错误：" not in result

    def test_multiline_output(self):
        """日志应包含多行内容"""
        result = get_system_logs()
        assert "\n" in result

    def test_not_mock_log_data(self):
        """日志资源应返回真实系统日志，而不是教学模拟文本"""
        result = get_system_logs()
        assert "[模拟日志]" not in result


# ===================== 工具测试：execute_command =====================

class TestExecuteCommand:
    def test_safe_command(self):
        """安全命令应返回真实命令输出"""
        if platform.system() == "Windows":
            result = execute_command("cd")
        else:
            result = execute_command("pwd")
            assert os.getcwd() in result
        assert "退出码" in result

    def test_dangerous_semicolon_blocked(self):
        """分号（;）在安全模式下应被拦截"""
        result = execute_command("rm -rf /; echo hacked")
        # 返回中文错误："错误：在安全模式下检测到危险字符。"
        assert "错误" in result

    def test_dangerous_pipe_blocked(self):
        """管道符（|）在安全模式下应被拦截"""
        result = execute_command("cat /etc/passwd | grep root")
        assert "错误" in result

    def test_dangerous_redirect_blocked(self):
        """重定向符（>）在安全模式下应被拦截"""
        result = execute_command("echo data > /tmp/evil")
        assert "错误" in result

    def test_safe_mode_off_allows_dangerous(self):
        """关闭安全模式（safe_mode=False）时，危险字符不再被拦截"""
        result = execute_command("echo test; echo test2", safe_mode=False)
        assert "已执行" in result
        assert "退出码" in result

    def test_default_safe_mode_is_true(self):
        """默认安全模式应为 True（危险命令被拦截）"""
        result = execute_command("ls | head")
        assert "错误" in result


# ===================== 工具测试：get_metrics =====================

class TestGetMetrics:
    def test_cpu_metric(self):
        """CPU 指标应返回包含使用率的字符串"""
        result = get_metrics("cpu")
        assert isinstance(result, str)
        assert "CPU使用率" in result
        assert "%" in result

    def test_memory_metric(self):
        """内存指标应返回包含使用率的字符串"""
        result = get_metrics("memory")
        assert isinstance(result, str)
        assert "内存使用率" in result
        assert "%" in result

    def test_unknown_metric_returns_hint(self):
        """未知指标应返回提示信息"""
        result = get_metrics("disk")
        assert "未知指标" in result

    def test_return_type_is_str(self):
        """所有指标返回值均应为 str 类型"""
        assert isinstance(get_metrics("cpu"), str)
        assert isinstance(get_metrics("memory"), str)
        assert isinstance(get_metrics("unknown"), str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
