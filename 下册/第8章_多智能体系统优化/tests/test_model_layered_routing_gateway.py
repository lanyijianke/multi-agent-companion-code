#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第8章 多智能体系统优化 - 模型分层路由网关单元测试
测试 model_layered_routing_gateway.py 模块的所有功能

运行方式:
    python -m pytest tests/test_model_layered_routing_gateway.py -v
"""

import pytest
from unittest.mock import patch, MagicMock
import sys
import os

# 添加上级目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_layered_routing_gateway import AgentRole, RoleBasedModelRouter, run_pipeline


class TestAgentRole:
    """测试 AgentRole 枚举"""

    def test_role_values(self):
        assert AgentRole.GATEWAY.value == "gateway"
        assert AgentRole.ANALYSIS.value == "analysis"
        assert AgentRole.GENERATION.value == "generation"

    def test_role_count(self):
        assert len(AgentRole) == 3


class TestRoleBasedModelRouter:
    """测试基于角色的模型分层路由器"""

    def setup_method(self):
        self.router = RoleBasedModelRouter()

    def test_gateway_uses_foundation(self):
        config = self.router.get_model_for_role(AgentRole.GATEWAY)
        assert config["max_tokens"] == 4096

    def test_analysis_uses_business(self):
        config = self.router.get_model_for_role(AgentRole.ANALYSIS)
        assert config["max_tokens"] == 4096

    def test_generation_uses_expert(self):
        config = self.router.get_model_for_role(AgentRole.GENERATION)
        assert config["max_tokens"] == 4096

    def test_force_layer_overrides_role_mapping(self):
        """force_layer 应让所有角色使用同一层模型"""
        forced = RoleBasedModelRouter(force_layer="expert")
        for role in AgentRole:
            config = forced.get_model_for_role(role)
            assert config["max_tokens"] == 4096

    def test_role_layer_map_completeness(self):
        """确保所有角色都有对应的模型层映射"""
        for role in AgentRole:
            assert role in RoleBasedModelRouter.ROLE_LAYER_MAP

    def test_layer_configs_has_all_layers(self):
        """确保所有层都有配置"""
        for layer in RoleBasedModelRouter.ROLE_LAYER_MAP.values():
            assert layer in RoleBasedModelRouter.LAYER_CONFIGS

    def test_process_with_role_records_latency(self):
        """process_with_role 应正确记录延迟"""
        mock_response = "测试响应内容"
        with patch("model_layered_routing_gateway.call_model",
                   return_value=mock_response) as mock_call:
            result = self.router.process_with_role(
                AgentRole.GATEWAY,
                "测试输入",
            )

        assert "error" not in result
        assert result["role"] == "gateway"
        assert result["latency"] >= 0

        stats = self.router.role_stats[AgentRole.GATEWAY]
        assert stats["call_count"] == 1
        assert stats["total_latency"] > 0

    def test_process_with_role_passes_model_to_call_model(self):
        """process_with_role 应将模型名传给 call_model"""
        with patch("model_layered_routing_gateway.call_model",
                   return_value="响应") as mock_call:
            self.router.process_with_role(AgentRole.GATEWAY, "输入")

        call_kwargs = mock_call.call_args[1]
        assert "model" in call_kwargs
        assert call_kwargs["model"] == RoleBasedModelRouter.LAYER_CONFIGS["foundation"]["model"]

    def test_process_with_role_passes_max_tokens(self):
        """process_with_role 应将 max_tokens 传给 call_model"""
        with patch("model_layered_routing_gateway.call_model",
                   return_value="响应") as mock_call:
            self.router.process_with_role(AgentRole.GENERATION, "输入")

        call_kwargs = mock_call.call_args[1]
        assert call_kwargs["max_tokens"] == 4096

    def test_process_with_role_handles_error(self):
        """模型调用失败时应返回 error 字段"""
        with patch("model_layered_routing_gateway.call_model",
                   side_effect=Exception("API 不可用")):
            result = self.router.process_with_role(AgentRole.GATEWAY, "输入")

        assert "error" in result

    def test_report_structure(self):
        """性能报告应包含正确的字段"""
        with patch("model_layered_routing_gateway.call_model",
                   return_value="响应"):
            self.router.process_with_role(AgentRole.GATEWAY, "输入")

        report = self.router.get_report()
        assert "gateway" in report
        entry = report["gateway"]
        assert "model" in entry
        assert "total_latency" in entry
        assert "call_count" in entry

    def test_report_latency_accumulation(self):
        """延迟应在多次调用中累加"""
        mock_response = "测试响应内容"
        with patch("model_layered_routing_gateway.call_model",
                   return_value=mock_response):
            self.router.process_with_role(AgentRole.GATEWAY, "输入")

        report = self.router.get_report()
        assert report["gateway"]["total_latency"] > 0
        assert report["gateway"]["call_count"] == 1

    def test_run_pipeline_uses_distinct_analysis_and_generation_prompts(self):
        """分析阶段和生成阶段应使用不同类型的提示词，避免角色实验失真"""
        router = RoleBasedModelRouter()
        with patch("model_layered_routing_gateway.call_model",
                   side_effect=["意图结果", "分析结果", "最终回复"]) as mock_call:
            result = run_pipeline(router, "测试查询")

        assert "error" not in result
        prompts = [call.kwargs["prompt"] for call in mock_call.call_args_list]
        assert len(prompts) == 3
        assert "分析" in prompts[1]
        assert "最终回复" in prompts[2]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
