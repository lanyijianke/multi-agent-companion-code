import pytest
import sys
import os
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch

# Ensure the directory containing the module is in the path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Also add the project root to path for any other dependencies (like model_tools)
# The demo script does this, but we might need it before importing the demo if the demo uses top-level imports that depend on it?
# Actually, the demo script does `sys.path.append` *before* importing `model_tools`.
# So just importing the demo script should trigger its sys.path setup.
# However, to be safe and cleaner:
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

import pev_scratch_demo
from pev_scratch_demo import PEVRuntime, TaskState, Planner, SideEffectExecutor, Verifier

@pytest.fixture
def mock_client():
    client = MagicMock()
    # Mock call_model to be an async method if needed, or sync depending on implementation.
    # The demo uses synchronous call_model in a synchronous way inside async methods? 
    # Checking source: self.client.call_model(prompt=...) -> response string.
    # It seems to be synchronous in the demo code provided (no await on call_model).
    client.call_model = MagicMock(return_value="Mock Result")
    return client

@pytest.fixture
def runtime(mock_client):
    # Patch create_client to return our mock
    with patch('pev_scratch_demo.create_client', return_value=mock_client):
        rt = pev_scratch_demo.PEVRuntime()
        return rt

@pytest.mark.asyncio
async def test_routine_success(runtime, mock_client):
    """Test Case 1: Routine Success - Verify a simple task passes without rollback"""
    # Setup mocks
    # Planner returns 1 step
    # Executor returns result
    # Verifier returns pass
    
    # We need to control the distinct calls. 
    # 1. Planner.create_plan -> "Step 1"
    # 2. SideEffectExecutor.act -> result, undo
    # 3. Verifier.verify -> {"status": "pass"}
    
    # We can user side_effect on call_model to return different values based on prompt or input
    def side_effect(prompt, system_prompt="", **kwargs):
        if "严谨的任务规划者" in system_prompt:
            return "Step 1: Do something"
        if "执行者智能体" in system_prompt:
            return "Done"
        if "严格但公正的质量审核员" in system_prompt:
            return '{"status": "pass", "reason": "Good"}'
        return "Unknown"

    mock_client.call_model.side_effect = side_effect

    await runtime.run("Simple task")

    # Assertions
    assert len(runtime.executor.virtual_db["records"]) == 1
    assert runtime.executor.virtual_db["records"][0]["result"] == "Done"
    # Ensure compensate was NOT called
    # Since we can't easily spy on internal methods without more mocking, checking DB state is good.

@pytest.mark.asyncio
async def test_verification_failure_and_rollback(runtime, mock_client):
    """Test Case 2: Verification Failure & Rollback"""
    # 1. Plan -> Step 1
    # 2. Act -> Result 1
    # 3. Verify -> Fail
    # 4. Compensate (DB should empty)
    # 5. Replan -> Step 1_Retry
    # 6. Act -> Result 2
    # 7. Verify -> Pass
    
    call_count = 0
    def side_effect(prompt, system_prompt="", **kwargs):
        nonlocal call_count
        call_count += 1
        
        # Planner initial
        if "严谨的任务规划者" in system_prompt:
            return "Step 1"
            
        # Executor
        if "执行者智能体" in system_prompt:
            return f"Result_{call_count}"
            
        # Verifier
        if "严格但公正的质量审核员" in system_prompt:
            # First verification (for Step 1) fails
            if "Result_3" in prompt: # Assuming call_count 2 was executor, call_count 3 is verifier? No.
                # Let's verify based on content
                pass
            
            # Simple logic: First verify fails, others pass
            # We need to track how many times verify has been called.
            # But the side_effect is shared.
            pass
            
            return '{"status": "pass", "reason": "Finally Good"}'

        # Re-planner
        if "具备纠错能力的规划者" in system_prompt:
            return "Step 1_Retry"
            
        return "Generic Response"

    # Precise control using iterator
    # 1. Planner (Plan)
    # 2. Executor (Act 1)
    # 3. Verifier (Verify 1) -> Fail
    # 4. Planner (Replan)
    # 5. Executor (Act 2)
    # 6. Verifier (Verify 2) -> Pass
    responses = [
        "Step 1", # Plan
        "Result 1", # Act 1
        '{"status": "fail", "reason": "Bad result"}', # Verify 1
        "Step 1_Retry", # Replan
        "Result 2", # Act 2
        '{"status": "pass", "reason": "Good now"}', # Verify 2
    ]
    mock_client.call_model.side_effect = responses

    # Spy on compensate
    with patch.object(runtime.executor, 'compensate', wraps=runtime.executor.compensate) as mock_compensate:
        await runtime.run("Task with failure")
        
        # Verify rollback happened
        mock_compensate.assert_called_once()
        
    # Verify final state
    # Should have Result 2 in DB (Result 1 added, then popped, then Result 2 added)
    assert len(runtime.executor.virtual_db["records"]) == 1
    assert runtime.executor.virtual_db["records"][0]["result"] == "Result 2"


@pytest.mark.asyncio
async def test_convergence(runtime, mock_client):
    """Test Case 3: Convergence - Ensure max_actions guard prevents infinite loops"""
    # Always fail verification
    mock_client.call_model.return_value = '{"status": "fail", "reason": "Forever bad"}'
    
    # Setup a plan
    def side_effect(prompt, system_prompt="", **kwargs):
        if "严谨的任务规划者" in system_prompt:
            return "Step 1"
        if "严格但公正的质量审核员" in system_prompt:
             return '{"status": "fail", "reason": "Forever bad"}'
        return "Something"
    
    mock_client.call_model.side_effect = side_effect

    # This should not hang forever
    await runtime.run("Infinite loop task")
    
    # We can check specific print outputs or internal state if exposed,
    # but the fact it finishes is the main test.
    # We can also check that 'compensate' was called multiple times.


@pytest.mark.asyncio
async def test_programmatic_check_catches_wrong_char_count(mock_client):
    """Test Case 4: Programmatic check catches a poem with wrong character count

    The executor writes a 9-character poem, but the task requires exactly 7.
    The programmatic check should catch this WITHOUT needing an LLM call.
    """
    verifier = Verifier(mock_client)

    report = await verifier.verify(
        task="写一句关于天气的诗句，要求字数正好是7个字",
        result='诗句：\u201c春风化雨润无声好呀\u201d (共9字)',
        original_request="请在数据库记录中添加一条关于今天天气的诗句，要求字数正好是7个字"
    )

    assert report["status"] == "fail"
    assert "9" in report["reason"] and "7" in report["reason"]
    # Verify the failure came from programmatic check, not LLM
    prog_results = [cr for cr in report["criteria_results"] if cr["method"] == "programmatic"]
    assert any(not cr["passed"] for cr in prog_results)
    # LLM judge should have been skipped (no LLM call needed)
    llm_results = [cr for cr in report["criteria_results"] if cr["method"] == "llm_judge"]
    assert len(llm_results) == 0


@pytest.mark.asyncio
async def test_programmatic_check_passes_correct_char_count(mock_client):
    """Test Case 5: Correct 7-character poem passes programmatic check and reaches LLM"""
    mock_client.call_model.return_value = '{"status": "pass", "reason": "语义合理"}'

    verifier = Verifier(mock_client)

    report = await verifier.verify(
        task="写一句关于天气的诗句，要求字数正好是7个字",
        result='诗句：\u201c晴云轻绕紫禁城\u201d',
        original_request="请在数据库记录中添加一条关于今天天气的诗句，要求字数正好是7个字"
    )

    # Overall should pass (programmatic pass + LLM pass)
    assert report["status"] == "pass"
    # Programmatic char count check should pass
    prog_results = [cr for cr in report["criteria_results"] if cr["method"] == "programmatic"]
    char_check = [cr for cr in prog_results if cr["name"] == "字数精确性"]
    assert len(char_check) == 1
    assert char_check[0]["passed"] is True
    # LLM judge should have been called (programmatic passed)
    llm_results = [cr for cr in report["criteria_results"] if cr["method"] == "llm_judge"]
    assert len(llm_results) == 1
    assert llm_results[0]["passed"] is True
