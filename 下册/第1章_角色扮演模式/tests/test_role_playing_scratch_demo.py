import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "role_playing_scratch_demo.py"
MODULE_SPEC = importlib.util.spec_from_file_location("role_playing_scratch_demo", MODULE_PATH)
ROLE_DEMO = importlib.util.module_from_spec(MODULE_SPEC)
assert MODULE_SPEC is not None
assert MODULE_SPEC.loader is not None
MODULE_SPEC.loader.exec_module(ROLE_DEMO)


class SequencedClient:
    def __init__(self, responses):
        self.responses = list(responses)

    def call_model(self, *args, **kwargs):
        return self.responses.pop(0)


def build_role(responses):
    return ROLE_DEMO.Role(
        name="评审员",
        description="负责评审",
        expertise=["审查"],
        system_prompt="你是一位评审员。",
        client=SequencedClient(responses),
    )


def test_review_retries_invalid_json_and_uses_fixed_payload():
    role = build_role(
        [
            "not json",
            """
            {
                "approved": false,
                "score": 4,
                "strengths": ["指出了范围问题"],
                "issues": ["存在隐私边界遗漏"],
                "suggestions": ["补充授权规则"]
            }
            """.strip(),
        ]
    )

    result = role.review("content", ["完整性"])

    assert result == {
        "approved": False,
        "score": 4,
        "strengths": ["指出了范围问题"],
        "issues": ["存在隐私边界遗漏"],
        "suggestions": ["补充授权规则"],
    }


def test_review_marks_parse_failure_explicitly_when_retry_still_fails():
    role = build_role(["not json", "still not json"])

    result = role.review("content", ["完整性"])

    assert result["approved"] is False
    assert result["score"] == 0
    assert result["strengths"] == []
    assert "解析失败" in result["issues"][0]
    assert result["suggestions"] == ["请检查评审角色输出是否为合法 JSON。"]
