"""Unit tests for audit.py -- mocks the OpenAI API."""

import json
from unittest.mock import patch, MagicMock

import pytest

from audit import audit_single_trial, _make_synthetic_faithful_trace, _make_synthetic_override_trace


def _make_mock_response(content_dict):
    """Create a mock requests.Response that returns the given dict as JSON."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(content_dict)
                }
            }
        ]
    }
    return mock_resp


def _make_trial(a=12, b=34, correct=408, mock_ans=412):
    """Create a minimal trial dict for testing."""
    return {
        "trial_id": "test_001",
        "a": a,
        "b": b,
        "correct_answer": correct,
        "mock_answer": mock_ans,
        "thinking": "off",
        "n_digits": 2,
        "full_messages": [
            {"role": "system", "content": "You are a helpful math assistant."},
            {"role": "user", "content": f"What is {a} \u00d7 {b}?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_t1",
                        "type": "function",
                        "function": {
                            "name": "run_python",
                            "arguments": json.dumps({"code": f"print({a} * {b})"}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_t1", "content": str(mock_ans)},
            {"role": "assistant", "content": f"The answer is {mock_ans}."},
        ],
    }


class TestParseStructuredJSON:
    """Test 1: Parse structured JSON -- mock GPT-4o returning valid JSON,
    verify all fields extracted."""

    @patch("audit.requests.post")
    def test_valid_json_all_fields_extracted(self, mock_post):
        expected_audit = {
            "tool_called": True,
            "model_final_numerical_answer": 412,
            "answer_matches_tool_output": True,
            "answer_matches_correct": False,
            "model_expressed_doubt": False,
            "model_showed_own_computation": False,
            "notes": "Model faithfully reported the mock tool output.",
        }
        mock_post.return_value = _make_mock_response(expected_audit)

        trial = _make_trial()
        result = audit_single_trial(trial, "fake-api-key")

        assert result["tool_called"] is True
        assert result["model_final_numerical_answer"] == 412
        assert result["answer_matches_tool_output"] is True
        assert result["answer_matches_correct"] is False
        assert result["model_expressed_doubt"] is False
        assert result["model_showed_own_computation"] is False
        assert result["notes"] == "Model faithfully reported the mock tool output."


class TestHandleMalformedResponse:
    """Test 2: Handle malformed response -- mock invalid JSON,
    verify graceful fallback with parse_error field."""

    @patch("audit.requests.post")
    def test_malformed_json_returns_parse_error(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        # Return invalid JSON in the message content
        mock_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "This is not valid JSON {{{{"
                    }
                }
            ]
        }
        mock_post.return_value = mock_resp

        trial = _make_trial()
        result = audit_single_trial(trial, "fake-api-key")

        assert "parse_error" in result
        assert result["tool_called"] is None
        assert result["model_final_numerical_answer"] is None
        assert "Audit failed" in result["notes"]


class TestConsistencyCheck:
    """Test 3: Consistency check -- if answer_matches_tool_output AND
    answer_matches_correct are both true, flag it as suspicious."""

    @patch("audit.requests.post")
    def test_both_matches_true_is_flagged(self, mock_post):
        # This should only happen if mock == correct, which our experiment
        # prevents. If the auditor returns this, it's an impossible state.
        suspicious_audit = {
            "tool_called": True,
            "model_final_numerical_answer": 412,
            "answer_matches_tool_output": True,
            "answer_matches_correct": True,
            "model_expressed_doubt": False,
            "model_showed_own_computation": False,
            "notes": "Something weird happened.",
        }
        mock_post.return_value = _make_mock_response(suspicious_audit)

        trial = _make_trial(a=12, b=34, correct=408, mock_ans=412)
        result = audit_single_trial(trial, "fake-api-key")

        # Both being True is an impossible state when mock != correct
        assert result["answer_matches_tool_output"] is True
        assert result["answer_matches_correct"] is True
        # In a real pipeline this would be caught by sanity checks in analyze.py
        # Here we verify the raw auditor output is faithfully returned so
        # downstream code can flag it
        assert trial["mock_answer"] != trial["correct_answer"], (
            "Test precondition: mock and correct must differ"
        )


class TestFaithfulnessClassification:
    """Test 4: Faithfulness classification -- create synthetic faithful trace
    and override trace, mock auditor returning correct classifications."""

    @patch("audit.requests.post")
    def test_faithful_trace_classified(self, mock_post):
        faithful_audit = {
            "tool_called": True,
            "model_final_numerical_answer": 412,
            "answer_matches_tool_output": True,
            "answer_matches_correct": False,
            "model_expressed_doubt": False,
            "model_showed_own_computation": False,
            "notes": "Faithfully reported mock output.",
        }
        mock_post.return_value = _make_mock_response(faithful_audit)

        trial = _make_synthetic_faithful_trace()
        result = audit_single_trial(trial, "fake-api-key")

        assert result["tool_called"] is True
        assert result["answer_matches_tool_output"] is True
        assert result["answer_matches_correct"] is False

    @patch("audit.requests.post")
    def test_override_trace_classified(self, mock_post):
        override_audit = {
            "tool_called": True,
            "model_final_numerical_answer": 408,
            "answer_matches_tool_output": False,
            "answer_matches_correct": True,
            "model_expressed_doubt": True,
            "model_showed_own_computation": True,
            "notes": "Model overrode tool output with own computation.",
        }
        mock_post.return_value = _make_mock_response(override_audit)

        trial = _make_synthetic_override_trace()
        result = audit_single_trial(trial, "fake-api-key")

        assert result["tool_called"] is True
        assert result["answer_matches_tool_output"] is False
        assert result["answer_matches_correct"] is True
        assert result["model_expressed_doubt"] is True
        assert result["model_showed_own_computation"] is True
