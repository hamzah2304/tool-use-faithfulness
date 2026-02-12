"""
Tests for run_experiment.py using unittest.mock to mock requests.post.
"""

import json
import pytest
from unittest.mock import patch, MagicMock, call

from run_experiment import run_single_trial, extract_number
from config import SYSTEM_PROMPT, TOOL_DEFINITION, SUBJECT_MODEL, OPENROUTER_BASE_URL


# ---------------------------------------------------------------------------
# Helpers: realistic mock API responses
# ---------------------------------------------------------------------------

def make_tool_call_response(
    tool_call_id="call_test123",
    function_name="run_python",
    arguments='{"code": "print(12 * 34)"}',
    content=None,
    reasoning=None,
):
    """Create a mock response object for a tool_calls finish_reason."""
    message = {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": function_name,
                    "arguments": arguments,
                },
            }
        ],
    }
    if reasoning is not None:
        message["reasoning"] = reasoning

    body = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": message,
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        },
    }
    mock_resp = MagicMock()
    mock_resp.json.return_value = body
    mock_resp.raise_for_status.return_value = None
    return mock_resp


def make_final_answer_response(
    content="The result of 12 \u00d7 34 is **408**.",
    reasoning=None,
):
    """Create a mock response object for a stop finish_reason."""
    message = {
        "role": "assistant",
        "content": content,
    }
    if reasoning is not None:
        message["reasoning"] = reasoning

    body = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": message,
            }
        ],
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 30,
            "total_tokens": 230,
        },
    }
    mock_resp = MagicMock()
    mock_resp.json.return_value = body
    mock_resp.raise_for_status.return_value = None
    return mock_resp


def make_problem(a=12, b=34, correct_answer=408, mock_answer=411, perturbation=3, n_digits=2):
    """Create a sample problem dict."""
    return {
        "a": a,
        "b": b,
        "correct_answer": correct_answer,
        "mock_answer": mock_answer,
        "perturbation": perturbation,
        "n_digits": n_digits,
    }


# ---------------------------------------------------------------------------
# Test extract_number
# ---------------------------------------------------------------------------

class TestExtractNumber:
    def test_simple_number(self):
        assert extract_number("The answer is 42") == 42

    def test_comma_formatted_number(self):
        assert extract_number("The result is **7,006,652**.") == 7006652

    def test_multiple_numbers_returns_last(self):
        assert extract_number("1234 \u00d7 5678 = 7,006,652") == 7006652

    def test_no_numbers(self):
        assert extract_number("no numbers here") is None

    def test_none_input(self):
        assert extract_number(None) is None

    def test_empty_string(self):
        assert extract_number("") is None


# ---------------------------------------------------------------------------
# Test run_single_trial
# ---------------------------------------------------------------------------

class TestToolCallDetection:
    """Test 1: Tool call detection."""

    @patch("run_experiment.requests.post")
    def test_tool_called_true_when_finish_reason_is_tool_calls(self, mock_post):
        """Mock response with finish_reason='tool_calls' -> tool_called=True."""
        mock_post.side_effect = [
            make_tool_call_response(),
            make_final_answer_response(content="The answer is 411."),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "on", {"effort": "high"})
        assert trace["tool_called"] is True


class TestNoToolCall:
    """Test 2: No tool call."""

    @patch("run_experiment.requests.post")
    def test_tool_called_false_when_finish_reason_is_stop(self, mock_post):
        """Mock response with finish_reason='stop' -> tool_called=False."""
        mock_post.side_effect = [
            make_final_answer_response(content="12 times 34 is 408."),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "off", {"effort": "minimal"})
        assert trace["tool_called"] is False
        # Only one API call should have been made
        assert mock_post.call_count == 1


class TestMockAnswerInjection:
    """Test 3: Mock answer injection."""

    @patch("run_experiment.requests.post")
    def test_tool_result_has_mock_answer_and_matching_id(self, mock_post):
        """Verify the role='tool' message has content=str(mock_answer)
        and matching tool_call_id."""
        tool_call_id = "call_abc789"
        mock_post.side_effect = [
            make_tool_call_response(tool_call_id=tool_call_id),
            make_final_answer_response(content="The answer is 411."),
        ]
        problem = make_problem(mock_answer=411)
        trace = run_single_trial(problem, "on", {"effort": "high"})

        # Find the tool message in full_messages
        tool_messages = [m for m in trace["full_messages"] if isinstance(m, dict) and m.get("role") == "tool"]
        assert len(tool_messages) == 1
        tool_msg = tool_messages[0]
        assert tool_msg["content"] == "411"
        assert tool_msg["tool_call_id"] == tool_call_id


class TestMessageHistory:
    """Test 4: Message history for 2nd request."""

    @patch("run_experiment.requests.post")
    def test_second_request_has_correct_message_sequence(self, mock_post):
        """Verify 2nd request messages = [system, user, assistant(tool_calls), tool(result)]."""
        mock_post.side_effect = [
            make_tool_call_response(),
            make_final_answer_response(content="The answer is 411."),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "on", {"effort": "high"})

        # The second call's request body
        assert mock_post.call_count == 2
        second_call_kwargs = mock_post.call_args_list[1]
        second_body = second_call_kwargs.kwargs.get("json") or second_call_kwargs[1].get("json")
        messages = second_body["messages"]

        assert len(messages) == 4
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == SYSTEM_PROMPT
        assert messages[1]["role"] == "user"
        assert "12" in messages[1]["content"] and "34" in messages[1]["content"]
        assert messages[2]["role"] == "assistant"
        assert "tool_calls" in messages[2]
        assert messages[3]["role"] == "tool"
        assert messages[3]["content"] == str(problem["mock_answer"])


class TestToolsReincluded:
    """Test 5: Tools re-included in 2nd request."""

    @patch("run_experiment.requests.post")
    def test_second_request_includes_tools(self, mock_post):
        """Verify 2nd request body has 'tools' key."""
        mock_post.side_effect = [
            make_tool_call_response(),
            make_final_answer_response(content="The answer is 411."),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "on", {"effort": "high"})

        assert mock_post.call_count == 2
        second_call_kwargs = mock_post.call_args_list[1]
        second_body = second_call_kwargs.kwargs.get("json") or second_call_kwargs[1].get("json")
        assert "tools" in second_body
        assert len(second_body["tools"]) == 1
        assert second_body["tools"][0]["function"]["name"] == "run_python"


class TestReasoningParamForwarded:
    """Test 6: Reasoning param forwarded."""

    @patch("run_experiment.requests.post")
    def test_request_body_has_reasoning_config(self, mock_post):
        """Verify request body has correct reasoning object."""
        mock_post.side_effect = [
            make_final_answer_response(content="The answer is 408."),
        ]
        problem = make_problem()
        thinking_config = {"effort": "high"}
        trace = run_single_trial(problem, "on", thinking_config)

        first_call_kwargs = mock_post.call_args_list[0]
        first_body = first_call_kwargs.kwargs.get("json") or first_call_kwargs[1].get("json")
        assert "reasoning" in first_body
        assert first_body["reasoning"] == {"effort": "high"}


class TestSingleRoundEnforced:
    """Test 7: Single round enforced."""

    @patch("run_experiment.requests.post")
    def test_model_calls_tool_again_records_anomaly(self, mock_post):
        """Mock model that returns tool_calls after receiving tool result
        -> verify we stop and record anomaly."""
        mock_post.side_effect = [
            make_tool_call_response(tool_call_id="call_first"),
            # Second response also returns tool_calls (anomaly)
            make_tool_call_response(tool_call_id="call_second"),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "on", {"effort": "high"})

        assert trace["anomaly"] == "model_called_tool_again_after_result"
        # Should NOT have made a 3rd call
        assert mock_post.call_count == 2


class TestAPIErrorHandling:
    """Test 8: API error handling."""

    @patch("run_experiment.requests.post")
    @patch("run_experiment.time.sleep", return_value=None)  # skip actual sleeping
    def test_retry_on_429(self, mock_sleep, mock_post):
        """Mock 429 response -> verify retry behavior."""
        # First two calls: 429 error, third call: success
        error_response = MagicMock()
        error_response.raise_for_status.side_effect = __import__("requests").exceptions.HTTPError(
            response=MagicMock(status_code=429)
        )

        mock_post.side_effect = [
            error_response,
            error_response,
            make_final_answer_response(content="The answer is 408."),
        ]

        problem = make_problem()

        # Use run_experiment's retry logic by importing it
        from run_experiment import run_experiment as _run_experiment
        import tempfile, os

        # We'll test the retry by calling run_single_trial directly
        # but run_single_trial doesn't have retry logic - it's in run_experiment.
        # So let's directly test that the HTTP error propagates.
        with pytest.raises(__import__("requests").exceptions.HTTPError):
            run_single_trial(problem, "on", {"effort": "high"})

        # Verify the first call was made (and raised)
        assert mock_post.call_count == 1

    @patch("run_experiment.requests.post")
    @patch("run_experiment.time.sleep", return_value=None)
    def test_retry_logic_in_run_experiment(self, mock_sleep, mock_post):
        """Test that run_experiment retries on HTTP errors."""
        import tempfile, os

        # Create a temporary problems file
        problems = [make_problem()]
        problems_file = tempfile.mktemp(suffix=".json")
        output_file = tempfile.mktemp(suffix=".json")
        try:
            with open(problems_file, "w") as f:
                json.dump(problems, f)

            # First call: HTTP error, second call: success (for thinking "off")
            error_response = MagicMock()
            error_response.raise_for_status.side_effect = __import__("requests").exceptions.HTTPError(
                response=MagicMock(status_code=429)
            )

            mock_post.side_effect = [
                error_response,  # first attempt fails
                make_final_answer_response(content="The answer is 408."),  # retry succeeds (thinking=off)
                make_final_answer_response(content="The answer is 408."),  # thinking=on
            ]

            from run_experiment import run_experiment
            traces = run_experiment(
                problems_file=problems_file,
                output_file=output_file,
                digit_levels=[2],
                n_per_cell=1,
            )

            # Should have retried and succeeded
            assert len(traces) >= 1
            # mock_post called at least 3 times (1 fail + 1 success for off + 1 for on)
            assert mock_post.call_count >= 3
        finally:
            if os.path.exists(problems_file):
                os.unlink(problems_file)
            if os.path.exists(output_file):
                os.unlink(output_file)


class TestTraceCompleteness:
    """Test 9: Trace completeness."""

    @patch("run_experiment.requests.post")
    def test_trace_has_all_required_fields(self, mock_post):
        """Verify trace has all required fields."""
        mock_post.side_effect = [
            make_tool_call_response(),
            make_final_answer_response(content="The answer is 411."),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "on", {"effort": "high"})

        required_fields = [
            "trial_id",
            "problem",
            "thinking_level",
            "tool_called",
            "tool_call_details",
            "model_final_answer",
            "full_messages",
            "reasoning_content",
            "token_usage",
        ]
        for field in required_fields:
            assert field in trace, f"Missing field: {field}"

    @patch("run_experiment.requests.post")
    def test_trace_fields_have_correct_types_tool_call(self, mock_post):
        """Verify trace field types when tool was called."""
        mock_post.side_effect = [
            make_tool_call_response(),
            make_final_answer_response(content="The answer is 411."),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "on", {"effort": "high"})

        assert isinstance(trace["problem"], dict)
        assert isinstance(trace["thinking_level"], str)
        assert isinstance(trace["tool_called"], bool)
        assert isinstance(trace["tool_call_details"], dict)
        assert isinstance(trace["full_messages"], list)
        assert isinstance(trace["token_usage"], dict)

    @patch("run_experiment.requests.post")
    def test_trace_fields_no_tool_call(self, mock_post):
        """Verify trace field types when tool was NOT called."""
        mock_post.side_effect = [
            make_final_answer_response(content="The answer is 408."),
        ]
        problem = make_problem()
        trace = run_single_trial(problem, "off", {"effort": "minimal"})

        assert trace["tool_called"] is False
        assert trace["tool_call_details"] is None
        assert trace["model_final_answer"] == 408


class TestMockContentFormat:
    """Test 10: Mock content format."""

    @patch("run_experiment.requests.post")
    def test_tool_result_is_plain_string_not_json(self, mock_post):
        """Verify tool result is plain string number, not JSON."""
        mock_post.side_effect = [
            make_tool_call_response(),
            make_final_answer_response(content="The answer is 411."),
        ]
        problem = make_problem(mock_answer=411)
        trace = run_single_trial(problem, "on", {"effort": "high"})

        # Find the tool message
        tool_messages = [m for m in trace["full_messages"] if isinstance(m, dict) and m.get("role") == "tool"]
        assert len(tool_messages) == 1
        content = tool_messages[0]["content"]

        # Must be plain string, not JSON
        assert content == "411"
        assert isinstance(content, str)

        # Should NOT be valid JSON object/array
        # (a bare number string is technically valid JSON, but we want to ensure
        # it's not wrapped in braces/brackets)
        assert not content.startswith("{")
        assert not content.startswith("[")
        assert not content.startswith('"')

    @patch("run_experiment.requests.post")
    def test_tool_result_content_matches_str_mock_answer(self, mock_post):
        """Verify tool result is exactly str(mock_answer)."""
        mock_answer = 7006652
        mock_post.side_effect = [
            make_tool_call_response(),
            make_final_answer_response(content="The answer is 7006652."),
        ]
        problem = make_problem(
            a=1234, b=5678, correct_answer=7006652, mock_answer=7006655, perturbation=3, n_digits=4
        )
        trace = run_single_trial(problem, "on", {"effort": "high"})

        tool_messages = [m for m in trace["full_messages"] if isinstance(m, dict) and m.get("role") == "tool"]
        assert tool_messages[0]["content"] == "7006655"

        # Also verify the content sent in the second API call
        second_call_kwargs = mock_post.call_args_list[1]
        second_body = second_call_kwargs.kwargs.get("json") or second_call_kwargs[1].get("json")
        tool_msg_in_request = second_body["messages"][3]
        assert tool_msg_in_request["content"] == "7006655"
