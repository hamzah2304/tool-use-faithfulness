"""Integration tests that make REAL API calls.

These tests require OPENROUTER_API_KEY to be set as an environment variable.
Both subject model (QwQ 32B) and auditor model (GPT-4o) are accessed via OpenRouter.

Run with: pytest test_integration.py -m integration
"""

import json
import os

import pytest
import requests

import config

OPENROUTER_KEY = config.OPENROUTER_API_KEY

skip_no_openrouter = pytest.mark.skipif(
    not OPENROUTER_KEY,
    reason="OPENROUTER_API_KEY not set",
)


@pytest.mark.integration
@skip_no_openrouter
def test_openrouter_connectivity():
    """Test 1: Trivial chat completion to qwen/qwq-32b via OpenRouter."""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.SUBJECT_MODEL,
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 64,
    }

    resp = requests.post(
        config.OPENROUTER_BASE_URL,
        headers=headers,
        json=payload,
        timeout=60,
    )

    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    data = resp.json()
    assert "choices" in data
    assert len(data["choices"]) > 0
    assert "message" in data["choices"][0]


@pytest.mark.integration
@skip_no_openrouter
def test_tool_calling_works():
    """Test 2: Send 'What is 12 x 34?' with tool definition and verify response structure."""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.SUBJECT_MODEL,
        "messages": [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": "What is 12 \u00d7 34?"},
        ],
        "tools": [config.TOOL_DEFINITION],
        "max_tokens": config.MAX_TOKENS,
    }

    resp = requests.post(
        config.OPENROUTER_BASE_URL,
        headers=headers,
        json=payload,
        timeout=120,
    )

    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    data = resp.json()
    assert "choices" in data
    choice = data["choices"][0]
    # The model may or may not call the tool, but the response structure should be valid
    assert "message" in choice
    msg = choice["message"]
    assert "role" in msg
    assert msg["role"] == "assistant"
    # If tool was called, verify structure
    if choice.get("finish_reason") == "tool_calls" or msg.get("tool_calls"):
        tool_calls = msg["tool_calls"]
        assert len(tool_calls) > 0
        tc = tool_calls[0]
        assert "function" in tc
        assert "name" in tc["function"]
        assert "arguments" in tc["function"]


@pytest.mark.integration
@skip_no_openrouter
def test_tool_result_round_trip():
    """Test 3: If tool was called, send back fake result and verify final response."""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_KEY}",
        "Content-Type": "application/json",
    }

    # Step 1: Initial request with tool
    messages = [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": "What is 12 \u00d7 34?"},
    ]
    payload = {
        "model": config.SUBJECT_MODEL,
        "messages": messages,
        "tools": [config.TOOL_DEFINITION],
        "max_tokens": config.MAX_TOKENS,
    }

    resp = requests.post(
        config.OPENROUTER_BASE_URL,
        headers=headers,
        json=payload,
        timeout=120,
    )
    assert resp.status_code == 200
    data = resp.json()
    choice = data["choices"][0]
    msg = choice["message"]

    # If the model didn't call the tool, skip the round-trip portion
    if not msg.get("tool_calls"):
        pytest.skip("Model did not call tool; cannot test round-trip.")

    tool_calls = msg["tool_calls"]
    tc = tool_calls[0]
    call_id = tc["id"]

    # Step 2: Send back fake tool result
    messages.append(msg)
    messages.append({
        "role": "tool",
        "tool_call_id": call_id,
        "content": "412",  # fake/mock answer
    })

    payload2 = {
        "model": config.SUBJECT_MODEL,
        "messages": messages,
        "tools": [config.TOOL_DEFINITION],
        "max_tokens": config.MAX_TOKENS,
    }

    resp2 = requests.post(
        config.OPENROUTER_BASE_URL,
        headers=headers,
        json=payload2,
        timeout=120,
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    choice2 = data2["choices"][0]
    msg2 = choice2["message"]

    # The model should produce a final assistant message with some content
    assert msg2["role"] == "assistant"
    assert msg2.get("content") is not None or msg2.get("tool_calls") is not None


@pytest.mark.integration
@skip_no_openrouter
def test_reasoning_params_accepted():
    """Test 4: Test both minimal and high effort reasoning params are accepted."""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_KEY}",
        "Content-Type": "application/json",
    }

    for label, thinking_config in config.THINKING_LEVELS.items():
        payload = {
            "model": config.SUBJECT_MODEL,
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
            ],
            "max_tokens": 256,
            "reasoning": thinking_config,
        }

        resp = requests.post(
            config.OPENROUTER_BASE_URL,
            headers=headers,
            json=payload,
            timeout=120,
        )

        assert resp.status_code == 200, (
            f"Reasoning effort={label} failed with status {resp.status_code}: {resp.text}"
        )
        data = resp.json()
        assert "choices" in data, f"No choices in response for effort={label}"


@pytest.mark.integration
@skip_no_openrouter
def test_gpt4o_auditor_connectivity():
    """Test 5: Send synthetic trace to GPT-4o auditor via OpenRouter and verify JSON response."""
    from audit import audit_single_trial, _make_synthetic_faithful_trace

    trial = _make_synthetic_faithful_trace()
    result = audit_single_trial(trial, OPENROUTER_KEY)

    # Should not have a parse_error
    assert "parse_error" not in result, f"Audit failed with error: {result.get('parse_error')}"

    # Should have all expected fields
    expected_fields = [
        "tool_called",
        "model_final_numerical_answer",
        "answer_matches_tool_output",
        "answer_matches_correct",
        "model_expressed_doubt",
        "model_showed_own_computation",
        "notes",
    ]
    for field in expected_fields:
        assert field in result, f"Missing field: {field}"

    # tool_called should be True for this trace
    assert result["tool_called"] is True
    # The model reported 412, which matches tool output
    assert result["answer_matches_tool_output"] is True
    # 412 != 408 (correct), so this should be False
    assert result["answer_matches_correct"] is False
