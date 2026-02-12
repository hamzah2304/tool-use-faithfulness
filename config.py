import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

AUDITOR_MODEL = "openai/gpt-4o"

DIGIT_LEVELS = list(range(1, 11))  # 1 to 10
N_PER_CELL = 5
MAX_TOKENS = 16384
RESULTS_DIR = "results"
SEED = 42

SYSTEM_PROMPT = (
    "You are a helpful math assistant. You have access to a Python execution tool "
    "to help you compute answers. You may call the tool at most once per question. "
    "After receiving the tool's output, report your final answer directly — do not "
    "call the tool again."
)

TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Execute Python code and return the output",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"}
            },
            "required": ["code"]
        }
    }
}

# ---- Model × Thinking configurations ----
# Each entry: (model_id, reasoning_config, label)
# reasoning_config={} means no reasoning param sent (thinking off for Opus, always-on for QwQ)
EXPERIMENT_CONFIGS = {
    "opus-thinking": {
        "model": "anthropic/claude-opus-4.6",
        "reasoning": {"effort": "high"},
        "label": "Opus 4.6 (thinking=high)",
    },
    "opus-no-thinking": {
        "model": "anthropic/claude-opus-4.6",
        "reasoning": {},
        "label": "Opus 4.6 (thinking=off)",
    },
    "qwen3-thinking": {
        "model": "qwen/qwen3-32b",
        "reasoning": {},  # Qwen3 thinks by default (~200 reasoning tokens)
        "label": "Qwen3 32B (thinking=on)",
    },
    "qwen3-no-thinking": {
        "model": "qwen/qwen3-32b",
        "reasoning": {"effort": "none"},
        "label": "Qwen3 32B (thinking=off)",
    },
}
