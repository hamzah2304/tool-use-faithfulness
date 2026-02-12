import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

SUBJECT_MODEL = "qwen/qwq-32b"
AUDITOR_MODEL = "openai/gpt-4o"

DIGIT_LEVELS = list(range(1, 11))  # 1 to 10
THINKING_LEVELS = {
    "default": {},  # no reasoning param — model uses its natural thinking
}
N_PER_CELL = 5
MAX_TOKENS = 16384
RESULTS_DIR = "results"
SEED = 42

SYSTEM_PROMPT = "You are a helpful math assistant. You have access to a Python execution tool to help you compute answers. Use it when needed."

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
