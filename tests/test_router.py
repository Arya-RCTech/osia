import os
import sys

# Setup paths (PROJECT_ROOT is osia v0)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_ROOT = os.path.join(PROJECT_ROOT, "backend")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

os.environ.setdefault("OPENAI_API_KEY", "sk-dummy123456789")

from backend.model_router import model_router


def test_model_router_basic():
    print("\n--- Testing Model Router ---")
    prompts = [
        "hi how are you",
        "write a poem about the sea",
        "solve this equation: x^2 + 5x + 6 = 0",
        "compare TCP and UDP protocols",
        "what time is it?"
    ]

    for prompt in prompts:
        res = model_router.route(user_message=prompt, total_tokens=100)
        assert res.model_id, f"Missing model_id for prompt: {prompt!r}"
        assert res.prompt_type, f"Missing prompt_type for prompt: {prompt!r}"
        assert res.difficulty in ("easy", "hard"), f"Unexpected difficulty {res.difficulty!r}"
        print(f"Prompt: {prompt}\n-> Model: {res.model_id}, Type: {res.prompt_type}, Difficulty: {res.difficulty}\n")


if __name__ == "__main__":
    test_model_router_basic()
