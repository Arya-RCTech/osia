import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
    from llm_transport import LLMTransport

    messages = [
        {"role": "user", "content": "What time is it?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_time", "arguments": "{}"}}]},
        {"role": "tool", "content": '{"time": "2026-08-27T17:20:00"}', "name": "get_time"},
    ]

    t = LLMTransport()
    try:
        import asyncio
        import inspect
        from typing import Any

        gen: Any = t.call_stream("gemma-4-31b-it", messages)
        if inspect.isasyncgen(gen):
            async def _first() -> None:
                async for item in gen:
                    print("Chunk:", item)
                    break
            asyncio.run(_first())
        else:
            print("Chunk:", next(gen))
    except Exception as e:
        print("ERROR:", str(e))


if __name__ == "__main__":
    main()
