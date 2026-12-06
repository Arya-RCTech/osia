"""
Test 2: Ollama streaming WITH think:false in options to disable reasoning.
"""
import json
import sys
import time
import requests

MODEL = "qwen3.5:4b"


def _run_stream(model_name: str, label: str, connect_timeout: int = 10) -> None:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": "Say hello in exactly 3 words."}
        ],
        "temperature": 0.7,
        "max_tokens": 100,
        "stream": True,
        "options": {"think": False},
    }

    print(f"\n[{label}] Streaming {model_name} with think=False ...")
    print("-" * 60)

    start = time.time()
    full_text = ""
    chunk_count = 0

    try:
        with requests.post(
            "http://localhost:11434/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=(connect_timeout, 120),
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8").strip()
                if line_str.startswith("data: "):
                    line_str = line_str[6:]
                if line_str == "[DONE]":
                    print("\n[DONE]")
                    break
                try:
                    data = json.loads(line_str)
                    delta = data.get("choices", [{}])[0].get("delta", {})
                    if chunk_count < 5 or chunk_count % 20 == 0:
                        print(f"\n[chunk #{chunk_count}] keys={list(delta.keys())} | {json.dumps(delta)[:200]}")
                    content = delta.get("content")
                    if content:
                        full_text += content
                        sys.stdout.write(content)
                        sys.stdout.flush()
                    chunk_count += 1
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"\n[ERROR] {e}")

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"[RESULT] {chunk_count} chunks in {elapsed:.2f}s")
    print(f"[RESULT] Full text ({len(full_text)} chars): {repr(full_text[:500])}")


def main() -> None:
    _run_stream(MODEL, "TEST2", connect_timeout=10)
    _run_stream("gemma4:12b", "TEST3", connect_timeout=30)


if __name__ == "__main__":
    main()
