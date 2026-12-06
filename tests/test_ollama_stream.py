"""
Quick diagnostic: test Ollama streaming directly, bypassing the full context engine.
This confirms whether the raw Ollama /v1/chat/completions streaming works.
"""
import json
import sys
import time
import requests

MODEL = "qwen3.5:4b"


def main() -> None:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "Say hello in exactly 3 words."}
        ],
        "temperature": 0.7,
        "max_tokens": 100,
        "stream": True,
    }

    print(f"[TEST] Streaming from Ollama model={MODEL} ...")
    print("[TEST] POST http://localhost:11434/v1/chat/completions")
    print("-" * 60)

    start = time.time()
    full_text = ""
    chunk_count = 0

    try:
        with requests.post(
            "http://localhost:11434/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=(10, 120),
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8").strip()
                if line_str.startswith("data: "):
                    line_str = line_str[6:]
                if line_str == "[DONE]":
                    print("\n[TEST] Got [DONE]")
                    break
                try:
                    data = json.loads(line_str)
                    delta = data.get("choices", [{}])[0].get("delta", {})
                    if chunk_count < 5 or chunk_count % 20 == 0:
                        print(f"\n[DEBUG chunk #{chunk_count}] delta keys: {list(delta.keys())} | delta: {json.dumps(delta)[:200]}")
                    content = delta.get("content")
                    if content is not None:
                        full_text += content
                        sys.stdout.write(content)
                        sys.stdout.flush()
                    chunk_count += 1
                except json.JSONDecodeError:
                    print(f"[WARN] Bad JSON: {line_str[:100]}")
                    continue
    except Exception as e:
        print(f"\n[ERROR] {e}")

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"[RESULT] {chunk_count} chunks in {elapsed:.2f}s")
    print(f"[RESULT] Full text ({len(full_text)} chars): {repr(full_text[:500])}")


if __name__ == "__main__":
    main()
