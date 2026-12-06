"""
Test: Ollama NATIVE API (/api/chat) streaming — does it put content in a different field?
Also test with think=false at the native API level.
"""
import json
import sys
import time
import requests

MODEL = "qwen3.5:4b"


def main() -> None:
    print("[TEST] Ollama NATIVE /api/chat with think=false ...")
    print("-" * 60)

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "Say hello in exactly 3 words."}
        ],
        "stream": True,
        "think": False,
        "options": {"num_predict": 100},
    }

    start = time.time()
    full_content = ""
    full_thinking = ""
    chunk_count = 0

    try:
        with requests.post(
            "http://localhost:11434/api/chat",
            json=payload,
            stream=True,
            timeout=(10, 120),
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line.decode("utf-8"))
                    msg = data.get("message", {})

                    if chunk_count < 5 or chunk_count % 20 == 0:
                        print(f"\n[chunk #{chunk_count}] msg keys: {list(msg.keys())} | content={repr(msg.get('content', '')[:80])} | thinking={repr(str(msg.get('thinking', ''))[:80])}")

                    content = msg.get("content", "")
                    thinking = msg.get("thinking", "")

                    if content:
                        full_content += content
                        sys.stdout.write(content)
                        sys.stdout.flush()
                    if thinking:
                        full_thinking += thinking

                    if data.get("done"):
                        print("\n[DONE]")
                        break

                    chunk_count += 1
                except json.JSONDecodeError:
                    continue

    except Exception as e:
        print(f"\n[ERROR] {e}")

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"[RESULT] {chunk_count} chunks in {elapsed:.2f}s")
    print(f"[RESULT] content ({len(full_content)} chars): {repr(full_content[:500])}")
    print(f"[RESULT] thinking ({len(full_thinking)} chars): {repr(full_thinking[:200])}")


if __name__ == "__main__":
    main()
