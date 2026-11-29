"""
Test 2: Ollama streaming WITH think:false in options to disable reasoning.
"""
import requests
import json
import sys
import time

MODEL = "qwen3.5:4b"

payload = {
    "model": MODEL,
    "messages": [
        {"role": "user", "content": "Say hello in exactly 3 words."}
    ],
    "temperature": 0.7,
    "max_tokens": 100,
    "stream": True,
    "options": {"think": False},  # Explicitly disable thinking
}

print(f"[TEST2] Streaming with think=False ...")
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
                print("\n[DONE]")
                break
            try:
                data = json.loads(line_str)
                delta = data.get("choices", [{}])[0].get("delta", {})
                
                if chunk_count < 5 or chunk_count % 20 == 0:
                    print(f"\n[chunk #{chunk_count}] keys={list(delta.keys())} | {json.dumps(delta)[:200]}")
                
                content = delta.get("content")
                reasoning = delta.get("reasoning")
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

# --- Now test gemma4:12b too ---
print(f"\n\n{'='*60}")
print(f"[TEST3] Now testing gemma4:12b WITH think=False ...")
print("-" * 60)

payload2 = {
    "model": "gemma4:12b",
    "messages": [
        {"role": "user", "content": "Say hello in exactly 3 words."}
    ],
    "temperature": 0.7,
    "max_tokens": 100,
    "stream": True,
    "options": {"think": False},
}

start2 = time.time()
full_text2 = ""
chunk_count2 = 0

try:
    with requests.post(
        "http://localhost:11434/v1/chat/completions",
        json=payload2,
        stream=True,
        timeout=(30, 120),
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
                
                if chunk_count2 < 5 or chunk_count2 % 20 == 0:
                    print(f"\n[chunk #{chunk_count2}] keys={list(delta.keys())} | {json.dumps(delta)[:200]}")
                
                content = delta.get("content")
                if content:
                    full_text2 += content
                    sys.stdout.write(content)
                    sys.stdout.flush()
                
                chunk_count2 += 1
            except json.JSONDecodeError:
                continue

except Exception as e:
    print(f"\n[ERROR] {e}")

elapsed2 = time.time() - start2
print(f"\n{'=' * 60}")
print(f"[RESULT] {chunk_count2} chunks in {elapsed2:.2f}s")
print(f"[RESULT] Full text ({len(full_text2)} chars): {repr(full_text2[:500])}")
