"""
Concurrent request test: fire TWO streaming requests simultaneously
to verify the asyncio.Lock prevents crashes.
"""
import requests
import json
import threading
import time
import sys

BASE_URL = "http://127.0.0.1:8000"

results = {}

def stream_request(name, model_id, message):
    """Fire a streaming request and collect results."""
    payload = {
        "message": message,
        "model_id": model_id,
        "thinking": False,
    }
    
    start = time.time()
    text = ""
    chunks = 0
    error = None
    
    try:
        resp = requests.post(
            f"{BASE_URL}/api/v1/chat/stream",
            json=payload,
            stream=True,
            timeout=(10, 180),
        )
        resp.raise_for_status()
        
        for line in resp.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8").strip()
            if not line_str.startswith("data: "):
                continue
            try:
                data = json.loads(line_str[6:])
            except:
                continue
            
            if data.get("type") == "chunk":
                text += data.get("content", "")
                chunks += 1
            elif data.get("type") == "done":
                break
            elif data.get("type") == "error":
                error = data.get("error")
                break
    except Exception as e:
        error = str(e)
    
    elapsed = time.time() - start
    results[name] = {
        "model": model_id,
        "text_len": len(text),
        "chunks": chunks,
        "elapsed": round(elapsed, 2),
        "error": error,
        "text_preview": text[:100],
    }
    print(f"[{name}] Done: {len(text)} chars, {chunks} chunks, {elapsed:.2f}s, error={error}")


def main() -> None:
    print("[CONCURRENT TEST] Firing two requests at the same time...")
    print("Request 1: qwen3.5:4b")
    print("Request 2: qwen3.5:4b (sent 0.5s later)")
    print("-" * 60)

    t1 = threading.Thread(target=stream_request, args=("req1", "qwen3.5:4b", "Tell me a one-line joke."))
    t2 = threading.Thread(target=stream_request, args=("req2", "qwen3.5:4b", "What is 2+2?"))

    t1.start()
    time.sleep(0.5)  # Simulate the user sending a second message shortly after
    t2.start()

    t1.join(timeout=120)
    t2.join(timeout=120)

    print(f"\n{'='*60}")
    print("RESULTS:")
    for name, r in sorted(results.items()):
        status = "✅ PASS" if r["text_len"] > 0 and r["error"] is None else "❌ FAIL"
        print(f"  {name} ({r['model']}): {status} | {r['text_len']} chars, {r['chunks']} chunks, {r['elapsed']}s")
        if r.get("error"):
            print(f"       Error: {r['error']}")
        print(f"       Preview: {r['text_preview'][:80]}")

    # Check that the server is still alive
    try:
        h = requests.get(f"{BASE_URL}/api/v1/health", timeout=3)
        print(f"\n[SERVER ALIVE] Health check: {h.status_code}")
    except Exception as e:
        print(f"\n[SERVER CRASHED] Health check failed: {e}")


if __name__ == "__main__":
    main()
