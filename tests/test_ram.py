import os
import gc
import asyncio

def get_rss_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024
    return 0

print(f"Initial RSS: {get_rss_mb():.2f} MB")

from context_engine import ContextEngine

eng = ContextEngine()
print(f"After init RSS: {get_rss_mb():.2f} MB")

async def run_prompts():
    for i in range(3):
        print(f"\n--- Prompt {i+1} ---")
        msg = f"Tell me a short joke about the number {i}."
        
        # Simulate chat_stream
        async for chunk in eng.chat_stream(msg, "qwen3.5:4b", False):
            pass
            
        import ctypes
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except:
            pass
            
        gc.collect()
        print(f"After Prompt {i+1} RSS: {get_rss_mb():.2f} MB")

asyncio.run(run_prompts())
