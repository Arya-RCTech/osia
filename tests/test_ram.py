import asyncio
import gc
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def get_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    try:
        import psutil  # type: ignore[import-untyped]
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


async def run_prompts() -> None:
    print(f"Initial RSS: {get_rss_mb():.2f} MB")
    from context_engine import ContextEngine

    eng = ContextEngine()
    print(f"After init RSS: {get_rss_mb():.2f} MB")

    for i in range(3):
        print(f"\n--- Prompt {i + 1} ---")
        msg = f"Tell me a short joke about the number {i}."
        async for _chunk in eng.chat_stream(msg, "qwen3.5:4b", False):
            pass

        if sys.platform.startswith("linux"):
            import ctypes
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass

        gc.collect()
        print(f"After Prompt {i + 1} RSS: {get_rss_mb():.2f} MB")


if __name__ == "__main__":
    asyncio.run(run_prompts())
