# memory_engine.py — ChromaDB vector search, MMR reranking, Delta-Summarizer
# This module owns ALL vector/embedding operations:
#   - ChromaDB persistent client + collection
#   - In-process llama-cpp-python Qwen3-Embedding-0.6B-Q8_0.gguf embedder (batched CPU in prod, KoboldCpp Vulkan GPU for migration)
#   - Tiktoken / Gemma token counting
#   - Semantic retrieval + keyword fallback + dedup + MMR reranking + budget packing


import os
import re
import json
import math
import time
import datetime
import hashlib
from typing import Any, Optional
import numpy as np
import chromadb
from chromadb.api.types import Metadata
import tiktoken
from numpy.linalg import norm
import threading
import concurrent.futures

# --- CONFIGURATION ---
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "vector_store")
DOMAINS = ["tech", "creative", "personal", "general"]
LEGACY_DOMAIN_MAP = {
    "tech": "tech",
    "coding": "tech",
    "studies": "tech",
    "tool_calls": "tech",
    "creative": "creative",
    "personal": "personal",
    "user_facts": "personal",
    "general": "general",
    "general_chat": "general",
    "factual": "general",
}
RAG_CONTEXT_BUDGET = 2000
PACK_MAX_AI_TOKENS = 140
PACK_MAX_PER_SESSION = 3
PACK_PASS1_MAX_SESSIONS = 4
PACK_PASS1_BUDGET_RATIO = 0.60
MIN_VECTOR_COSINE_SIM = 0.32
VECTOR_COSINE_DROPOFF = 0.22

_SCRATCHPAD_RE = re.compile(r"<scratchpad>[\s\S]*?</scratchpad>")
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>")
_INTERNAL_NOTE_RE = re.compile(r"\n*\[Internal Note\]:[\s\S]*$")


def normalize_domain(domain: str | None) -> str:
    """Map current and legacy domain tags onto the 4 canonical domains."""
    if not domain:
        return "general"
    return LEGACY_DOMAIN_MAP.get(domain.strip().lower(), "general")


def clean_pair_for_storage(user_text: str | None, ai_text: str | None) -> tuple[str, str]:
    """Strip internal reasoning/note tags from AI responses before embedding."""
    clean_user = (user_text or "").strip()
    raw_ai = ai_text or ""
    clean_ai = _SCRATCHPAD_RE.sub("", raw_ai)
    clean_ai = _THINK_RE.sub("", clean_ai)
    clean_ai = _INTERNAL_NOTE_RE.sub("", clean_ai).strip()
    return clean_user, clean_ai


_SEARCH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "once",
    "here", "there", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "can", "will", "just", "don",
    "should", "now", "what", "whats", "what's", "have", "you", "me", "my",
    "your", "we", "our", "he", "she", "it", "they", "them", "his", "her",
    "its", "their", "is", "am", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "doing", "would", "could", "give", "show", "find",
    "get", "need", "want", "like", "also", "onto", "that", "this", "these",
    "those", "as", "of"
}


_MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_NAMES_RE = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))


def _utc_day_bounds(year: int, month: int, day: int) -> tuple[float, float]:
    start_dt = datetime.datetime(year, month, day, tzinfo=datetime.timezone.utc)
    end_dt = start_dt + datetime.timedelta(days=1) - datetime.timedelta(microseconds=1)
    return start_dt.timestamp(), end_dt.timestamp()


def _utc_month_bounds(year: int, month: int) -> tuple[float, float]:
    start_dt = datetime.datetime(year, month, 1, tzinfo=datetime.timezone.utc)
    if month == 12:
        next_dt = datetime.datetime(year + 1, 1, 1, tzinfo=datetime.timezone.utc)
    else:
        next_dt = datetime.datetime(year, month + 1, 1, tzinfo=datetime.timezone.utc)
    end_dt = next_dt - datetime.timedelta(microseconds=1)
    return start_dt.timestamp(), end_dt.timestamp()


def _extract_calendar_window(text: str, now_dt: datetime.datetime) -> tuple[float | None, float | None]:
    """Extract explicit ISO date, Month-Day, Month-Year, or preposition+Month window."""
    if not text:
        return None, None

    # 1. Explicit ISO date YYYY-MM-DD
    m_iso = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if m_iso:
        try:
            return _utc_day_bounds(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        except ValueError:
            pass

    now_date = now_dt.date()

    # 2. Month Day(, Year)? e.g. "May 20, 2023", "May 20th", "Jan 5"
    m_md = re.search(
        rf"\b({_MONTH_NAMES_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?\b",
        text,
        re.IGNORECASE,
    )
    if m_md:
        month = _MONTH_MAP[m_md.group(1).lower()]
        day = int(m_md.group(2))
        year = int(m_md.group(3)) if m_md.group(3) else now_dt.year
        try:
            if not m_md.group(3) and datetime.date(year, month, day) > now_date:
                year -= 1
            return _utc_day_bounds(year, month, day)
        except ValueError:
            pass

    # 3. Day Month(, Year)? e.g. "20 May 2023", "20th of May 2023"
    m_dm = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_NAMES_RE})\.?(?:\s*,?\s*(\d{{4}}))?\b",
        text,
        re.IGNORECASE,
    )
    if m_dm:
        day = int(m_dm.group(1))
        month = _MONTH_MAP[m_dm.group(2).lower()]
        year = int(m_dm.group(3)) if m_dm.group(3) else now_dt.year
        try:
            if not m_dm.group(3) and datetime.date(year, month, day) > now_date:
                year -= 1
            return _utc_day_bounds(year, month, day)
        except ValueError:
            pass

    # 4. Month Year e.g. "May 2023", "August 2024"
    m_my = re.search(rf"\b({_MONTH_NAMES_RE})\.?\s+(\d{{4}})\b", text, re.IGNORECASE)
    if m_my:
        month = _MONTH_MAP[m_my.group(1).lower()]
        year = int(m_my.group(2))
        return _utc_month_bounds(year, month)

    # 5. Preposition + bare Month e.g. "in April", "during May", "last March"
    # Preposition guard prevents modal verb "may" from false-triggering.
    m_pm = re.search(
        rf"\b(in|on|during|from|since|last|of|for)\s+({_MONTH_NAMES_RE})\b",
        text,
        re.IGNORECASE,
    )
    if m_pm:
        prep = m_pm.group(1).lower()
        month = _MONTH_MAP[m_pm.group(2).lower()]
        year = now_dt.year
        if prep == "last":
            if month >= now_dt.month:
                year -= 1
        elif month > now_dt.month:
            year -= 1
        return _utc_month_bounds(year, month)

    return None, None


def parse_time_window(
    hours_ago: float | int | str | None = None,
    start_date: str | float | None = None,
    end_date: str | float | None = None,
    query: str | None = None,
    now: float | None = None,
) -> tuple[float | None, float | None]:
    """
    Parse temporal parameters, calendar dates/months, and relative phrases into (start_ts, end_ts).
    Supports:
      - hours_ago (int/float/str, e.g. 2, 4.0, "2", "2h", "4 hours")
      - start_date / end_date (ISO YYYY-MM-DD, Month Day Year, "today", "yesterday", "Nh", "N days ago")
      - auto-extraction of calendar dates, months, weeks/days/hours ago, "yesterday", "today" from query
    """
    if now is None:
        now = time.time()
    now_dt = datetime.datetime.fromtimestamp(now, datetime.timezone.utc)
    today_midnight = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_midnight = today_midnight - datetime.timedelta(days=1)

    start_ts: float | None = None
    end_ts: float | None = None

    def _parse_single_bound(val: Any, is_end: bool = False) -> float | None:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        val_raw = str(val).strip()
        val_str = val_raw.lower()
        if not val_str:
            return None
        if val_str == "today":
            return now if is_end else today_midnight.timestamp()
        if val_str == "yesterday":
            return today_midnight.timestamp() if is_end else yesterday_midnight.timestamp()

        # "2h", "2hr", "2hrs", "2 hours", "2 hours ago"
        m_rel = re.match(r"^(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)(?:\s*ago)?$", val_str)
        if m_rel:
            hrs = float(m_rel.group(1))
            return now - (hrs * 3600.0)

        # "1d", "2 days", "3 days ago"
        m_day = re.match(r"^(\d+(?:\.\d+)?)\s*(?:d|days?)(?:\s*ago)?$", val_str)
        if m_day:
            days = float(m_day.group(1))
            return now - (days * 86400.0)

        cal_s, cal_e = _extract_calendar_window(val_raw, now_dt)
        if cal_s is not None and cal_e is not None:
            return cal_e if is_end else cal_s

        try:
            dt = datetime.datetime.fromisoformat(val_str.replace("z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            return dt.timestamp()
        except Exception:
            return None

    if hours_ago is not None:
        try:
            m = re.match(r"^(\d+(?:\.\d+)?)", str(hours_ago).strip())
            if m:
                hrs = float(m.group(1))
                start_ts = now - (hrs * 3600.0)
                end_ts = now
        except Exception:
            pass

    if start_date is not None:
        parsed_start = _parse_single_bound(start_date, is_end=False)
        if parsed_start is not None:
            start_ts = parsed_start
            s_norm = str(start_date).strip().lower()
            if s_norm == "today" and end_ts is None:
                end_ts = now
            elif s_norm == "yesterday" and end_ts is None:
                end_ts = today_midnight.timestamp()
            elif end_date is None:
                cal_s, cal_e = _extract_calendar_window(str(start_date).strip(), now_dt)
                if cal_s is not None and cal_e is not None:
                    end_ts = cal_e

    if end_date is not None:
        parsed_end = _parse_single_bound(end_date, is_end=True)
        if parsed_end is not None:
            end_ts = parsed_end

    # Auto-extract relative phrases and calendar dates/months from query if start_ts not set
    if start_ts is None and query:
        q_lower = query.lower()
        m_ago = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\s*ago", q_lower)
        m_last = re.search(r"(?:last|past)\s+(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)", q_lower)
        if m_ago:
            hrs = float(m_ago.group(1))
            start_ts = now - max(hrs * 2.0, hrs + 2.0) * 3600.0
            end_ts = now
        elif m_last:
            hrs = float(m_last.group(1))
            start_ts = now - max(hrs * 2.0, hrs + 2.0) * 3600.0
            end_ts = now
        elif re.search(r"\byesterday\b", q_lower):
            start_ts = yesterday_midnight.timestamp()
            end_ts = today_midnight.timestamp()
        elif re.search(r"\btoday\b", q_lower):
            start_ts = today_midnight.timestamp()
            end_ts = now
        else:
            m_days = re.search(r"(\d+(?:\.\d+)?)\s*days?\s*ago", q_lower)
            m_last_days = re.search(r"(?:last|past)\s+(\d+(?:\.\d+)?)\s*days?", q_lower)
            m_weeks = re.search(r"(\d+(?:\.\d+)?)\s*weeks?\s*ago", q_lower)
            m_last_weeks = re.search(r"(?:last|past)\s+(\d+(?:\.\d+)?)\s*weeks?", q_lower)
            m_months = re.search(r"(\d+(?:\.\d+)?)\s*months?\s*ago", q_lower)
            m_last_months = re.search(r"(?:last|past)\s+(\d+(?:\.\d+)?)\s*months?", q_lower)
            if m_days:
                d = float(m_days.group(1))
                start_ts = now - (d + 1.0) * 86400.0
                end_ts = now
            elif m_last_days:
                d = float(m_last_days.group(1))
                start_ts = now - (d + 1.0) * 86400.0
                end_ts = now
            elif m_weeks:
                w = float(m_weeks.group(1))
                start_ts = now - (w * 7.0 + 2.0) * 86400.0
                end_ts = now
            elif m_last_weeks:
                w = float(m_last_weeks.group(1))
                start_ts = now - (w * 7.0 + 2.0) * 86400.0
                end_ts = now
            elif re.search(r"\blast\s+week\b", q_lower):
                start_ts = now - 14.0 * 86400.0
                end_ts = now
            elif m_months:
                mo = float(m_months.group(1))
                start_ts = now - (mo * 31.0 + 2.0) * 86400.0
                end_ts = now
            elif m_last_months:
                mo = float(m_last_months.group(1))
                start_ts = now - (mo * 31.0 + 2.0) * 86400.0
                end_ts = now
            elif re.search(r"\blast\s+month\b", q_lower):
                prev_year = now_dt.year - 1 if now_dt.month == 1 else now_dt.year
                prev_month = 12 if now_dt.month == 1 else now_dt.month - 1
                start_ts, end_ts = _utc_month_bounds(prev_year, prev_month)
            else:
                cal_s, cal_e = _extract_calendar_window(query, now_dt)
                if cal_s is not None and cal_e is not None:
                    start_ts, end_ts = cal_s, cal_e

    if start_ts is not None and end_ts is not None and end_ts < start_ts:
        start_ts, end_ts = end_ts, start_ts

    return start_ts, end_ts


def _extract_search_keywords(query: str) -> list[str]:
    """
    Extract search keywords from query:
    Strips punctuation, filters conversational stopwords, and crucially keeps
    2-4 character technical terms/acronyms (e.g. MMR, RFM, RAG, LLM, API, SQL, math, code).
    """
    if not query:
        return []
    raw_tokens = re.findall(r"[A-Za-z0-9_\-\.]{2,}", query)
    keywords = []
    seen = set()
    for tok in raw_tokens:
        clean = tok.strip(".,;:?!-_'\"")
        if not clean or len(clean) < 2:
            continue
        clean_lower = clean.lower()
        if clean_lower in _SEARCH_STOPWORDS:
            continue
        if clean_lower not in seen:
            seen.add(clean_lower)
            keywords.append(clean)

    # Fallback if all tokens were stopped
    if not keywords:
        for tok in raw_tokens:
            clean = tok.strip(".,;:?!-_'\"")
            if len(clean) >= 3 and clean.lower() not in {"what", "whats", "tell", "show", "find", "the", "and", "for", "with"}:
                if clean.lower() not in seen:
                    seen.add(clean.lower())
                    keywords.append(clean)

    return keywords[:10]

GGUF_EMBED_FILENAME = "harrier-oss-v1-0.6b.Q8_0.gguf"
GGUF_EMBED_PORT = 5003
GGUF_EMBED_CTX = 512
QWEN3_QUERY_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
QWEN3_QUERY_PREFIX = f"Instruct: {QWEN3_QUERY_INSTRUCTION}\nQuery: "
ONNX_EMBED_CACHE_TAG = "gguf-q8-harrier"
ONNX_EMBED_MICRO_BATCH = 8

# Process-wide GGUF embedder singleton so multiple MemoryEngine / router callers
# share one managed KoboldCpp embedding server on port 5003.
_ONNX_LOCK = threading.Lock()
_ONNX_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)
_SHARED_ONNX_EMBEDDER = None
_DOMAIN_SEED_LOCK = threading.Lock()
_DOMAIN_SEED_CACHE = None


def _get_domain_seed_embeddings() -> dict[str, list[np.ndarray]]:
    """Lazily load and embed the 4-bucket domain_seeds.json phrases (cached on disk)."""
    global _DOMAIN_SEED_CACHE
    with _DOMAIN_SEED_LOCK:
        if _DOMAIN_SEED_CACHE is not None:
            return _DOMAIN_SEED_CACHE

        backend_dir = os.path.dirname(os.path.abspath(__file__))
        seeds_path = os.path.join(backend_dir, "domain_seeds.json")
        cache_path = os.path.join(backend_dir, "domain_seed_embeddings_cache.json")

        try:
            with open(seeds_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            seeds = {d: raw[d] for d in DOMAINS if isinstance(raw.get(d), list)}
        except Exception as e:
            print(f"⚠️ Failed to load domain_seeds.json: {e}")
            _DOMAIN_SEED_CACHE = {}
            return _DOMAIN_SEED_CACHE

        seeds_hash = hashlib.md5(
            json.dumps({"seeds": seeds, "instruction": QWEN3_QUERY_INSTRUCTION}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("hash") == seeds_hash and cached.get("backend") == ONNX_EMBED_CACHE_TAG:
                    _DOMAIN_SEED_CACHE = {
                        d: [np.asarray(vec, dtype=np.float32) for vec in vecs]
                        for d, vecs in cached.get("embeddings", {}).items()
                        if d in DOMAINS
                    }
                    return _DOMAIN_SEED_CACHE
            except Exception:
                pass

        seed_embs: dict[str, list[np.ndarray]] = {}
        for d, phrases in seeds.items():
            seed_embs[d] = embed_texts_onnx(phrases, is_query=True) if phrases else []

        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "hash": seeds_hash,
                        "backend": ONNX_EMBED_CACHE_TAG,
                        "embeddings": {d: [v.tolist() for v in vecs] for d, vecs in seed_embs.items()},
                    },
                    f,
                )
        except Exception:
            pass

        _DOMAIN_SEED_CACHE = seed_embs
        return _DOMAIN_SEED_CACHE


def classify_domain_from_vector(query_vector: np.ndarray | list[float] | None) -> str:
    """Classify an already-embedded vector into one of the 4 canonical domains via Semantic Max."""
    if query_vector is None:
        return "general"
    seed_embs = _get_domain_seed_embeddings()
    if not seed_embs:
        return "general"

    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm < 1e-12:
        return "general"
    q_unit = q / q_norm

    best_domain = "general"
    best_score = -1.0
    for domain in DOMAINS:
        vecs = seed_embs.get(domain) or []
        for s in vecs:
            s_norm = float(np.linalg.norm(s))
            if s_norm < 1e-12:
                continue
            sim = float(np.dot(q_unit, s / s_norm))
            if sim > best_score:
                best_score = sim
                best_domain = domain
    return best_domain


def _is_low_ram_windows() -> bool:
    """Return True on Windows <= 18 GiB RAM (or when OSIA_LOW_RAM=1)."""
    if os.environ.get("OSIA_LOW_RAM", "").strip() == "1":
        return True
    if os.name != "nt":
        return False
    try:
        import psutil  # type: ignore[import-untyped]
        return psutil.virtual_memory().total <= (18 * 1024 ** 3)
    except Exception:
        return True


class _LlamaCppGgufEmbedder:
    """In-process llama-cpp-python Qwen3-Embedding-0.6B-Q8_0.gguf CPU embedder with true batching."""

    def __init__(self):
        from llama_cpp import Llama
        from kobold_manager import resolve_kobold_dir

        t0 = time.perf_counter()
        self.use_gpu = False
        kobold_dir = resolve_kobold_dir()
        gguf_path = str(kobold_dir / GGUF_EMBED_FILENAME)
        if not os.path.exists(gguf_path):
            raise FileNotFoundError(f"GGUF embedding model not found: {gguf_path}")

        low_ram = _is_low_ram_windows()
        n_ctx = 1024 if low_ram else 2048
        n_batch = 1024 if low_ram else 2048
        self._max_batch_chars = 3200 if low_ram else 6000

        n_threads = min(6, max(1, (os.cpu_count() or 4) // 2))
        self.llm: Any = Llama(
            model_path=gguf_path,
            embedding=True,
            n_gpu_layers=0,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_ubatch=GGUF_EMBED_CTX,
            use_mmap=True,
            flash_attn=True,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            verbose=False,
        )
        print(
            f"✅ In-process GGUF Embedder loaded ({GGUF_EMBED_FILENAME}, CPU, "
            f"ctx={n_ctx}/ub=512, flash_attn=True, threads={n_threads}) in {time.perf_counter() - t0:.2f}s"
        )

    def shutdown(self) -> None:
        if hasattr(self, "llm") and self.llm is not None:
            try:
                self.llm.close()
            except Exception:
                pass
            self.llm = None

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        vec = vec.astype(np.float32, copy=False)
        vec_norm = float(np.linalg.norm(vec))
        if vec_norm > 1e-12:
            vec = vec / vec_norm
        return vec

    def embed_one(self, text: str) -> np.ndarray:
        candidate = text or " "
        for _ in range(4):
            try:
                resp = self.llm.create_embedding(candidate)
                emb = resp["data"][0]["embedding"]
                return self._l2_normalize(np.asarray(emb, dtype=np.float32))
            except Exception:
                if len(candidate) <= 256:
                    raise
                candidate = candidate[: max(256, len(candidate) // 2)]
        raise RuntimeError(f"In-process GGUF Embedder failed (len={len(text)})")

    def embed_batch(self, texts: list[str], batch_size: int = ONNX_EMBED_MICRO_BATCH) -> list[np.ndarray]:
        if not texts:
            return []
        max_items = max(1, min(batch_size or ONNX_EMBED_MICRO_BATCH, 8))
        max_batch_chars = getattr(self, "_max_batch_chars", 6000)  # safely inside n_ctx
        results: list[np.ndarray] = []

        batch: list[str] = []
        batch_chars = 0

        def _flush(items: list[str]) -> None:
            if not items:
                return
            try:
                resp = self.llm.create_embedding([t or " " for t in items])
                data = resp.get("data") or []
                if len(data) == len(items):
                    for item in data:
                        results.append(self._l2_normalize(np.asarray(item["embedding"], dtype=np.float32)))
                    return
            except Exception:
                pass
            for t in items:
                results.append(self.embed_one(t))

        for t in texts:
            t_len = len(t)
            if batch and (len(batch) >= max_items or batch_chars + t_len > max_batch_chars):
                _flush(batch)
                batch = []
                batch_chars = 0
            batch.append(t)
            batch_chars += t_len

        _flush(batch)
        return results


class _KoboldGgufEmbedder:
    """Managed KoboldCpp Qwen3-Embedding-0.6B-Q8_0.gguf embedder (CPU in prod, GPU for migration)."""

    def __init__(self, use_gpu: bool = False, port: int = GGUF_EMBED_PORT):
        import atexit
        import subprocess
        import requests
        from kobold_manager import resolve_kobold_dir, resolve_kobold_executable
        import llama_server_manager

        t0 = time.perf_counter()
        self.use_gpu = use_gpu
        self.port = port
        self.url = f"http://127.0.0.1:{port}/v1/embeddings"
        self.session = requests.Session()
        self.proc = None

        models_dir = resolve_kobold_dir()
        gguf_path = str(models_dir / GGUF_EMBED_FILENAME)
        if not os.path.exists(gguf_path):
            raise FileNotFoundError(f"GGUF embedding model not found: {gguf_path}")

        # Reuse if an embedding server is already healthy on this port (unless GPU migration explicitly requested)
        if not use_gpu and self._is_healthy():
            print(f"✅ GGUF Embedder reusing existing server on port {port}")
            return

        llama_exe = (
            llama_server_manager.resolve_llama_server_executable()
            if llama_server_manager.is_llama_server_enabled()
            else None
        )
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }

        if llama_exe is not None and llama_exe.is_file():
            # Primary: llama-server CPU (or GPU) embedding worker on port 5003
            cmd = [
                str(llama_exe),
                "-m", gguf_path,
                "-ngl", "99" if use_gpu else "0",
                "--embedding",
                "--pooling", "last",
                "-c", str(GGUF_EMBED_CTX),
                "-b", str(GGUF_EMBED_CTX),
                "-ub", str(GGUF_EMBED_CTX),
                "-t", "6",
                "-tb", "6",
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            if os.name == "nt":
                cmd.extend(["--load-mode", "dio"])
            popen_kwargs["cwd"] = str(llama_exe.parent)
            backend_tag = "llama-server"
        else:
            # Legacy KoboldCpp fallback
            kobold_exe_path = resolve_kobold_executable(models_dir)
            if kobold_exe_path is None or not kobold_exe_path.exists():
                raise FileNotFoundError(f"Neither llama-server nor KoboldCpp found for embedder in {models_dir}")
            kobold_exe = str(kobold_exe_path)
            if use_gpu:
                cmd = [
                    kobold_exe,
                    "--nomodel",
                    "--embeddingsmodel", gguf_path,
                    "--embeddingsgpu",
                    "--usevulkan",
                    "--gpulayers", "99",
                    "--embeddingsmaxctx", str(GGUF_EMBED_CTX),
                    "--port", str(port),
                    "--quiet",
                ]
            else:
                cmd = [
                    kobold_exe,
                    "--nomodel",
                    "--embeddingsmodel", gguf_path,
                    "--gpulayers", "0",
                    "--threads", "6",
                    "--blasthreads", "6",
                    "--blasbatchsize", "512",
                    "--contextsize", str(GGUF_EMBED_CTX),
                    "--embeddingsmaxctx", str(GGUF_EMBED_CTX),
                    "--port", str(port),
                    "--quiet",
                ]
            if os.name == "nt":
                cmd.extend(["--usedirectio", "--skiplauncher", "--singleinstance", "--host", "127.0.0.1"])
            backend_tag = "koboldcpp"

        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )

        self.proc = subprocess.Popen(cmd, **popen_kwargs)
        atexit.register(self.shutdown)

        for _ in range(90):
            if self._is_healthy():
                mode = f"{backend_tag} {'GPU' if use_gpu else 'CPU (ctx=512)'}"
                print(f"✅ GGUF Embedder loaded ({GGUF_EMBED_FILENAME}, {mode}) in {time.perf_counter() - t0:.2f}s")
                return
            if self.proc.poll() is not None:
                raise RuntimeError(f"GGUF Embedder ({backend_tag}) exited early with code {self.proc.returncode}")
            time.sleep(0.25)

        self.shutdown()
        raise RuntimeError(f"GGUF Embedder startup timed out on port {port}")

    def _is_healthy(self) -> bool:
        try:
            r = self.session.post(self.url, json={"input": "ping"}, timeout=1.5)
            if r.status_code == 200:
                data = r.json().get("data") or []
                return bool(data and data[0].get("embedding"))
        except Exception:
            pass
        return False

    def shutdown(self) -> None:
        import subprocess
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                        timeout=5,
                    )
                except Exception:
                    pass
                if proc.poll() is None:
                    proc.kill()
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except Exception:
                    proc.kill()

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        vec = vec.astype(np.float32, copy=False)
        vec_norm = float(np.linalg.norm(vec))
        if vec_norm > 1e-12:
            vec = vec / vec_norm
        return vec

    def embed_one(self, text: str) -> np.ndarray:
        """Embed a single already-prefixed string with context-overflow fallback."""
        # Cap upfront to ~1200 chars (~300 tokens) so long creative prompts don't overflow
        # ctx=512 and trigger 2-3x slow CPU retry-shrinks on port 5003.
        candidate = (text or " ")[:1200]
        for _ in range(4):
            resp = self.session.post(self.url, json={"input": candidate}, timeout=30)
            if resp.status_code == 200:
                data = resp.json().get("data") or []
                emb = data[0].get("embedding") if data else None
                if emb:
                    return self._l2_normalize(np.asarray(emb, dtype=np.float32))
            # Shrink text if it exceeded the 512-token context window
            if len(candidate) <= 256:
                break
            candidate = candidate[: max(256, len(candidate) // 2)]
        raise RuntimeError(f"GGUF Embedder returned empty embedding (len={len(text)})")

    def embed_batch(self, texts: list[str], batch_size: int = ONNX_EMBED_MICRO_BATCH) -> list[np.ndarray]:
        if not texts:
            return []
        return [self.embed_one(t) for t in texts]


_SKIP_INPROC_MARKER = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "database", ".skip_inproc_llama_cpp"
)
_QUERY_EMBED_LRU: dict[str, np.ndarray] = {}
_QUERY_EMBED_LRU_LOCK = threading.Lock()
_QUERY_EMBED_LRU_MAX = 256


def _should_skip_inproc_llama_cpp() -> bool:
    if os.name != "nt":
        return False
    return os.path.exists(_SKIP_INPROC_MARKER)


def _mark_skip_inproc_llama_cpp(reason: str) -> None:
    try:
        os.makedirs(os.path.dirname(_SKIP_INPROC_MARKER), exist_ok=True)
        with open(_SKIP_INPROC_MARKER, "w", encoding="utf-8") as f:
            f.write(reason[:200])
    except OSError:
        pass


def _get_shared_onnx_embedder(use_gpu: bool = False) -> _LlamaCppGgufEmbedder | _KoboldGgufEmbedder:
    global _SHARED_ONNX_EMBEDDER
    with _ONNX_LOCK:
        if _SHARED_ONNX_EMBEDDER is None or (use_gpu and not _SHARED_ONNX_EMBEDDER.use_gpu):
            if _SHARED_ONNX_EMBEDDER is not None:
                _SHARED_ONNX_EMBEDDER.shutdown()
            skip_inproc_windows = (
                os.name == "nt"
                and os.environ.get("OSIA_EMBED_BACKEND", "").strip().lower() != "llama_cpp"
                and _should_skip_inproc_llama_cpp()
            )
            if use_gpu:
                _SHARED_ONNX_EMBEDDER = _KoboldGgufEmbedder(use_gpu=True)
            elif (
                os.environ.get("OSIA_EMBED_BACKEND", "").strip().lower() == "koboldcpp"
                or skip_inproc_windows
            ):
                _SHARED_ONNX_EMBEDDER = _KoboldGgufEmbedder(use_gpu=False)
            else:
                try:
                    _SHARED_ONNX_EMBEDDER = _LlamaCppGgufEmbedder()
                except (ImportError, OSError, RuntimeError) as exc:
                    if os.name == "nt":
                        _mark_skip_inproc_llama_cpp(str(exc))
                    print(
                        f"⚠️ [MemoryEngine] In-process llama-cpp-python unavailable ({exc}); "
                        "falling back to KoboldCpp CPU embedder on port 5003."
                    )
                    _SHARED_ONNX_EMBEDDER = _KoboldGgufEmbedder(use_gpu=False)
        return _SHARED_ONNX_EMBEDDER


def shutdown_gguf_embedder() -> None:
    global _SHARED_ONNX_EMBEDDER
    with _ONNX_LOCK:
        if _SHARED_ONNX_EMBEDDER is not None:
            _SHARED_ONNX_EMBEDDER.shutdown()
            _SHARED_ONNX_EMBEDDER = None


def embed_texts_onnx(
    texts: list[str],
    is_query: bool = False,
    batch_size: int = ONNX_EMBED_MICRO_BATCH,
    query_instruction: str | None = None,
    use_gpu: bool = False,
) -> list[np.ndarray]:
    """Thread-safe shared GGUF embedding helper for MemoryEngine and ModelRouter."""
    if not texts:
        return []
    if is_query:
        prefix = (
            f"Instruct: {query_instruction}\nQuery: "
            if query_instruction
            else QWEN3_QUERY_PREFIX
        )
        max_chars = 512
    else:
        prefix = ""
        max_chars = MemoryEngine.MAX_EMBED_CHARS
    prefixed = [prefix + (t[:max_chars] if t else "") for t in texts]

    # Fast-path LRU cache so ModelRouter and RAG never embed the same query twice on CPU
    cached_map: dict[str, np.ndarray] = {}
    missing: list[str] = []
    with _QUERY_EMBED_LRU_LOCK:
        for p in dict.fromkeys(prefixed):
            hit = _QUERY_EMBED_LRU.get(p)
            if hit is not None:
                cached_map[p] = hit
            else:
                missing.append(p)

    if not missing:
        return [cached_map[t] for t in prefixed]

    unique_sorted = sorted(missing, key=len)

    def _run():
        embedder = _get_shared_onnx_embedder(use_gpu=use_gpu)
        vecs = embedder.embed_batch(unique_sorted, batch_size=batch_size)
        fresh_map = dict(zip(unique_sorted, vecs))
        with _QUERY_EMBED_LRU_LOCK:
            for k, v in fresh_map.items():
                _QUERY_EMBED_LRU[k] = v
                while len(_QUERY_EMBED_LRU) > _QUERY_EMBED_LRU_MAX:
                    _QUERY_EMBED_LRU.pop(next(iter(_QUERY_EMBED_LRU)))
        merged = {**cached_map, **fresh_map}
        return [merged[t] for t in prefixed if t in merged]

    return _ONNX_POOL.submit(_run).result()


class MemoryEngine:
    """Vector memory store with retrieval pipeline and rolling summarizer."""

    def __init__(self, db_path=None):
        db_path = db_path or DB_PATH
        self._embed_lock = _ONNX_LOCK
        self._embed_pool = _ONNX_POOL

        # 1. ChromaDB — single unified collection with metadata["domain"] tags
        self.collection = None
        try:
            self.chroma_client = chromadb.PersistentClient(path=db_path)
            self.collection = self.chroma_client.get_or_create_collection(
                name="conversation_memory",
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            print(f"❌ Failed to init ChromaDB: {e}")
            self.chroma_client = None

        # 2. Local Embeddings
        self.embed_model = "onnx_int8" if _SHARED_ONNX_EMBEDDER is not None else None

        # 3. Tokenizer
        self._hf_tokenizer_loaded = False
        self.hf_tokenizer = None
        self.tiktoken_tokenizer = None
        self.last_packed_docs = []
        self._preload_lock = threading.Lock()
        self._preload_started = False

    def preload(self) -> bool:
        """Asynchronously load heavy models once to prevent latency spikes on first query.
        Returns True if preload was initiated, False if already started/completed."""
        with self._preload_lock:
            if self._preload_started:
                return False
            self._preload_started = True

        def _load():
            try:
                print("   -> Preloading Gemma 4 & Tiktoken via DispatchManager...")
                from dispatch_manager import dispatch_manager
                dispatch_manager._get_gemma_tokenizer()
                dispatch_manager._get_tiktoken_tokenizer()
            except Exception as e:
                print(f"⚠️ Preload Tokenizers failed ({e})")

        def _load_embed():
            if not self.embed_model or _SHARED_ONNX_EMBEDDER is None:
                print("   -> Preloading GGUF Embedder (Harrier-OSS-v1-0.6B-Q8_0)...")
                _get_shared_onnx_embedder()
                self.embed_model = "gguf_q8_0"
        self._embed_pool.submit(_load_embed)
            
        threading.Thread(target=_load, daemon=True).start()
        return True

    # -------------------------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------------------------
    def count_tokens(self, text: str, model_id: str | None = None) -> int:
        """Count tokens using unified dispatch_manager (google/gemma-4-31B + tiktoken)."""
        if not text:
            return 0
        from dispatch_manager import dispatch_manager
        return dispatch_manager.count_tokens(text, model_id=model_id)

    def _cap_ai_reply_for_packing(self, text: str, max_ai_tokens: int = PACK_MAX_AI_TOKENS) -> str:
        """Preserve full User prompt while capping verbose AI replies to max_ai_tokens."""
        if not text or max_ai_tokens <= 0:
            return text
        if "\nAI: " in text:
            user_part, ai_body = text.split("\nAI: ", 1)
            prefix = f"{user_part}\nAI: "
        elif text.startswith("AI: "):
            ai_body = text[4:]
            prefix = "AI: "
        else:
            return text

        if self.count_tokens(ai_body) <= max_ai_tokens:
            return text

        suffix = " [...]"
        low, high = 0, len(ai_body)
        best = ""
        while low <= high:
            mid = (low + high) // 2
            snippet = ai_body[:mid].rstrip()
            if mid < len(ai_body) and " " in snippet:
                last_space = snippet.rfind(" ")
                if last_space > mid // 2:
                    snippet = snippet[:last_space].rstrip()
            cand = (snippet + suffix) if snippet else suffix.strip()
            if self.count_tokens(cand) <= max_ai_tokens:
                best = cand
                low = mid + 1
            else:
                high = mid - 1
        return prefix + (best or suffix.strip())

    MAX_EMBED_CHARS = 1800  # ~450 tokens; safely fits within GGUF_EMBED_CTX = 512.
    def _embed_batch(self, texts, batch_size=128, is_query=False, query_instruction: str | None = None):
        if not texts:
            return []
        try:
            micro_batch = max(1, min(int(batch_size or ONNX_EMBED_MICRO_BATCH), 16))
            if query_instruction is not None:
                vectors = embed_texts_onnx(
                    texts,
                    is_query=is_query,
                    batch_size=micro_batch,
                    query_instruction=query_instruction,
                )
            else:
                vectors = embed_texts_onnx(texts, is_query=is_query, batch_size=micro_batch)
            self.embed_model = "onnx_int8"
            return vectors
        except Exception as e:
            print(f"⚠️ ONNX Embedder failed: {e}")
            return []

    def classify_domain(self, text: str | None, query_vector=None) -> str:
        """Classify text (or precomputed vector) into tech/creative/personal/general."""
        if query_vector is None:
            cleaned = (text or "").strip()
            if not cleaned:
                return "general"
            vecs = self._embed_batch([cleaned], is_query=True)
            if not vecs:
                return "general"
            query_vector = vecs[0]
        return classify_domain_from_vector(query_vector)

    # -------------------------------------------------------------------------
    # SAVE: Write conversation pair to ChromaDB
    # -------------------------------------------------------------------------
    def save_to_vector_db(self, user_msg, ai_msg, internal_note=None, timestamp=None, thread_id=None, domain=None):
        """Sanitize, embed, and store a conversation pair in the unified collection.
        Returns the vector_id on success, None if skipped (empty AI) or on failure."""
        if not self.collection:
            return None

        clean_user, clean_ai = clean_pair_for_storage(user_msg, ai_msg)
        if not clean_ai:
            return None

        resolved_domain = (
            self.classify_domain(clean_user or clean_ai)
            if domain is None
            else normalize_domain(domain)
        )
        ts = time.time() if timestamp is None else timestamp
        combined_text = f"User: {clean_user}\nAI: {clean_ai}"

        import datetime, uuid
        dt = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc)
        date_str = dt.strftime("%Y%m%d_%H%M%S")
        short_uuid = str(uuid.uuid4())[:6]
        new_id = f"pair_{date_str}_{short_uuid}"

        try:
            vectors = self._embed_batch([combined_text], is_query=False)
            if not vectors:
                return None
            embedding = vectors[0].tolist()
            self.collection.add(
                documents=[combined_text],
                embeddings=[embedding],
                metadatas=[{
                    "type": "conversation_pair",
                    "epoch_timestamp": ts,
                    "thread_id": thread_id,
                    "domain": resolved_domain,
                }],
                ids=[new_id],
            )
            return new_id
        except Exception as e:
            print(f"❌ Failed to save to vector DB (domain={resolved_domain}): {e}")
            return None

    def delete_thread_vectors(self, thread_id: int) -> int:
        """Delete all vector DB entries belonging to thread_id. Returns number of deleted entries."""
        if not self.collection:
            return 0
        try:
            count = 0
            if hasattr(self.collection, "get"):
                existing = self.collection.get(where={"thread_id": thread_id}, include=[])
                if isinstance(existing, dict):
                    ids = existing.get("ids") or []
                    count = len(ids)
                    if count == 0:
                        return 0
            self.collection.delete(where={"thread_id": thread_id})
            print(f"🗑️ Deleted {count} vector(s) for Thread {thread_id} from ChromaDB.")
            return count
        except Exception as e:
            print(f"⚠️ Failed to delete vectors for Thread {thread_id}: {e}")
            return 0

    # -------------------------------------------------------------------------
    # RETRIEVE: Full retrieval pipeline
    # -------------------------------------------------------------------------
    def retrieve_packed_context(
        self,
        query,
        db_conn,
        token_budget=None,
        domains=None,
        query_domain=None,
        start_ts=None,
        end_ts=None,
        hours_ago=None,
        start_date=None,
        end_date=None,
        now_ts=None,
        pack_max_ai_tokens: int | None = None,
        current_thread_id: int | None = None,
        query_instruction: str | None = None,
    ):
        """
        Run the full retrieval pipeline against the unified 'conversation_memory' collection:
        1. Semantic vector search (ChromaDB, optionally filtered by domains and time window)
        2. Keyword fallback & SQLite date-range paired-turn search (chat_history via db_conn)
        3. Deduplication (preferring embedded/ID-bearing candidates)
        4. Bounded Asymptotic RFM, Soft Domain Boost, Acronym/Keyword & Window Boost
        5. MMR reranking (using composite rfm_score as relevance)
        6. Token-budget packing with oversized candidate slicing (no silent drop cliff)

        Returns:
            (packed_text: str, token_count: int)
        """
        t_start = time.time()
        clock_now = time.time() if now_ts is None else float(now_ts)
        self.last_packed_docs = []

        if token_budget is None:
            token_budget = RAG_CONTEXT_BUDGET

        if not self.collection:
            return "", 0

        # Resolve time window from parameters and/or query phrases
        resolved_start_ts, resolved_end_ts = parse_time_window(
            hours_ago=hours_ago,
            start_date=start_date,
            end_date=end_date,
            query=query,
            now=clock_now,
        )
        if start_ts is not None:
            resolved_start_ts = float(start_ts)
        if end_ts is not None:
            resolved_end_ts = float(end_ts)

        # Step 1: Embed query + Semantic search on single unified collection
        t0 = time.time()
        if query_instruction is not None:
            embedded = self._embed_batch([query], is_query=True, query_instruction=query_instruction)
        else:
            embedded = self._embed_batch([query], is_query=True)
        query_vector = embedded[0].tolist() if embedded else None
        print(f"🔍 RAG - Embed query took: {time.time() - t0:.2f}s")

        if query_domain is not None:
            resolved_query_domain = normalize_domain(query_domain)
        elif domains and len(domains) == 1:
            resolved_query_domain = normalize_domain(domains[0])
        else:
            resolved_query_domain = self.classify_domain(query, query_vector=query_vector)

        t1 = time.time()
        candidates = []
        if query_vector is not None:
            try:
                col_count = self.collection.count()
            except Exception:
                col_count = 0

            if col_count > 0:
                type_filter: dict[str, Any] = {"$or": [
                    {"type": "conversation_pair"},
                    {"type": "internal_monologue"},
                ]}
                where_filter: dict[str, Any] = type_filter
                if domains is not None:
                    norm_domains = list(dict.fromkeys(normalize_domain(d) for d in domains))
                    if norm_domains and set(norm_domains) != set(DOMAINS):
                        domain_clause: dict[str, Any] = (
                            {"domain": norm_domains[0]}
                            if len(norm_domains) == 1
                            else {"domain": {"$in": norm_domains}}
                        )
                        where_filter = {"$and": [type_filter, domain_clause]}

                # Global vector search
                try:
                    vector_results = self.collection.query(
                        query_embeddings=[query_vector],
                        n_results=min(60, col_count),
                        where=where_filter,
                        include=["documents", "distances", "metadatas", "embeddings"],
                    )
                    self._parse_vector_results(vector_results, candidates)
                except Exception as e:
                    print(f"⚠️ Vector search failed: {e}")

                # Time-windowed vector search (guarantees recent/windowed memories enter candidate pool)
                if resolved_start_ts is not None or resolved_end_ts is not None:
                    time_conds: list[dict[str, Any]] = []
                    if resolved_start_ts is not None:
                        time_conds.append({"epoch_timestamp": {"$gte": float(resolved_start_ts)}})
                    if resolved_end_ts is not None:
                        time_conds.append({"epoch_timestamp": {"$lte": float(resolved_end_ts)}})
                    time_clause: dict[str, Any] = time_conds[0] if len(time_conds) == 1 else {"$and": time_conds}
                    time_where: dict[str, Any] = {"$and": [type_filter, time_clause]}
                    try:
                        time_vector_results = self.collection.query(
                            query_embeddings=[query_vector],
                            n_results=min(30, col_count),
                            where=time_where,
                            include=["documents", "distances", "metadatas", "embeddings"],
                        )
                        self._parse_vector_results(time_vector_results, candidates)
                    except Exception as e:
                        print(f"⚠️ Time-windowed vector query failed: {e}")

        print(f"🔍 RAG - ChromaDB search (query_domain={resolved_query_domain}) took: {time.time() - t1:.2f}s")

        # Step 2: Keyword fallback & SQLite Date-Range Paired-Turn Search
        keywords = _extract_search_keywords(query)
        if db_conn:
            cursor = db_conn.cursor()
            time_clauses = []
            time_params = []
            if resolved_start_ts is not None:
                start_iso = datetime.datetime.fromtimestamp(resolved_start_ts, datetime.timezone.utc).isoformat()
                time_clauses.append("iso_timestamp >= ?")
                time_params.append(start_iso)
            if resolved_end_ts is not None:
                end_iso = datetime.datetime.fromtimestamp(resolved_end_ts, datetime.timezone.utc).isoformat()
                time_clauses.append("iso_timestamp <= ?")
                time_params.append(end_iso)
            time_sql = (" AND " + " AND ".join(time_clauses)) if time_clauses else ""

            matched_rows = []
            seen_row_ids = set()

            if keywords:
                for word in keywords:
                    sql = (
                        f"SELECT id, thread_id, role, iso_timestamp, content FROM chat_history "
                        f"WHERE content LIKE ? AND role != 'system_note'{time_sql} "
                        f"ORDER BY id DESC LIMIT 5"
                    )
                    params = [f"%{word}%"] + list(time_params)
                    try:
                        cursor.execute(sql, tuple(params))
                        for r in cursor.fetchall():
                            if r[0] not in seen_row_ids:
                                seen_row_ids.add(r[0])
                                matched_rows.append(r)
                    except Exception as e:
                        print(f"⚠️ SQLite keyword search failed for '{word}': {e}")

            # If time window is set, also retrieve recent rows in that window
            if time_clauses and len(matched_rows) < 5:
                thread_filter_sql = ""
                window_params = list(time_params)
                if current_thread_id is not None and not keywords:
                    thread_filter_sql = " AND thread_id = ?"
                    window_params.append(current_thread_id)
                sql = (
                    f"SELECT id, thread_id, role, iso_timestamp, content FROM chat_history "
                    f"WHERE role != 'system_note'{time_sql}{thread_filter_sql} "
                    f"ORDER BY id DESC LIMIT 10"
                )
                try:
                    cursor.execute(sql, tuple(window_params))
                    for r in cursor.fetchall():
                        if r[0] not in seen_row_ids:
                            seen_row_ids.add(r[0])
                            matched_rows.append(r)
                except Exception as e:
                    print(f"⚠️ SQLite time window fetch failed: {e}")

            # Reconstruct full User: ...\nAI: ... pairs from matched rows
            seen_paired_turns = set()
            for row_id, thread_id, role, iso_ts, content in matched_rows:
                user_text = ""
                ai_text = ""
                turn_id = row_id

                if role == "user":
                    user_text = content
                    try:
                        cursor.execute(
                            "SELECT id, content FROM chat_history "
                            "WHERE thread_id = ? AND role = 'assistant' AND (iso_timestamp = ? OR id = ?) "
                            "LIMIT 1",
                            (thread_id, iso_ts, row_id + 1),
                        )
                        ai_row = cursor.fetchone()
                        if ai_row:
                            ai_text = ai_row[1]
                    except Exception:
                        pass
                elif role == "assistant":
                    ai_text = content
                    try:
                        cursor.execute(
                            "SELECT id, content FROM chat_history "
                            "WHERE thread_id = ? AND role = 'user' AND (iso_timestamp = ? OR id = ?) "
                            "LIMIT 1",
                            (thread_id, iso_ts, row_id - 1),
                        )
                        u_row = cursor.fetchone()
                        if u_row:
                            user_text = u_row[1]
                            turn_id = u_row[0]
                    except Exception:
                        pass

                turn_key = (thread_id, turn_id)
                if turn_key in seen_paired_turns:
                    continue
                seen_paired_turns.add(turn_key)

                clean_u, clean_a = clean_pair_for_storage(user_text, ai_text)
                if not clean_u and not clean_a:
                    continue

                full_text = (
                    f"User: {clean_u}\nAI: {clean_a}"
                    if (clean_u and clean_a)
                    else (f"User: {clean_u}" if clean_u else f"AI: {clean_a}")
                )

                try:
                    dt_val = datetime.datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
                    epoch_ts = dt_val.timestamp()
                except Exception:
                    epoch_ts = clock_now

                kw_matches = sum(
                    1 for kw in keywords
                    if re.search(r'(?i)\b' + re.escape(kw) + r'\b', full_text)
                ) if keywords else 1
                base_score = 0.50 + (0.25 * (kw_matches / max(1, len(keywords))))

                candidates.append({
                    "id": None,
                    "text": full_text[:8000],
                    "score": min(0.95, base_score),
                    "source": "sqlite_paired",
                    "meta": {
                        "epoch_timestamp": epoch_ts,
                        "thread_id": thread_id,
                        "domain": "general",
                        "reference_count": 0,
                    },
                    "embedding": None,
                })

        # Step 3: Deduplicate (prefer candidate with vector embedding and ID)
        seen_hashes = {}
        for c in candidates:
            norm_key = re.sub(r"\s+", " ", c["text"][:400]).strip()
            if norm_key not in seen_hashes:
                seen_hashes[norm_key] = c
            else:
                if seen_hashes[norm_key].get("embedding") is None and c.get("embedding") is not None:
                    seen_hashes[norm_key] = c
                elif seen_hashes[norm_key].get("id") is None and c.get("id") is not None:
                    seen_hashes[norm_key] = c
        top_cosine_sim = max(
            (float(c.get("score", 0.0)) for c in seen_hashes.values() if c.get("source") == "vector"),
            default=0.0,
        )
        effective_floor = max(MIN_VECTOR_COSINE_SIM, top_cosine_sim - VECTOR_COSINE_DROPOFF)
        unique_candidates = [
            c for c in seen_hashes.values()
            if c.get("source") != "vector" or float(c.get("score", 0.0)) >= effective_floor
        ]

        if not unique_candidates:
            return "", 0

        # Step 3.5: Bounded RFM + Soft Domain Boost + Keyword/Acronym & Window Boost Interceptor
        current_time = clock_now
        for c in unique_candidates:
            base_score = max(0.0, min(1.0, float(c.get("score", 0.5))))
            meta = c.get("meta", {})
            text = c.get("text", "")

            # 1. Recency (R) with 0.82 asymptotic floor (30-day scale on the 0.18 window)
            epoch_stamp = float(meta.get("epoch_timestamp", current_time))
            age_in_days = max(0.0, (current_time - epoch_stamp) / 86400.0)
            recency_factor = 0.82 + (0.18 * math.exp(-age_in_days / 30.0))

            # 2. Frequency (F) bounded additive boost (caps at +0.05)
            ref_count = int(meta.get("reference_count", 0) or 0)
            freq_boost = min(0.05, 0.02 * math.log1p(ref_count))

            # 3. Soft Domain Boost (D) (+0.03 if non-general domain matches query intent)
            cand_domain = normalize_domain(meta.get("domain", "general"))
            domain_boost = (
                0.03
                if (resolved_query_domain != "general" and cand_domain == resolved_query_domain)
                else 0.0
            )

            # 4. Keyword & Acronym Relevance Boost (capped)
            kw_boost = 0.0
            if keywords:
                matched_kws = [
                    kw for kw in keywords
                    if re.search(r'(?i)\b' + re.escape(kw) + r'\b', text)
                ]
                if matched_kws:
                    kw_boost += 0.08 * (len(matched_kws) / len(keywords))
                    if any(len(kw) <= 4 for kw in matched_kws):
                        kw_boost += 0.03

            # 5. Temporal Window Alignment Boost (capped)
            window_boost = 0.0
            if resolved_start_ts is not None or resolved_end_ts is not None:
                in_window = True
                if resolved_start_ts is not None and epoch_stamp < resolved_start_ts:
                    in_window = False
                if resolved_end_ts is not None and epoch_stamp > resolved_end_ts:
                    in_window = False
                if in_window:
                    window_boost += 0.08
                    if kw_boost > 0:
                        window_boost += 0.04

            # Final composite RFM score with strictly bounded total additive boost
            total_boost = min(0.25, freq_boost + domain_boost + kw_boost + window_boost)
            c["rfm_score"] = (base_score * recency_factor) + total_boost

        # Step 4: MMR Reranking (uses c["rfm_score"] as relevance)
        t2 = time.time()
        vector_candidates = [c for c in unique_candidates if c.get("embedding") is not None]
        keyword_candidates = [c for c in unique_candidates if c.get("embedding") is None]
        keyword_candidates.sort(key=lambda x: x.get("rfm_score", 0.0), reverse=True)

        selected_docs = self._mmr_rerank(
            query_vector=query_vector,
            candidates=vector_candidates,
            top_k=15,
            lambda_param=0.75,
        )
        print(f"🔍 RAG - MMR Reranking took: {time.time() - t2:.2f}s")

        # Merge keyword-matched candidates, sorted by rfm_score
        if not selected_docs:
            selected_docs = keyword_candidates[:10]
        else:
            selected_docs = sorted(
                selected_docs + keyword_candidates[:5],
                key=lambda x: x.get("rfm_score", 0.0),
                reverse=True,
            )

        # Step 5: Two-Pass Budget Packing (Pass 1: Breadth=1/session, Pass 2: Depth<=3/session) & Chronological Ordering
        ai_cap = PACK_MAX_AI_TOKENS if pack_max_ai_tokens is None else pack_max_ai_tokens
        packed_entries: list[tuple[float, str, dict]] = []
        current_tokens = 0
        update_ids: list[str] = []
        update_metas: list[Metadata] = []
        session_counts: dict[str, int] = {}
        packed_indices: set[int] = set()

        def _try_pack_doc(doc: dict, session_cap: int) -> tuple[bool, bool]:
            nonlocal current_tokens
            meta = doc.get("meta", {})
            sess_key = meta.get("session_id")
            if sess_key is None or sess_key == "":
                sess_key = meta.get("thread_id")
            sess_key_str = str(sess_key) if (sess_key is not None and str(sess_key) != "") else ""
            if sess_key_str and session_counts.get(sess_key_str, 0) >= session_cap:
                return False, False

            epoch_ts = meta.get("epoch_timestamp")
            sort_ts = float(epoch_ts) if epoch_ts is not None else float("-inf")

            bucket = "[Unknown Time]"
            if epoch_ts:
                epoch_f = float(epoch_ts)
                date_iso = datetime.datetime.fromtimestamp(
                    epoch_f, datetime.timezone.utc
                ).strftime("%Y-%m-%d")
                diff = current_time - epoch_f
                if diff < 600:
                    rel_label = "Past 10 minutes"
                elif diff < 3600:
                    rel_label = "Past hour"
                elif diff < 86400:
                    rel_label = f"Past {max(1, round(diff / 3600.0))} hours"
                elif diff < 86400 * 2:
                    rel_label = "Yesterday"
                elif diff < 86400 * 7:
                    rel_label = "This week"
                elif diff < 86400 * 60:
                    rel_label = "Older"
                else:
                    rel_label = "Older than 2 months"
                bucket = f"[{date_iso} | {rel_label}]"

            cand_tid = meta.get("thread_id")
            is_other_thread = (
                current_thread_id is not None
                and cand_tid is not None
                and str(cand_tid) != str(current_thread_id)
            )
            if is_other_thread:
                bucket = f"{bucket[:-1]} | other thread]"

            raw_text = doc["text"]
            if is_other_thread and doc.get("source") == "sqlite_paired":
                ai_marker = "\nAI: "
                if raw_text.startswith("User: ") and ai_marker in raw_text:
                    u_part, a_part = raw_text.split(ai_marker, 1)
                    if len(u_part) > 1500:
                        u_part = u_part[:1500].rstrip() + " ... [truncated]"
                    raw_text = f"{u_part}{ai_marker}{a_part}"
                elif len(raw_text) > 1500:
                    raw_text = raw_text[:1500].rstrip() + " ... [truncated]"

            packed_body = self._cap_ai_reply_for_packing(raw_text, max_ai_tokens=ai_cap)
            tagged_doc = f"{bucket}\n{packed_body}"
            doc_tokens = self.count_tokens(tagged_doc)

            selected_text = ""
            stop_now = False
            if current_tokens + doc_tokens <= token_budget:
                selected_text = tagged_doc
                current_tokens += doc_tokens
            else:
                remaining_budget = token_budget - current_tokens
                if remaining_budget >= 180 and current_tokens == 0:
                    suffix = "\n[... memory truncated ...]"
                    low, high = 0, len(tagged_doc)
                    best_slice = ""
                    while low <= high:
                        mid = (low + high) // 2
                        cand_text = tagged_doc[:mid].rstrip() + suffix
                        if self.count_tokens(cand_text) <= remaining_budget:
                            best_slice = cand_text
                            low = mid + 1
                        else:
                            high = mid - 1
                    if best_slice:
                        selected_text = best_slice
                        current_tokens += self.count_tokens(best_slice)
                    stop_now = True
                else:
                    return False, remaining_budget < 40

            doc_entry = dict(doc)
            doc_entry["packed_bucket"] = bucket
            packed_entries.append((sort_ts, selected_text, doc_entry))
            if sess_key_str:
                session_counts[sess_key_str] = session_counts.get(sess_key_str, 0) + 1
            if doc.get("source") == "vector" and doc.get("id"):
                upd_meta: dict[str, Any] = dict(meta)
                upd_meta["reference_count"] = int(upd_meta.get("reference_count", 0) or 0) + 1
                update_ids.append(doc["id"])
                update_metas.append(upd_meta)
            return True, stop_now

        # Pass 1 (Breadth): Pack 1 highest-scoring turn per unique session, capped at
        # PACK_PASS1_MAX_SESSIONS and PACK_PASS1_BUDGET_RATIO of token_budget so Pass 2 gets depth room.
        pass1_token_cap = int(token_budget * PACK_PASS1_BUDGET_RATIO)
        for idx, doc in enumerate(selected_docs):
            packed, stop = _try_pack_doc(doc, session_cap=1)
            if packed:
                packed_indices.add(idx)
            if stop or len(session_counts) >= PACK_PASS1_MAX_SESSIONS or current_tokens >= pass1_token_cap:
                break

        # Pass 2 (Depth): Fill leftover token budget with 2nd/3rd turns from highest-scoring sessions.
        if token_budget - current_tokens >= 40:
            for idx, doc in enumerate(selected_docs):
                if idx in packed_indices:
                    continue
                packed, stop = _try_pack_doc(doc, session_cap=PACK_MAX_PER_SESSION)
                if packed:
                    packed_indices.add(idx)
                if stop:
                    break

        # Sort final selected memories chronologically (oldest -> newest) so later updates sit last.
        packed_entries.sort(key=lambda item: item[0])
        packed_text = [item[1] for item in packed_entries]
        packed_docs = [item[2] for item in packed_entries]

        if update_ids and self.collection:
            try:
                self.collection.update(ids=update_ids, metadatas=update_metas)
            except Exception as e:
                print(f"⚠️ Failed to update reference_count: {e}")

        self.last_packed_docs = packed_docs
        print(f"🔍 RAG - TOTAL RAG TOOK: {time.time() - t_start:.2f}s")
        return "\n\n---\n\n".join(packed_text), current_tokens

    def _parse_vector_results(self, vector_results, candidates):
        """Parse ChromaDB query results into the candidates list."""
        raw_docs = vector_results.get("documents")
        if not raw_docs or len(raw_docs) == 0:
            return

        docs = raw_docs[0]
        raw_dists = vector_results.get("distances")
        dists = raw_dists[0] if raw_dists and len(raw_dists) > 0 else []

        raw_metas = vector_results.get("metadatas")
        metas = raw_metas[0] if raw_metas and len(raw_metas) > 0 else []

        raw_ids = vector_results.get("ids")
        ids = raw_ids[0] if raw_ids and len(raw_ids) > 0 else []

        raw_embs = vector_results.get("embeddings")
        embs = raw_embs[0] if raw_embs and len(raw_embs) > 0 else []

        for i, doc in enumerate(docs):
            distance = dists[i] if i < len(dists) else 1.0
            score = max(0.0, 1.0 - float(distance))
            meta = metas[i] if i < len(metas) and metas[i] is not None else {}
            doc_id = ids[i] if i < len(ids) else None
            emb = embs[i] if i < len(embs) else None
            doc_text = str(doc)[:8000] if doc else ""
            candidates.append({
                "id": doc_id,
                "text": doc_text,
                "score": score,
                "source": "vector",
                "meta": meta,
                "embedding": emb,
                "domain": normalize_domain(meta.get("domain", "general")),
            })

    def _mmr_rerank(self, query_vector, candidates, top_k=15, lambda_param=0.75):
        """Maximal Marginal Relevance reranking using candidate['rfm_score'] as relevance."""
        candidate_embeddings = []
        valid_candidates = []

        # SAFETY RAIL: Only accept candidates with pre-existing embeddings
        for c in candidates:
            if c.get("embedding") is not None:
                candidate_embeddings.append(c["embedding"])
                valid_candidates.append(c)

        if not valid_candidates:
            return []

        selected_indices = []
        candidate_indices = list(range(len(valid_candidates)))

        for _ in range(min(top_k, len(valid_candidates))):
            best_mmr = -np.inf
            best_idx = -1

            for idx in candidate_indices:
                if idx in selected_indices:
                    continue

                current_emb = candidate_embeddings[idx]
                relevance = valid_candidates[idx].get("rfm_score", 0.5)

                if not selected_indices:
                    diversity = 0.0
                else:
                    sims_to_selected = []
                    cur_norm = norm(current_emb)
                    for sel_idx in selected_indices:
                        sel_emb = candidate_embeddings[sel_idx]
                        denom = cur_norm * norm(sel_emb)
                        sim = float(np.dot(current_emb, sel_emb) / denom) if denom > 1e-12 else 0.0
                        sims_to_selected.append(sim)
                    diversity = max(sims_to_selected)

                mmr_score = (lambda_param * relevance) - ((1.0 - lambda_param) * diversity)
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx

            if best_idx != -1:
                selected_indices.append(best_idx)
            else:
                break

        return [valid_candidates[i] for i in selected_indices]

    # -------------------------------------------------------------------------
    # DELTA SUMMARIZER
    # -------------------------------------------------------------------------
    def run_delta_summary(self, new_messages, previous_summary, completion_fn, cheap_model):
        """
        Merge new conversation messages into the rolling summary using a
        background LLM call.

        Args:
            new_messages: List of {"role", "content"} dicts (the delta).
            previous_summary: The current rolling summary string.
            completion_fn: Callable(messages, model_id, max_tokens) -> str.
                           Provided by ContextEngine, already provider-aware.
            cheap_model: Model ID for the summarizer (from models.json defaults).

        Returns:
            Updated summary string.
        """
        # 1. Prepare input
        text_block = ""
        for msg in new_messages:
            timestamp_str = msg.get('iso_timestamp', 'Unknown Time')
            content = str(msg.get("content", ""))[:1200]
            text_block += f"[{timestamp_str}] {msg['role'].upper()}: {content}\n"

        if len(text_block) > 16000:
            text_block = text_block[:16000] + "...[truncated]"

        # Safety cap for the delta
        if self.count_tokens(text_block) > 4000:
            text_block = text_block[:12000] + "...[truncated]..."

        # Cold boot handling
        if previous_summary == "Session just started.":
            previous_summary = ""

        # 2. Call background model
        import datetime
        current_iso_string = datetime.datetime.now(datetime.timezone.utc).isoformat()
        
        try:
            print(f"\n📨 SUMMARISER ({cheap_model}): {len(new_messages)} new messages")

            messages = [
                {"role": "system", "content":
                    f"[System Anchor]: The current system time is {current_iso_string}. Use this as your absolute present for all temporal reasoning.\n\n"
                    "You are a rolling session memory and a temporal archivist.\n"
                    "Your job:\n"
                    "- Preserve the overall purpose and flow of this chat\n"
                    "- Preserve user habits, tone, jokes, preferences\n"
                    "- Preserve recurring facts or themes but final summary should not be repetative\n"
                    "- Do not list technical details or errors.\n"
                    "Rules:\n"
                    "- Output structured bullet points (max 400 tokens)\n"
                    "- Preserve context, user habits, and long-term goals\n"
                    "- Discard trivial chit-chat\n"
                    "- Pay attention to the timestamps attached to each message to understand the flow.\n"
                    "- Note which events happened first and which happened last.\n"
                    "- Compare timestamps to the [System Anchor], and group the events into distinct, relative time buckets (e.g., [Past 10 minutes], [Past hour], [Yesterday], [This week], [Older than 2 months]). Do not write a generic summary; output a structured timeline."
                },
                {"role": "user", "content":
                    f"CURRENT SUMMARY:\n{previous_summary}\n\nNEW DELTA (Recent events):\n{text_block}\n\n"
                    "Merge the New Delta into the Current Summary. Remove outdated info."
                },
            ]

            # completion_fn is provider-aware (from context_engine._call_cheap_model)
            new_summary = completion_fn(messages, cheap_model, max_tokens=400)
            if hasattr(new_summary, "strip"):
                new_summary = new_summary.strip()
            if not new_summary:
                return None

            if not self._is_valid_delta_summary(new_summary, previous_summary):
                print(
                    f"⚠️ Summariser ({cheap_model}) returned truncated/stub output "
                    f"({len(new_summary)} chars); keeping previous rolling summary."
                )
                return None

            print(f"\n📬 SUMMARISER RESPONSE:")
            print(new_summary)
            print("------------------------------------------\n")

            return new_summary

        except Exception as e:
            print(f"⚠️ Summariser ({cheap_model}) failed: {e}")
            return None

    @staticmethod
    def _is_valid_delta_summary(new_summary: str, previous_summary: str = "") -> bool:
        """Reject empty, truncated, or mid-clause stub summaries before overwriting rolling_summary."""
        cleaned = (new_summary or "").strip()
        if not cleaned:
            return False

        words = cleaned.split()
        if len(cleaned) < 40 or len(words) < 8:
            return False

        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        dangling_endings = ("–", "—", "-", ":", ",", "(", "[", "**")
        ends_dangling = bool(lines) and any(lines[-1].endswith(tok) for tok in dangling_endings)
        # Count substantive lines (excluding pure time-bucket headers like **[Past hour]**)
        body_lines = [
            ln for ln in lines
            if not re.match(r"^(?:\*\*|#+)?\s*\[[^\]]+\]\s*(?:\*\*)?:?$", ln)
        ]
        if ends_dangling and (len(body_lines) <= 1 or len(words) < 20):
            return False

        prev_clean = (previous_summary or "").strip()
        if prev_clean and prev_clean != "Session just started." and len(prev_clean) >= 150:
            if len(cleaned) < min(80, int(len(prev_clean) * 0.25)):
                return False

        return True
