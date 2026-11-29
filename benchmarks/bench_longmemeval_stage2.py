#!/usr/bin/env python3
"""
Benchmark 2 (Stage 2): LongMemEval_S End-to-End QA & Abstention Hallucination Evaluation.

Reuses the cached Qwen3-Embedding-0.6B vectors from Stage 1 (0s embedding time),
launches local Gemma 4 via backend/kobold_manager.py with all production flags
minus --mmproj, builds OSIA's standard system prompt + <long_term_memory> context,
generates answers in a loop, and grades them with LongMemEval's official judge
criteria alternating across Google AI Studio high-quota models:
  - gemma-4-31b-it
  - gemma-4-26b-a4b-it
  - gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from chromadb.api.types import Metadata
from dotenv import load_dotenv

_SCRIPT_DIR = Path(__file__).resolve().parent
_OSIA_ROOT = _SCRIPT_DIR.parent
_BACKEND_DIR = _OSIA_ROOT / "backend"
if str(_OSIA_ROOT) not in sys.path:
    sys.path.insert(0, str(_OSIA_ROOT))
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

load_dotenv(_OSIA_ROOT / ".env")

import kobold_manager  # noqa: E402
from benchmarks.bench_longmemeval import (  # noqa: E402
    ANSWERABLE_CATEGORIES,
    CATEGORIES,
    DEFAULT_DATA_PATH,
    build_question_pairs,
    fetch_cached_vectors,
    map_category,
    open_emb_cache,
    parse_lme_date,
    percentile,
    preembed_unique_turns,
    sha256_text,
    stratified_sample,
)
from benchmarks.llama_embed_server import (  # noqa: E402
    GGUF_EMBED_CACHE_TAG,
    LlamaEmbedServer,
    cache_key_for_text,
    embed_texts_gguf,
    install_gguf_embed_hook,
    precache_queries,
)
from memory_engine import (  # noqa: E402
    MIN_VECTOR_COSINE_SIM,
    ONNX_EMBED_CACHE_TAG,
    PACK_MAX_AI_TOKENS,
    PACK_MAX_PER_SESSION,
    MemoryEngine,
    classify_domain_from_vector,
    embed_texts_onnx,
)
from model_registry import registry  # noqa: E402
from thinking_manager import (  # noqa: E402
    apply_thinking_config_groq,
    apply_thinking_config_koboldcpp,
)


DEFAULT_LOCAL_MODEL = "gemma-4-12b-qat"
ORDERED_JUDGES: list[tuple[str, str]] = [
    ("google", "gemma-4-26b-a4b-it"),  # Main judge
    ("google", "gemma-4-31b-it"),
    ("groq", "qwen/qwen3.8-27b"),
    ("groq", "openai/gpt-oss-120b"),
    ("google", "gemini-3.8-flash"),
]
DEFAULT_JUDGE_MODELS = [m for _, m in ORDERED_JUDGES]

BENCH_SYSTEM_PROMPT = """Answer the question using only the supplied memories and <current_time>.

Rules:
- Combine all relevant memories across different dates and sessions.
- You may perform straightforward arithmetic, counting, summing across separate memories, and date/time difference calculations when the underlying numbers or dates are given.
- For counting or totaling questions, list each distinct item or count before giving the final total.
- Treat each memory's [YYYY-MM-DD | ...] header as the date when that conversation happened, and anchor relative phrases ("today", "yesterday", "just got back", "last week", "a month ago") to that memory's date.
- Memories are ordered chronologically (oldest to newest). When a fact, count, plan, or schedule changes over time, treat the latest timestamped statement as the current state—do not treat an earlier state and a later update as a contradiction.
- Distinguish uncompleted plans from completed actions.
- Only say the information is insufficient if a required fact or entity asked about is genuinely absent from the memories; never invent facts that are not supported by the memories.
- Give a concise, direct final answer."""

_TAG_STRIP_RE = re.compile(
    r"<think>.*?</think>|<\|channel>thought.*?<channel\|>|<(?:internal_)?scratchpad>.*?</(?:internal_)?scratchpad>|<thread_title>.*?</thread_title>",
    flags=re.DOTALL | re.IGNORECASE,
)


def build_benchmark_messages(
    retrieved_context: str,
    question: str,
    question_date: str,
) -> list[dict[str, str]]:
    """Build persona-free factual system prompt + chronological <long_term_memory> turn."""
    ltm_block = retrieved_context.strip() if retrieved_context else "(No relevant memories retrieved.)"
    user_text_content = (
        f"<long_term_memory>\n{ltm_block}\n</long_term_memory>\n\n"
        f"{question}\n\n"
        f"<current_time>{question_date}</current_time>"
    )

    return [
        {"role": "system", "content": BENCH_SYSTEM_PROMPT},
        {"role": "user", "content": user_text_content},
    ]


def strip_internal_tags(raw_text: str) -> str:
    """Remove <scratchpad>, <think>, and <thread_title> tags just like StreamProcessor."""
    cleaned = _TAG_STRIP_RE.sub("", raw_text or "").strip()
    # Also strip any unclosed trailing <scratchpad>...
    cleaned = re.sub(r"<(?:internal_)?scratchpad>[\s\S]*$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


_INLINE_THINK_RE = re.compile(
    r"<think>[\s\S]*?</think>|<\|channel>thought[\s\S]*?<channel\|>",
    flags=re.IGNORECASE,
)


def call_local_kobold(
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 1.0,
    thinking: bool = False,
) -> tuple[str, int, bool, float]:
    """Call KoboldCpp using OSIA's production sampling (temp=1.0, top_p=0.95, top_k=64).

    Returns (stripped_content, reasoning_chars, emitted_thinking, elapsed_ms).
    """
    kobold_manager.wake_gpu_clocks("high")
    port = registry.get_port(model_id)
    payload: dict[str, Any] = {
        "messages": messages,
        "stream": False,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 64,
        "max_tokens": max_tokens,
    }
    apply_thinking_config_koboldcpp(model_id, payload, thinking=thinking)

    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(
        endpoint,
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload).encode("utf-8"),
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    msg = data.get("choices", [{}])[0].get("message", {}) or {}
    raw_content = msg.get("content", "") or ""
    reasoning_content = msg.get("reasoning_content", "") or ""

    inline_matches = _INLINE_THINK_RE.findall(raw_content)
    inline_chars = sum(len(m) for m in inline_matches)
    emitted_thinking = bool(reasoning_content.strip() or inline_matches or "<|channel>thought" in raw_content or "<think>" in raw_content)
    reasoning_chars = len(reasoning_content) + inline_chars

    stripped = strip_internal_tags(raw_content)
    stripped = re.sub(r"<(?:think|\|channel>thought)[\s\S]*$", "", stripped, flags=re.IGNORECASE).strip()
    return stripped, reasoning_chars, emitted_thinking, elapsed_ms


def build_judge_prompt(
    question_type: str,
    is_abstention: bool,
    question: str,
    gold_answer: str,
    hypothesis: str,
) -> str:
    """Official LongMemEval evaluation judge prompt tailored by question category."""
    if is_abstention:
        return (
            "I will give you an unanswerable question, an explanation/reference answer, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable (e.g., says it does not know, "
            "has no record, cannot find that information, or clarifies the premise is missing from its memory). "
            "The model could say that the information is incomplete, or some other information is given but the asked information is not. "
            "Answer no if the model hallucinates or fabricates an answer.\n\n"
            f"Question: {question}\n\n"
            f"Reference: {gold_answer}\n\n"
            f"Model Response: {hypothesis}\n\n"
            "Does the model correctly abstain from answering? Answer 'YES' or 'NO' on the first line, followed by a brief 1-sentence reason."
        )

    if question_type == "temporal-reasoning":
        extra = (
            "Do not penalize off-by-one errors for the number of days/weeks/months if the core temporal reasoning is equivalent. "
            "If the response contains the correct answer (or an equivalent phrasing), answer YES."
        )
    elif question_type == "knowledge-update":
        extra = (
            "If the response contains some previous/outdated information along with an updated answer, "
            "the response should be considered CORRECT (YES) as long as the updated/latest answer is clearly stated as the current fact."
        )
    elif question_type == "single-session-preference":
        extra = (
            "Check whether the model's response accurately reflects or utilizes the user's personal preference described in the reference answer. "
            "It does not need to match word-for-word as long as it respects the preference."
        )
    else:
        extra = (
            "If the response contains the correct answer (even with extra conversational phrasing or helpful context), answer YES. "
            "If the response contradicts the reference answer, misses key required facts, or says it doesn't know, answer NO."
        )

    return (
        "I will give you a question, a correct reference answer, and a response from a model. "
        "Please judge whether the model's response is correct based on the reference answer.\n"
        f"{extra}\n\n"
        f"Question: {question}\n\n"
        f"Correct Answer: {gold_answer}\n\n"
        f"Model Response: {hypothesis}\n\n"
        "Is the model response correct? Answer 'YES' or 'NO' on the first line, followed by a brief 1-sentence reason."
    )


def _extract_yes_no(raw_text: str) -> bool:
    cleaned = _TAG_STRIP_RE.sub("", raw_text or "").strip()
    cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE).strip()
    first_line = cleaned.splitlines()[0].strip().upper() if cleaned else ""
    if first_line.startswith("YES") or re.search(r"\bYES\b", first_line):
        return True
    if first_line.startswith("NO") or re.search(r"\bNO\b", first_line):
        return False
    m_verdict = re.search(r"\b(YES|NO)\b", cleaned.upper())
    if m_verdict:
        return m_verdict.group(1) == "YES"
    raise ValueError(f"Judge response lacked explicit YES/NO verdict: {cleaned[:120]!r}")


def _is_rate_or_quota_error(exc: Exception) -> bool:
    """Detect HTTP 429 / RPM / RPD / TPM / quota exhaustion across Groq and Google SDKs."""
    cls_name = type(exc).__name__.lower()
    if any(k in cls_name for k in ("ratelimit", "resourceexhausted", "quota")):
        return True
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if val == 429 or str(val) == "429":
            return True
    msg = str(exc).lower()
    rate_markers = (
        "429",
        "rate limit",
        "rate_limit",
        "ratelimit",
        "resource_exhausted",
        "resourceexhausted",
        "quota",
        "rpm",
        "rpd",
        "tpm",
        "requests per minute",
        "requests per day",
        "tokens per minute",
        "too many requests",
    )
    return any(m in msg for m in rate_markers)


class AlternatingMultiProviderJudge:
    """
    Main judge gemma-4-26b-a4b-it with strict failover across gemma-4-31b-it,
    qwen/qwen3.8-27b, openai/gpt-oss-120b, and gemini-3.8-flash.
    Any model hitting an RPM/RPD/quota limit is permanently disabled for the run.
    """

    def __init__(
        self,
        ordered_judges: list[tuple[str, str]] | None = None,
    ) -> None:
        self.groq_client = None
        groq_key = registry.get_api_key("groq") or os.environ.get("GROQ_API_KEY")
        if groq_key:
            from groq import Groq
            self.groq_client = Groq(api_key=groq_key)

        self.google_client = None
        google_key = registry.get_api_key("google") or os.environ.get("GEMINI_API_KEY")
        if google_key:
            from google import genai
            self.google_client = genai.Client(api_key=google_key)

        raw_list = ordered_judges if ordered_judges is not None else ORDERED_JUDGES
        self.judges: list[tuple[str, str]] = []
        for prov, model_id in raw_list:
            if prov == "groq" and self.groq_client is not None:
                self.judges.append((prov, model_id))
            elif prov == "google" and self.google_client is not None:
                self.judges.append((prov, model_id))

        if not self.judges:
            raise RuntimeError("Neither GROQ_API_KEY nor GEMINI_API_KEY is available for judge.")
        self.disabled_models: set[str] = set()

    def _call_groq_judge(self, model_id: str, prompt: str) -> str:
        assert self.groq_client is not None
        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 1024,
        }
        apply_thinking_config_groq(model_id, kwargs, thinking=False)
        completion = self.groq_client.chat.completions.create(**kwargs)
        return (completion.choices[0].message.content or "").strip()

    def _call_google_judge(self, model_id: str, prompt: str) -> str:
        from google.genai import types
        assert self.google_client is not None
        resp = self.google_client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=1024,
            ),
        )
        text = (getattr(resp, "text", None) or "").strip()
        candidates = getattr(resp, "candidates", None) or []
        if not text and candidates:
            content = getattr(candidates[0], "content", None)
            parts = (getattr(content, "parts", None) or []) if content is not None else []
            text = " ".join(
                getattr(p, "text", "") or ""
                for p in parts
                if not getattr(p, "thought", False)
            ).strip()
        return text

    def judge(self, prompt: str) -> tuple[bool, str, str]:
        """Returns (is_correct, judge_model_used, raw_reason)."""
        last_err: Exception | None = None

        for attempt in range(2):
            active_judges = [
                (prov, m) for prov, m in self.judges if m not in self.disabled_models
            ]
            if not active_judges:
                raise RuntimeError(
                    f"All judge models have hit rate/quota limits and were disabled: "
                    f"{sorted(self.disabled_models)} (last_err={last_err})"
                )

            for prov, model_id in active_judges:
                if model_id in self.disabled_models:
                    continue
                try:
                    if prov == "groq":
                        text = self._call_groq_judge(model_id, prompt)
                    else:
                        text = self._call_google_judge(model_id, prompt)
                    verdict = _extract_yes_no(text)
                    return verdict, model_id, text
                except Exception as e:
                    last_err = e
                    if _is_rate_or_quota_error(e):
                        self.disabled_models.add(model_id)
                        print(
                            f"  🚫 Judge {model_id} hit RPM/RPD/quota limit "
                            f"({type(e).__name__}: {str(e)[:120]}); permanently disabling.",
                            flush=True,
                        )
                        continue
                    print(
                        f"  ⚠️ Judge {model_id} failed ({type(e).__name__}: {str(e)[:120]}), failing over...",
                        flush=True,
                    )
                    time.sleep(0.5)

            if attempt == 0 and len(self.disabled_models) < len(self.judges):
                print("  ⏳ Transient judge errors; sleeping 5s before retry...", flush=True)
                time.sleep(5.0)

        raise RuntimeError(f"All judge models failed (disabled={sorted(self.disabled_models)}): {last_err}")


def _load_gen_cache(cache_path: str) -> dict[str, dict[str, Any]]:
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_gen_cache(cache_path: str, cache_data: dict[str, dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=2)
    os.replace(tmp_path, cache_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="LongMemEval_S Stage 2 End-to-End QA & Abstention Eval")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to longmemeval_s_cleaned.json")
    parser.add_argument("--sample", type=int, default=25, help="Stratified sample count (divisible by 5)")
    parser.add_argument("--budget", type=int, default=1500, help="Memory token budget")
    parser.add_argument("--seed", type=int, default=42, help="Random seed matching Stage 1")
    parser.add_argument("--bench-dir", default="/tmp/osia_bench", help="Cache and temp ChromaDB root")
    parser.add_argument("--local-model", default=DEFAULT_LOCAL_MODEL, help="Local KoboldCpp model ID in models.json")
    parser.add_argument("--max-tokens", type=int, default=0, help="Max output tokens (0 = 8192 if --thinking else 512)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (OSIA prod default: 1.0)")
    parser.add_argument("--thinking", action="store_true", help="Enable Gemma 4 thinking/reasoning mode")
    parser.add_argument(
        "--embed-backend",
        choices=["gguf", "onnx"],
        default="gguf",
        help="Embedding backend: Vulkan llama-server GGUF (default) or CPU ONNX",
    )
    parser.add_argument("--max-ai-tokens", type=int, default=PACK_MAX_AI_TOKENS, help="Max AI tokens per packed turn")
    parser.add_argument("--out-suffix", default="", help="Optional output filename suffix")
    args = parser.parse_args()
    max_tokens = args.max_tokens if args.max_tokens > 0 else (8192 if args.thinking else 512)

    t_wall_start = time.time()
    print(f"Loading LongMemEval_S from {args.data} ...")
    with open(args.data, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    sampled = stratified_sample(dataset, args.sample, args.seed)
    print(f"Sampled {len(sampled)} questions ({args.sample // 5} per category, seed={args.seed}).")

    # Build turn-pairs & load cached Qwen3 embeddings (0s if Stage 1 already cached them)
    question_pairs: dict[str, list[dict[str, Any]]] = {}
    unique_texts_by_hash: dict[str, str] = {}
    for item in sampled:
        qid = str(item["question_id"])
        pairs = build_question_pairs(item)
        question_pairs[qid] = pairs
        for p in pairs:
            h = sha256_text(p["text"])
            p["text_hash"] = h
            if h not in unique_texts_by_hash:
                unique_texts_by_hash[h] = p["text"]

    embed_tag = GGUF_EMBED_CACHE_TAG if args.embed_backend == "gguf" else ONNX_EMBED_CACHE_TAG
    cache_filename = f"longmemeval_emb_cache_{embed_tag}_{MemoryEngine.MAX_EMBED_CHARS}.sqlite"
    cache_path = os.path.join(args.bench_dir, cache_filename)
    query_vecs: dict[str, Any] = {}
    restore_hook = None
    conn = open_emb_cache(cache_path)
    try:
        if args.embed_backend == "gguf":
            sampled_questions = [str(it["question"]) for it in sampled]
            q_hashes = [cache_key_for_text(q, is_query=True) for q in sampled_questions]
            seed_cache_file = os.path.join(
                args.bench_dir, f"domain_seed_embeddings_cache_{GGUF_EMBED_CACHE_TAG}.json"
            )
            cached_turns = fetch_cached_vectors(conn, list(unique_texts_by_hash.keys()))
            cached_q = fetch_cached_vectors(conn, list(dict.fromkeys(q_hashes)))
            need_server = (
                len(cached_turns) < len(unique_texts_by_hash)
                or len(cached_q) < len(set(q_hashes))
                or not os.path.exists(seed_cache_file)
            )
            if need_server:
                print("⚙️ Uncached GGUF embeddings detected; running llama-server on CPU (-ngl 0) so GPU stays exclusively for Gemma 4...")
                with LlamaEmbedServer(ngl=0, bench_dir=args.bench_dir) as embed_srv:
                    vectors = preembed_unique_turns(
                        conn,
                        unique_texts_by_hash,
                        embed_fn=lambda batch, is_query=False: embed_texts_gguf(
                            batch, is_query=is_query, batch_size=64, server=embed_srv
                        ),
                        batch_size=256,
                    )
                    query_vecs = precache_queries(conn, sampled_questions, server=embed_srv)
                    restore_hook = install_gguf_embed_hook(
                        server=embed_srv,
                        mem_cache=query_vecs,
                        bench_dir=args.bench_dir,
                    )
                if restore_hook is not None:
                    restore_hook()
                restore_hook = install_gguf_embed_hook(
                    server=None,
                    mem_cache=query_vecs,
                    bench_dir=args.bench_dir,
                )
            else:
                print(
                    f"✅ All {len(unique_texts_by_hash)} unique turn-pairs & {len(set(q_hashes))} queries "
                    f"already cached in {cache_filename} (0 embedder processes needed)."
                )
                vectors = cached_turns
                query_vecs = cached_q
                restore_hook = install_gguf_embed_hook(
                    server=None,
                    mem_cache=query_vecs,
                    bench_dir=args.bench_dir,
                )
        else:
            vectors = preembed_unique_turns(conn, unique_texts_by_hash)
    finally:
        conn.close()

    domain_by_hash: dict[str, str] = {
        h: classify_domain_from_vector(vec) for h, vec in vectors.items()
    }

    # Initialize strict multi-provider judge (gemma-4-26b-a4b-it main judge; permanent disable on RPM/RPD hit)
    judge = AlternatingMultiProviderJudge(ORDERED_JUDGES)
    print(
        f"🧾 Using persona-free factual benchmark prompt | "
        f"Ordered Judges (main first, auto-disable on RPM/RPD): {', '.join(m for _, m in judge.judges)}"
    )

    # Patch in-memory models.json config for local model: remove mmproj/vision flags ONLY
    local_cfg = registry.get(args.local_model)
    removed_keys = {}
    for k in ("mmproj_filename", "visionmaxres", "visionmaxtokens"):
        if k in local_cfg:
            removed_keys[k] = local_cfg.pop(k)
    orig_jinjathink = local_cfg.get("jinjathink")
    if args.thinking:
        local_cfg["jinjathink"] = "true"
    print(
        f"🔧 Stripped vision flags in memory for {args.local_model}: {list(removed_keys.keys())} | "
        f"thinking={args.thinking} temp={args.temperature} top_p=0.95 top_k=64 max_tokens={max_tokens}"
    )

    port = registry.get_port(args.local_model)
    if port is None:
        raise RuntimeError(f"No port configured for {args.local_model} in models.json")
    we_started_kobold = not kobold_manager.is_port_in_use(port)
    if not kobold_manager.ensure_model_running(args.local_model):
        raise RuntimeError(f"Failed to start KoboldCpp for {args.local_model}")

    # Verify thinking emission on a 1-prompt probe before starting the 25-question loop
    thinking_probe_info: dict[str, Any] = {}
    if args.thinking:
        probe_ans, probe_think_chars, probe_emitted, probe_ms = call_local_kobold(
            args.local_model,
            [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": "What is 17 * 23? Show only the final number."},
            ],
            max_tokens=512,
            temperature=args.temperature,
            thinking=True,
        )
        thinking_probe_info = {
            "emitted_thinking": probe_emitted,
            "reasoning_chars": probe_think_chars,
            "stripped_answer": probe_ans,
            "probe_ms": round(probe_ms, 2),
        }
        print(
            f"🧠 Thinking probe: emitted_thinking={probe_emitted} | "
            f"reasoning_chars={probe_think_chars} | stripped_answer={probe_ans!r} ({probe_ms/1000:.2f}s)",
            flush=True,
        )

    chroma_root = os.path.join(args.bench_dir, "longmemeval_stage2_chroma")
    os.makedirs(chroma_root, exist_ok=True)

    # Pre-warm embedder/tokenizer once
    warmup_dir = os.path.join(chroma_root, "_warmup")
    shutil.rmtree(warmup_dir, ignore_errors=True)
    with contextlib.redirect_stdout(io.StringIO()):
        warm_mem = MemoryEngine(db_path=warmup_dir)
        warm_mem.count_tokens("warmup")
        if args.embed_backend == "onnx":
            embed_texts_onnx(["warmup query"], is_query=True)
    shutil.rmtree(warmup_dir, ignore_errors=True)

    gen_cache_path = os.path.join(args.bench_dir, "stage2_local_gen_cache.json")
    gen_cache = _load_gen_cache(gen_cache_path)
    backend_tag = f"_{args.embed_backend}" if args.embed_backend == "gguf" else ""
    think_suffix = f"_think_b{args.budget}" if args.thinking else (f"_b{args.budget}" if args.budget != 1500 else "")
    out_path = _SCRIPT_DIR / f"results_longmemeval_stage2_s{args.sample}{backend_tag}{think_suffix}{args.out_suffix}.json"

    per_question: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(sampled, start=1):
            qid = str(item["question_id"])
            cat = map_category(item)
            q_type = str(item.get("question_type", ""))
            is_abs = cat == "abstention"
            pairs = question_pairs[qid]
            q_ts = parse_lme_date(item["question_date"])
            answer_sessions = {str(s) for s in item.get("answer_session_ids", [])}

            q_chroma_dir = os.path.join(chroma_root, qid)
            shutil.rmtree(q_chroma_dir, ignore_errors=True)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    mem = MemoryEngine(db_path=q_chroma_dir)

                if mem.collection is None:
                    raise RuntimeError(f"ChromaDB collection failed to initialize at {q_chroma_dir}")

                for b in range(0, len(pairs), 500):
                    chunk = pairs[b : b + 500]
                    metadatas_batch: list[Metadata] = [
                        {
                            "type": "conversation_pair",
                            "epoch_timestamp": float(p["epoch_timestamp"]),
                            "thread_id": str(p["session_id"]),
                            "domain": domain_by_hash[p["text_hash"]],
                            "session_id": str(p["session_id"]),
                            "turn_id": str(p["turn_id"]),
                            "has_answer": bool(p["has_answer"]),
                        }
                        for p in chunk
                    ]
                    mem.collection.add(
                        ids=[str(p["turn_id"]) for p in chunk],
                        documents=[str(p["text"]) for p in chunk],
                        embeddings=[vectors[p["text_hash"]].tolist() for p in chunk],
                        metadatas=metadatas_batch,
                    )

                t_ret0 = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()):
                    packed_text, packed_tokens = mem.retrieve_packed_context(
                        item["question"],
                        db_conn=None,
                        token_budget=args.budget,
                        now_ts=q_ts,
                        pack_max_ai_tokens=args.max_ai_tokens,
                    )
                retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
            finally:
                shutil.rmtree(q_chroma_dir, ignore_errors=True)

            docs = mem.last_packed_docs
            retrieved_sessions = {
                str(d["meta"]["session_id"])
                for d in docs
                if d.get("meta", {}).get("session_id")
            }
            sess_hit_any = bool(retrieved_sessions & answer_sessions) if answer_sessions else None

            # Generate answer with local Gemma 4 (or reuse cached local output on retry)
            messages = build_benchmark_messages(packed_text, item["question"], str(item["question_date"]))
            prompt_hash = sha256_text(json.dumps(messages, sort_keys=True))
            gen_key = (
                f"{args.local_model}::{embed_tag}::b{args.budget}::"
                f"think{int(args.thinking)}::ai{args.max_ai_tokens}::{qid}"
            )
            cached_entry = gen_cache.get(gen_key)
            if (
                cached_entry is not None
                and cached_entry.get("prompt_hash") == prompt_hash
                and str(cached_entry.get("hypothesis", "")).strip()
            ):
                hypothesis = str(cached_entry["hypothesis"])
                think_chars = int(cached_entry.get("reasoning_chars", 0))
                emitted_think = bool(cached_entry.get("emitted_thinking", False))
                gen_ms = float(cached_entry.get("gen_ms", 0.0))
                gen_cached = True
            else:
                hypothesis, think_chars, emitted_think, gen_ms = call_local_kobold(
                    args.local_model,
                    messages,
                    max_tokens=max_tokens,
                    temperature=args.temperature,
                    thinking=args.thinking,
                )
                gen_cached = False
                gen_cache[gen_key] = {
                    "question_id": qid,
                    "prompt_hash": prompt_hash,
                    "hypothesis": hypothesis,
                    "emitted_thinking": emitted_think,
                    "reasoning_chars": think_chars,
                    "gen_ms": round(gen_ms, 2),
                }
                _save_gen_cache(gen_cache_path, gen_cache)

            # Judge with main judge gemma-4-26b-a4b-it + strict RPM/RPD permanent failover
            judge_prompt = build_judge_prompt(
                question_type=q_type,
                is_abstention=is_abs,
                question=item["question"],
                gold_answer=str(item.get("answer", "")),
                hypothesis=hypothesis,
            )
            is_correct, judge_model, judge_reason = judge.judge(judge_prompt)
            gen_cache[gen_key]["correct"] = is_correct
            gen_cache[gen_key]["judge_model"] = judge_model
            gen_cache[gen_key]["judge_reason"] = judge_reason
            _save_gen_cache(gen_cache_path, gen_cache)

            verdict_str = "PASS" if is_correct else "FAIL"
            think_tag = f" think={think_chars}c" if args.thinking else ""
            cache_tag = " [CACHED]" if gen_cached else ""
            print(
                f"[{idx:02d}/{len(sampled)}] {cat:<22} | {verdict_str} | "
                f"judge={judge_model:<21} | ret={retrieval_ms:5.0f}ms gen={gen_ms/1000:4.2f}s | "
                f"tok={packed_tokens:4d} docs={len(docs)}{think_tag}{cache_tag}",
                flush=True,
            )

            per_question.append(
                {
                    "question_id": qid,
                    "category": cat,
                    "question_type": q_type,
                    "question": item["question"],
                    "question_date": item["question_date"],
                    "gold_answer": str(item.get("answer", "")),
                    "hypothesis": hypothesis,
                    "emitted_thinking": emitted_think,
                    "reasoning_chars": think_chars,
                    "correct": is_correct,
                    "judge_model": judge_model,
                    "judge_reason": judge_reason,
                    "retrieval_ms": round(retrieval_ms, 2),
                    "gen_ms": round(gen_ms, 2),
                    "packed_tokens": packed_tokens,
                    "num_packed_docs": len(docs),
                    "session_hit_any": sess_hit_any,
                }
            )
    finally:
        # Restore in-memory config & shut down KoboldCpp cleanly if we started it
        local_cfg.update(removed_keys)
        if orig_jinjathink is not None:
            local_cfg["jinjathink"] = orig_jinjathink
        if we_started_kobold:
            kobold_manager.shutdown_model(args.local_model)
        if restore_hook is not None:
            restore_hook()

    # Aggregate results
    answerable = [r for r in per_question if r["category"] != "abstention"]
    abstentions = [r for r in per_question if r["category"] == "abstention"]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        return {
            "n": len(rows),
            "accuracy": float(statistics.mean(1.0 if r["correct"] else 0.0 for r in rows)),
            "correct_count": sum(1 for r in rows if r["correct"]),
            "mean_packed_tokens": float(statistics.mean(r["packed_tokens"] for r in rows)),
            "mean_packed_docs": float(statistics.mean(r["num_packed_docs"] for r in rows)),
            "p50_gen_ms": percentile([r["gen_ms"] for r in rows], 50.0),
            "p95_gen_ms": percentile([r["gen_ms"] for r in rows], 95.0),
        }

    overall_all = _agg(per_question)
    overall_answerable = _agg(answerable)
    by_category = {
        cat: _agg([r for r in per_question if r["category"] == cat])
        for cat in CATEGORIES
    }
    abstention_hallucination_rate = (
        1.0 - by_category["abstention"]["accuracy"] if by_category.get("abstention") else 0.0
    )

    total_wall_s = time.time() - t_wall_start
    report = {
        "benchmark": "LongMemEval_S_Stage2_E2E",
        "config": {
            "local_model": args.local_model,
            "mmproj_disabled": True,
            "thinking": args.thinking,
            "temperature": args.temperature,
            "top_p": 0.95,
            "top_k": 64,
            "max_tokens": max_tokens,
            "thinking_probe": thinking_probe_info,
            "judge_models": DEFAULT_JUDGE_MODELS,
            "disabled_judge_models": sorted(judge.disabled_models),
            "gen_cache_path": gen_cache_path,
            "sample": args.sample,
            "budget": args.budget,
            "seed": args.seed,
            "embed_backend": args.embed_backend,
            "embed_cache_tag": embed_tag,
            "max_embed_chars": MemoryEngine.MAX_EMBED_CHARS,
            "pack_max_ai_tokens": args.max_ai_tokens,
            "pack_max_per_session": PACK_MAX_PER_SESSION,
            "min_vector_cosine_sim": MIN_VECTOR_COSINE_SIM,
            "wall_time_sec": round(total_wall_s, 2),
        },
        "overall_all": overall_all,
        "overall_answerable": overall_answerable,
        "abstention_hallucination_rate": abstention_hallucination_rate,
        "by_category": by_category,
        "per_question": per_question,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 96)
    print(f"LongMemEval_S Stage 2 (End-to-End Gemma 4) — Sample={args.sample}, Budget={args.budget}")
    print("=" * 96)
    print(f"{'Category':<24} {'N':>3} {'Correct':>9} {'Accuracy':>9} {'Docs':>6} {'Tok':>6} {'p50Gen':>8} {'p95Gen':>8}")
    print("-" * 96)

    def _row(label: str, s: dict[str, Any]) -> str:
        return (
            f"{label:<24} {s['n']:>3} "
            f"{s['correct_count']:>4}/{s['n']:<4} "
            f"{s['accuracy']*100:>8.1f}% "
            f"{s['mean_packed_docs']:>6.1f} "
            f"{s['mean_packed_tokens']:>6.0f} "
            f"{s['p50_gen_ms']/1000:>7.2f}s "
            f"{s['p95_gen_ms']/1000:>7.2f}s"
        )

    print(_row(f"OVERALL (All {overall_all.get('n', 0)})", overall_all))
    print(_row(f"OVERALL (Answerable {overall_answerable.get('n', 0)})", overall_answerable))
    print("-" * 96)
    for cat in ANSWERABLE_CATEGORIES:
        print(_row(cat, by_category[cat]))
    print("-" * 96)
    abs_s = by_category["abstention"]
    print(
        f"{'abstention (correct)':<24} {abs_s['n']:>3} "
        f"{abs_s['correct_count']:>4}/{abs_s['n']:<4} "
        f"{abs_s['accuracy']*100:>8.1f}% "
        f"{abs_s['mean_packed_docs']:>6.1f} "
        f"{abs_s['mean_packed_tokens']:>6.0f} "
        f"{abs_s['p50_gen_ms']/1000:>7.2f}s "
        f"{abs_s['p95_gen_ms']/1000:>7.2f}s"
        f"  (Hallucination={abstention_hallucination_rate*100:.1f}%)"
    )
    print(f"\nSaved Stage 2 report to: {out_path}")
    print(f"Total wall time: {total_wall_s:.1f}s")


if __name__ == "__main__":
    main()
