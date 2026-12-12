# api.py — Headless FastAPI wrapper for Osia ContextEngine
# Part of Osia Build 2.0 (Phase 1.8 refactor)
#
# Near-identical to the original api.py.
# Only change: ContextEngine is now an orchestrator that internally
# delegates to DBManager and MemoryEngine. The import and public API
# surface are unchanged.

import os
import sys

# Add project root to sys.path so we can import 'tools' and other root modules
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# Force UTF-8 on Windows so emoji in print() calls
# don't crash under cp1252 console encoding.
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from context_engine import ContextEngine
from model_registry import registry

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
load_dotenv(Path(__file__).parent.parent / ".env")

# HuggingFace Auth & Cache Setup
current_dir = Path(__file__).parent.absolute()
hf_cache_dir = current_dir.parent / "hf_cache"
hf_cache_dir.mkdir(parents=True, exist_ok=True)

# Set cache location outside osia v0 directory
os.environ["HF_HOME"] = str(hf_cache_dir)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache_dir)
# Start online for first load, user will change to 1 later
os.environ["HF_HUB_OFFLINE"] = "0"
# Suppress advisory warnings since transformers is only used for tokenizers
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "0"

# Hugging Face tools will automatically pick up the HF_TOKEN environment variable.
# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

# --- Requests ---

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user message to send.")
    model_id: str = Field(
        default="auto",
        description="Model override or 'auto' for intelligent routing.",
    )
    thinking: bool = Field(
        default=False,
        description="Whether to enable overthinking mode.",
    )
    images: list[str] | None = Field(
        default=None,
        description="Optional list of base64 encoded images.",
    )


class CreateThreadRequest(BaseModel):
    name: str = Field(..., min_length=1, description="Display name for the new thread.")


class SwitchThreadRequest(BaseModel):
    thread_id: int = Field(..., description="ID of the thread to switch to.")


class RenameThreadRequest(BaseModel):
    name: str = Field(..., min_length=1, description="New display name for the thread.")


class LoadPersonaRequest(BaseModel):
    persona_name: str = Field(
        ...,
        min_length=1,
        description="Persona file stem (e.g. 'coder') or full filename ('coder.json').",
    )


class PinMessageRequest(BaseModel):
    message_id: int | None = Field(None, description="Message ID to pin, or null to unpin.")


class PinDocumentRequest(BaseModel):
    file_hash: str | None = Field(None, description="File hash or URL of document to pin, or null to unpin.")


# --- Responses ---

class ChatResponse(BaseModel):
    response: str
    thread_id: int | None
    latency: float | None = None
    thread_name: str | None = None


class CreateThreadResponse(BaseModel):
    thread_id: int | None
    name: str


class SwitchThreadResponse(BaseModel):
    previous_thread_id: int
    current_thread_id: int


class LoadPersonaResponse(BaseModel):
    success: bool
    persona_name: str
    active_persona: dict


class PersonaInfo(BaseModel):
    name: str
    label: str


class HealthResponse(BaseModel):
    status: str = "ok"
    active_thread_id: int
    active_persona: str
    scratchpad_preview: str
    session_length: int
    rolling_summary_preview: str
    active_local_models: list[str] = Field(default_factory=list)
    organizer_running: bool = False

class ModelEntry(BaseModel):
    id: str
    display_name: str
    provider: str
    supports_thinking: bool
    multimodal: bool = False
    max_context_tokens: int = 32768
    is_default: bool


# ---------------------------------------------------------------------------
# Singleton Engine + Lifespan
# ---------------------------------------------------------------------------

engine: ContextEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Boot the ContextEngine once on startup; tear down on shutdown.

    API keys are now resolved inside ContextEngine via ModelRegistry,
    so we just call ContextEngine() with no arguments.
    """
    global engine
    # Load persisted settings.json before ContextEngine / /api/v1/models so OSIA_MODELS_DIR
    # and OSIA_LOW_RAM are applied immediately on boot (not lazily when Settings is opened).
    try:
        from app_settings import app_settings as _boot_settings
        _boot_settings.get_all()
    except Exception as e:
        print(f"⚠️ Failed to preload app_settings on startup: {e}")
    engine = ContextEngine()
    
    # Pre-load the in-process GGUF embedding model & tokenizers in a background thread
    import threading
    def _preload_embedder():
        print("🧠 Preloading GGUF Embedder & tokenizers in background thread...")
        engine.state.memory.preload()

    def _preload_music_index():
        try:
            from tools.music_ops import ensure_library_indexed
            res = ensure_library_indexed()
            print(f"🎵 Music index ready: {res.get('indexed_tracks', 0)} tracks ({res.get('elapsed_ms', 0)} ms)")
        except Exception as e:
            print(f"⚠️ Music index preload skipped: {e}")

    threading.Thread(target=_preload_embedder, daemon=True).start()
    threading.Thread(target=_preload_music_index, daemon=True).start()
    
    yield
    # Graceful cleanup
    if engine and hasattr(engine, "db") and engine.db:
        engine.db.close()

    # Cancel any running Image Organizer and wait for its worker to tear down
    # the slim vision instance BEFORE killing model processes.
    try:
        from organizer_engine import organizer_state as _org_state
        if _org_state.is_running:
            print("🛑 [api.py] Cancelling Image Organizer on shutdown...")
            _org_state.cancel_event.set()
        _task = globals().get("_organizer_scan_task")
        if _task is not None and not _task.done():
            await asyncio.wait_for(_task, timeout=45)
    except Exception as e:
        print(f"⚠️ Error shutting down Image Organizer: {e}")

    # Kill any background KoboldCpp models we spun up
    try:
        import kobold_manager
        kobold_manager.shutdown_all()
    except Exception as e:
        print(f"⚠️ Error shutting down Kobold models: {e}")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Osia API",
    version="2.0.0",
    description="Headless REST interface for the Osia ContextEngine (Refactored).",
    lifespan=lifespan,
)

# Disable FastAPI >=0.165 native OpenTelemetry wrapper when present (ChromaDB registers
# a global OTEL tracer provider that triggers a get_logger() signature mismatch with
# opentelemetry-api 1.46).
_native_telemetry = getattr(app, "_native_telemetry", None)
if _native_telemetry is not None and isinstance(getattr(_native_telemetry, "config", None), dict):
    _native_telemetry.config["tracing"] = False
    _native_telemetry.config["metrics"] = False
    _native_telemetry.config["logs"] = False

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def verify_token_middleware(request: Request, call_next):
    # Allow CORS preflight requests
    if request.method == "OPTIONS":
        return await call_next(request)

    shared_token = os.environ.get("OSIA_SHARED_TOKEN")
    if shared_token:
        client_host = request.client.host if request.client else ""
        is_loopback = client_host in ("127.0.0.1", "localhost", "::1", "testclient")
        if not is_loopback:
            token = request.headers.get("x-osia-token") or request.headers.get("X-OSIA-Token")
            if token != shared_token:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: Invalid or missing X-OSIA-Token header"},
                )
    return await call_next(request)

from fastapi.staticfiles import StaticFiles
from tools.api import router as tools_router
app.include_router(tools_router)

attachments_dir = Path(__file__).parent.parent / "database" / "attachments"
attachments_dir.mkdir(parents=True, exist_ok=True)
app.mount("/attachments", StaticFiles(directory=str(attachments_dir)), name="attachments")


def _require_engine() -> ContextEngine:
    """Guard that raises 503 if the engine failed to initialize."""
    if engine is None:
        raise HTTPException(status_code=503, detail="ContextEngine is not initialized.")
    return engine


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


# ── Chat (heavy path — uses threadpool) ──────────────────────────────────────

import base64
import uuid
import io
from PIL import Image
import sqlite3

# Removed synchronous process_and_save_images, handled in separate upload endpoint now

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Send a message and receive the AI response.

    This is the only endpoint that performs synchronous network + vector
    computation, so it is explicitly dispatched to a worker thread via
    ``run_in_threadpool`` to keep the ASGI event loop responsive.
    """
    from organizer_engine import organizer_state
    if organizer_state.is_running:
        raise HTTPException(status_code=409, detail="Image organizer scan in progress")
    eng = _require_engine()
    
    response_text, stats = await run_in_threadpool(
        eng.chat, req.message, req.model_id, req.thinking, req.images
    )
    latency: float | None = None
    thread_name: str | None = None
    if isinstance(stats, dict):
        raw_lat = stats.get("latency")
        if isinstance(raw_lat, (int, float)):
            latency = float(raw_lat)
        raw_name = stats.get("thread_name")
        if isinstance(raw_name, str):
            thread_name = raw_name

    return ChatResponse(
        response=response_text or "",
        thread_id=eng.current_thread_id,
        latency=latency,
        thread_name=thread_name,
    )



import asyncio
import json
from fastapi.responses import StreamingResponse

# Serialise all streaming requests so concurrent calls from the client
# (e.g. user sends a second message while the first is still generating)
# never touch the singleton ContextEngine simultaneously.
# ContextEngine has mutable shared state (active_session, scratchpad, …)
# and is NOT thread-safe — concurrent access causes state corruption.
_chat_lock = asyncio.Lock()
_active_stream_task: asyncio.Task | None = None


@app.post("/api/v1/chat/cancel")
async def cancel_chat():
    """Immediately cancel active generation, running tools, and pending confirmations."""
    global _active_stream_task
    from tools.tool_cancel import request_cancel
    from tools.safety_gate import cancel_all_pending

    request_cancel()
    cancel_all_pending()

    task = _active_stream_task
    if task is not None and not task.done():
        task.cancel()
    try:
        import llama_server_manager
        tid = engine.current_thread_id if engine is not None else None
        llama_server_manager.restore_slot_after_cancel(thread_id=tid)
    except Exception:
        pass
    print("🛑 [api.py] Active generation & tools cancelled by user.")
    return {"status": "cancelled"}


@app.post("/api/v1/chat/stream")
async def chat_stream(req: ChatRequest):
    """Stream the AI response using Server-Sent Events (SSE).

    chat_stream() is now a native async generator (uses httpx for Ollama,
    asyncio.to_thread for Gemini/Groq), so we iterate it directly — no
    iterate_in_threadpool needed. This prevents the deadlock where a
    sync worker held the lock forever when the client disconnected.
    """
    from organizer_engine import organizer_state
    if organizer_state.is_running:
        raise HTTPException(status_code=409, detail="Image organizer scan in progress")
    eng = _require_engine()

    async def event_generator():
        global _active_stream_task
        import time
        from tools.tool_cancel import reset_cancel, request_cancel
        from tools.safety_gate import cancel_all_pending

        t_api_start = time.perf_counter()
        try:
            # Persona-gated Image Organizer handoff: ONLY triggers when the user
            # has explicitly selected the "Image Organizer" persona. Normal
            # personas are never intercepted by prompt heuristics.
            from organizer_engine import is_organizer_persona, parse_organizer_request
            if is_organizer_persona(getattr(eng, "current_persona", None)):
                parsed = parse_organizer_request(req.message, require_intent=False)
                if parsed.get("matched"):
                    yield f"data: {json.dumps({'type': 'chunk', 'content': parsed['reply']})}\n\n"
                    yield f"data: {json.dumps({'type': 'organizer_handoff', 'config': parsed['config']})}\n\n"
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    return

            async with _chat_lock:
                reset_cancel()
                cur_task = asyncio.current_task()
                _active_stream_task = cur_task
                try:
                    import llama_server_manager
                    llama_server_manager.begin_generation_turn()
                except Exception:
                    pass
                try:
                    print(f"⏱️ [api.py] Acquired _chat_lock at: {time.perf_counter() - t_api_start:.3f}s")
                    from hardware_monitor import hardware_monitor
                    t_turn_start = time.perf_counter()
                    ttft_recorded = False
                    async for chunk in eng.chat_stream(req.message, req.model_id, req.thinking, req.images):
                        if not ttft_recorded and isinstance(chunk, dict) and chunk.get("type") == "chunk" and chunk.get("content"):
                            hardware_monitor.record_ttft((time.perf_counter() - t_turn_start) * 1000.0)
                            ttft_recorded = True
                        yield f"data: {json.dumps(chunk)}\n\n"
                finally:
                    try:
                        import llama_server_manager
                        llama_server_manager.end_generation_turn()
                    except Exception:
                        pass
                    setattr(eng.state, "_local_turn_in_flight", None)
                    if _active_stream_task is cur_task:
                        _active_stream_task = None
        except asyncio.CancelledError:
            request_cancel()
            cancel_all_pending()
            try:
                import llama_server_manager
                llama_server_manager.restore_slot_after_cancel(thread_id=eng.current_thread_id)
            except Exception:
                pass
            print("⚠️ Client stream dropped / cancelled (Caught in API). Aborted active tools & released _chat_lock.")
            raise

    from fastapi.responses import StreamingResponse
    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── Attachment Validation ────────────────────────────────────────────────────

class ValidateAttachmentRequest(BaseModel):
    model_id: str = Field(..., description="Model ID to validate against.")
    attachment_token_count: int = Field(..., ge=0, description="Estimated token count of attachments.")
    user_prompt_tokens: int = Field(default=100, ge=0, description="Estimated token count of user prompt.")

@app.post("/api/v1/attachments/validate")
def validate_attachment(req: ValidateAttachmentRequest):
    """Validate whether attachments fit the selected model's context window.
    
    Frontend calls this before sending a message with large attachments
    to prevent context window overflow errors.
    """
    from context_trimmer import context_trimmer
    ok, warning = context_trimmer.validate_request(
        req.model_id, req.user_prompt_tokens, req.attachment_token_count
    )
    return {"ok": ok, "warning": warning}

from fastapi import UploadFile, File, Form
import json
@app.post("/api/v1/attachments/upload")
async def upload_attachment(file: UploadFile = File(...), thread_id: int = Form(...)):
    import base64
    import io
    import uuid
    import sqlite3
    from PIL import Image
    try:
        content = await file.read()
        img = Image.open(io.BytesIO(content))
        if img.mode in ("RGBA", "P"): 
            img = img.convert("RGB")
        img.thumbnail((1024, 1024))
        
        db_path = Path(__file__).parent.parent / "database" / "osia_ledger.db"
        attachments_dir = Path(__file__).parent.parent / "database" / "attachments"
        attachments_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"img_{uuid.uuid4().hex[:8]}.jpg"
        filepath = attachments_dir / filename
        img.save(filepath, format="JPEG", quality=85)
        
        # Also return base64 for frontend use or backend use later
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        
        server_url = f"/attachments/{filename}"
        
        conn = sqlite3.connect(db_path)
        conn.execute(
            "INSERT INTO documents (category, location, summary, context_prompt, linked_domain) VALUES (?, ?, ?, ?, ?)",
            ("image", str(filepath), "User uploaded image", f"Attached to thread {thread_id}", None)
        )
        conn.commit()
        conn.close()
        
        return {"url": server_url, "base64": b64_str, "approx_tokens": 560, "extension": "jpg"}
    except Exception as e:
        print(f"Failed to process image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/attachments/upload_file")
async def upload_file_attachment(
    file: UploadFile = File(...), 
    thread_id: int = Form(...),
    privacy_mode: bool = Form(True)
):
    import io
    import uuid
    import sqlite3
    from document_engine import document_engine
    
    try:
        content_bytes = await file.read()
        filename_str = file.filename or "file"
        ext = filename_str.split('.')[-1].lower() if '.' in filename_str else ""
        
        # Check allowed extensions
        config_path = Path(__file__).parent.parent / "config" / "extensions.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                allowed_extensions = json.load(f).get("allowed_extensions", [])
            if ext not in allowed_extensions:
                raise HTTPException(status_code=400, detail=f"File extension '.{ext}' is not allowed.")
                
        # 1. Compute SHA-256 hash for content-based deduplication
        file_hash = document_engine.compute_sha256(content_bytes)
        
        eng = _require_engine()
        cached_doc = eng.state.db.get_document_by_hash(file_hash)
        
        if cached_doc and cached_doc.get("location"):
            cached_path = Path(cached_doc["location"])
            if cached_path.exists():
                print(f"⚡ [Deduplication] Cache HIT for {filename_str} (hash: {file_hash[:10]}). Reusing {cached_path.name}")
                server_url = f"/attachments/documents/{cached_path.name}"
                cached_tokens = cached_doc.get("approx_tokens", 500) or 500
                if cached_tokens <= 2500:
                    doc_tier = "small"
                elif cached_tokens > 16000:
                    doc_tier = "large"
                else:
                    doc_tier = "medium"

                is_indexed = bool(cached_doc.get("is_indexed"))
                doc_map = cached_doc.get("doc_map")

                # If doc_tier in ("medium", "large") and not cached_doc.get("is_indexed"):
                # Index it using the cached markdown file on disk!
                if doc_tier in ("medium", "large") and not is_indexed:
                    try:
                        with open(cached_path, "r", encoding="utf-8") as f:
                            cached_md = f.read()
                        index_res = document_engine.index_document(file_hash, cached_md, filename_str)
                        is_indexed = True
                        doc_map = index_res.get("doc_map")
                    except Exception as e:
                        print(f"⚠️ Failed to index cached document on upload: {e}")

                return {
                    "url": server_url,
                    "approx_tokens": cached_tokens,
                    "filename": file.filename,
                    "extension": ext,
                    "cached": True,
                    "parser_tier": cached_doc.get("parser_tier", "cached"),
                    "file_hash": file_hash,
                    "doc_tier": doc_tier,
                    "is_indexed": is_indexed,
                    "doc_map": doc_map
                }
        
        # 2. Cache MISS: Run multi-tier conversion pipeline
        doc_result = document_engine.process_document(
            content_bytes=content_bytes,
            filename=filename_str,
            ext=ext,
            privacy_mode=privacy_mode
        )
        
        # 3. Auto-unpin pinned doc if doc_result.approx_tokens > 5000
        if doc_result.approx_tokens > 5000:
            eng.state.db.set_pinned_document(thread_id, None)

        # Determine doc_tier
        if doc_result.approx_tokens <= 2500:
            doc_tier = "small"
            is_indexed = False
            doc_map = None
        elif doc_result.approx_tokens > 16000:
            doc_tier = "large"
            index_res = document_engine.index_document(file_hash, doc_result.markdown, filename_str)
            is_indexed = True
            doc_map = index_res.get("doc_map")
        else:
            doc_tier = "medium"
            index_res = document_engine.index_document(file_hash, doc_result.markdown, filename_str)
            is_indexed = True
            doc_map = index_res.get("doc_map")
            
        # 4. Save converted markdown to disk
        attachments_dir = Path(__file__).parent.parent / "database" / "attachments" / "documents"
        attachments_dir.mkdir(parents=True, exist_ok=True)
        
        clean_name = "".join(c for c in filename_str if c.isalnum() or c in "._- ")
        saved_filename = f"doc_{file_hash[:8]}_{clean_name}.md"
        filepath = attachments_dir / saved_filename
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(doc_result.markdown)
            
        server_url = f"/attachments/documents/{saved_filename}"
        
        # 5. Register in SQLite documents table
        eng.state.db.save_document(
            category="document",
            location=str(filepath),
            summary=doc_result.summary,
            context_prompt=f"Attached to thread {thread_id}",
            linked_domain=None,
            file_hash=file_hash,
            approx_tokens=doc_result.approx_tokens,
            excerpt=doc_result.excerpt,
            parser_tier=doc_result.parser_tier,
            original_filename=filename_str,
            is_indexed=1 if is_indexed else 0,
            doc_map=doc_map
        )
        
        return {
            "url": server_url,
            "approx_tokens": doc_result.approx_tokens,
            "filename": file.filename,
            "extension": ext,
            "cached": False,
            "parser_tier": doc_result.parser_tier,
            "file_hash": file_hash,
            "doc_tier": doc_tier,
            "is_indexed": is_indexed,
            "doc_map": doc_map
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Failed to process file: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Threads ──────────────────────────────────────────────────────────────────

@app.post("/api/v1/preload")
def preload_models():
    """Endpoint for the UI to proactively trigger heavy model loading (idempotent)."""
    eng = _require_engine()
    started = eng.state.memory.preload()
    return {"status": "preloading_started" if started else "already_preloaded"}

@app.get("/api/v1/threads")
def list_threads():
    """Return all threads ordered by most recent activity."""
    eng = _require_engine()
    rows = eng.get_threads()  # [(id, name, created_at, uuid, last_active_at), ...]
    return [
        {
            "id": row[0],
            "name": row[1],
            "created_at": row[2],
            "uuid": row[3] if len(row) > 3 else None,
            "last_active_at": row[4] if len(row) > 4 else row[2],
        }
        for row in rows
    ]


@app.get("/api/v1/threads/search")
def search_threads(
    q: str = Query(..., min_length=1),
    recent_limit: int = Query(10, ge=1, le=50),
):
    """Search threads by title and recent message content."""
    eng = _require_engine()
    return eng.state.db.search_threads(q, recent_limit=recent_limit)


@app.post("/api/v1/threads/create", response_model=CreateThreadResponse)
def create_thread(req: CreateThreadRequest):
    """Create a new conversation thread."""
    eng = _require_engine()
    new_id = eng.create_thread(req.name)
    if new_id is None:
        raise HTTPException(status_code=500, detail="Failed to create thread.")
    return CreateThreadResponse(thread_id=new_id, name=req.name)


@app.post("/api/v1/threads/switch", response_model=SwitchThreadResponse)
def switch_thread(req: SwitchThreadRequest):
    """Freeze the current thread context and thaw the target thread."""
    eng = _require_engine()
    previous = eng.current_thread_id
    eng.switch_thread(req.thread_id)
    return SwitchThreadResponse(
        previous_thread_id=previous,
        current_thread_id=eng.current_thread_id,
    )


@app.post("/api/v1/threads/{thread_id}/rename")
def rename_thread(thread_id: int, req: RenameThreadRequest):
    """Rename an existing thread."""
    eng = _require_engine()
    success = eng.rename_thread(thread_id, req.name)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to rename thread.")
    return {"thread_id": thread_id, "name": req.name}


@app.delete("/api/v1/threads/{thread_id}")
def delete_thread(thread_id: int):
    """Delete a thread and all its chat history."""
    eng = _require_engine()
    success = eng.delete_thread(thread_id)
    if not success:
        raise HTTPException(status_code=400, detail="Cannot delete thread (it may be active or not found).")
    return {"deleted": True, "thread_id": thread_id}


@app.get("/api/v1/threads/{thread_id}/pins")
def get_thread_pins(thread_id: int):
    """Fetch current pinned message ID and pinned document hash for a thread."""
    eng = _require_engine()
    pins = eng.state.db.get_thread_pins(thread_id)
    return {
        "thread_id": thread_id,
        "pinned_doc_hash": pins.get("pinned_doc_hash"),
        "pinned_message_id": pins.get("pinned_message_id"),
    }


@app.post("/api/v1/threads/{thread_id}/pin_message")
def pin_message(thread_id: int, req: PinMessageRequest):
    """Pin or unpin a specific message to context memory (Max 5,000 tokens)."""
    eng = _require_engine()
    if req.message_id is None:
        eng.state.db.set_pinned_message(thread_id, None)
        return {"thread_id": thread_id, "pinned_message_id": None, "status": "unpinned"}

    msg = eng.state.db.get_message_by_id(req.message_id)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found.")

    token_count = eng.state.memory.count_tokens(msg.get("content", ""))
    if token_count > 5000:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot pin message: size exceeds 5,000 tokens limit ({token_count} tokens)."
        )

    eng.state.db.set_pinned_message(thread_id, req.message_id)
    return {"thread_id": thread_id, "pinned_message_id": req.message_id, "status": "pinned"}


@app.post("/api/v1/threads/{thread_id}/pin_document")
def pin_document(thread_id: int, req: PinDocumentRequest):
    """Pin or unpin a document to context memory (Max 5,000 tokens)."""
    eng = _require_engine()
    if not req.file_hash:
        eng.state.db.set_pinned_document(thread_id, None)
        return {"thread_id": thread_id, "pinned_doc_hash": None, "status": "unpinned"}

    # Look up by hash or location
    doc = eng.state.db.get_document_by_hash(req.file_hash)
    if not doc:
        doc = eng.state.db.get_document_by_location(req.file_hash)

    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    token_count = doc.get("approx_tokens") or 0
    if token_count == 0 and doc.get("location"):
        from pathlib import Path
        p = Path(doc["location"])
        if p.exists():
            token_count = eng.state.memory.count_tokens(p.read_text(encoding="utf-8"))

    if token_count > 5000:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot pin document: size exceeds 5,000 tokens limit ({token_count} tokens)."
        )

    target_hash = doc.get("file_hash") or req.file_hash
    eng.state.db.set_pinned_document(thread_id, target_hash)
    return {"thread_id": thread_id, "pinned_doc_hash": target_hash, "status": "pinned"}


# ── Sync Endpoints (Phone <-> PC) ──────────────────────────────────────────

class SyncPushRequest(BaseModel):
    threads: list[dict] = Field(default_factory=list)
    messages: list[dict] = Field(default_factory=list)
    documents: list[dict] = Field(default_factory=list)
    device_timestamp: str = Field(default="")

@app.get("/api/v1/sync/pull")
def sync_pull(since_timestamp: str | None = Query(None, description="Fetch records updated since this ISO timestamp.")):
    """Pull unsynced threads, chat history turns, and document records to the phone."""
    eng = _require_engine()
    db = eng.state.db if hasattr(eng, "state") and hasattr(eng.state, "db") else getattr(eng, "db", None)
    if not db:
        raise HTTPException(status_code=500, detail="Database manager not initialized.")
    payload = db.get_sync_payload(since_timestamp=since_timestamp)
    return payload

@app.post("/api/v1/sync/push")
async def sync_push(req: SyncPushRequest):
    """Push unsynced records from the phone to PC, triggering background embedding."""
    eng = _require_engine()
    db = eng.state.db if hasattr(eng, "state") and hasattr(eng.state, "db") else getattr(eng, "db", None)
    memory = eng.state.memory if hasattr(eng, "state") and hasattr(eng.state, "memory") else None
    if not db:
        raise HTTPException(status_code=500, detail="Database manager not initialized.")
    payload = req.model_dump()
    applied = await run_in_threadpool(db.apply_sync_payload, payload, memory_engine=memory)
    return {"status": "ok", "applied": applied}


# ── History ──────────────────────────────────────────────────────────────────

@app.get("/api/v1/history")
def get_history(
    thread_id: int = Query(..., description="Thread ID to fetch history for."),
    limit: int = Query(50, ge=1, le=500, description="Max messages to return."),
):
    """Return raw conversation history for a specific thread."""
    eng = _require_engine()
    history = eng.load_history(limit=limit, thread_id=thread_id)
    return {"thread_id": thread_id, "limit": limit, "messages": history}


# ── Personas ─────────────────────────────────────────────────────────────────

@app.get("/api/v1/personas", response_model=list[PersonaInfo])
def list_personas():
    """Scan the ``personas/`` directory and return available persona files."""
    personas_path = Path(__file__).parent.parent / "personas"
    if not personas_path.exists():
        return [PersonaInfo(name="default", label="Default")]

    json_files = sorted(personas_path.glob("*.json"))
    if not json_files:
        return [PersonaInfo(name="default", label="Default")]

    return [
        PersonaInfo(
            name=f.stem,
            label=f.stem.replace("_", " ").title(),
        )
        for f in json_files
    ]


@app.post("/api/v1/personas/load", response_model=LoadPersonaResponse)
def load_persona(req: LoadPersonaRequest):
    """Switch the engine's active persona JSON file."""
    eng = _require_engine()
    success = eng.load_persona(req.persona_name)
    return LoadPersonaResponse(
        success=success,
        persona_name=req.persona_name,
        active_persona=eng.current_persona,
    )


# ── Models ──────────────────────────────────────────────────────────────────

@app.get("/api/v1/models", response_model=list[ModelEntry])
def list_models():
    """Return all available models from models.json.

    The default chat model is always first in the list.
    Frontend dropdowns should call this on startup instead of using
    any hardcoded model lists.
    """
    return registry.for_api()


@app.post("/api/v1/models/reload")
def reload_models():
    """Hot-reload models.json without restarting the server.

    Useful during development when you add/rename models frequently.
    """
    registry.reload()
    return {"reloaded": True, "model_count": len(registry.all_models())}


@app.post("/api/v1/models/{model_id}/stop")
def stop_model(model_id: str):
    """Gracefully kills the KoboldCpp instance for the specified model."""
    import kobold_manager
    success = kobold_manager.shutdown_model(model_id)
    return {"success": success, "model_id": model_id}


# ── Image Organizer (local vision dry-run rename/sort) ──────────────────────

class OrganizerStartRequest(BaseModel):
    folder_path: str
    recursive: bool = True
    mode: str = "rename"  # rename | sort_fixed | sort_auto
    pinned_prompt: str = ""
    allowed_folders: list[str] = Field(default_factory=list)
    exif_prefix: bool = True
    eco_cooldown_ms: int = 0  # 0 | 500 | 1500
    resume: bool = False


class OrganizerApplyItem(BaseModel):
    id: str
    proposed_rel_path: str


class OrganizerApplyRequest(BaseModel):
    folder_path: str
    items: list[OrganizerApplyItem] = Field(default_factory=list)


class OrganizerUndoRequest(BaseModel):
    folder_path: str


_organizer_scan_task: asyncio.Task | None = None


@app.post("/api/v1/organizer/start")
async def organizer_start(req: OrganizerStartRequest):
    """Validate the folder, discover images, resume-index the manifest, and
    launch the background vision worker (dry-run only — nothing is renamed)."""
    from organizer_engine import prepare_scan, run_scan_job, organizer_state
    global _organizer_scan_task
    if organizer_state.is_running:
        raise HTTPException(status_code=409, detail="A scan is already in progress.")
    if _chat_lock.locked():
        raise HTTPException(status_code=409, detail="Chat generation in progress — try again when idle.")
    try:
        result = await run_in_threadpool(
            prepare_scan,
            req.folder_path,
            req.recursive,
            req.mode,
            req.pinned_prompt,
            req.allowed_folders,
            req.exif_prefix,
            req.eco_cooldown_ms,
            req.resume,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _organizer_scan_task = asyncio.create_task(run_scan_job())
    return {"status": "started", **result}


@app.get("/api/v1/organizer/stream")
@app.get("/api/v1/organizer/events")
async def organizer_events(request: Request):
    """SSE fan-out of organizer progress events (status / progress / item_result / done / error)."""
    from organizer_engine import organizer_state

    async def event_generator():
        q = organizer_state.subscribe()
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"  # keep-alive comment
                    continue
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if ev.get("type") in ("done", "error") and q.empty():
                    break
        finally:
            organizer_state.unsubscribe(q)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/v1/organizer/cancel")
async def organizer_cancel():
    """Signal the running scan to stop at the next image boundary."""
    from organizer_engine import organizer_state
    if not organizer_state.is_running:
        return {"status": "not_running"}
    organizer_state.cancel_event.set()
    return {"status": "cancelling"}


@app.post("/api/v1/organizer/apply")
async def organizer_apply(req: OrganizerApplyRequest):
    """Execute the reviewed dry-run plan: sanitize, collision-resolve, move
    images + sidecars, write the undo journal."""
    from organizer_engine import apply_changes, load_manifest_records, organizer_state
    if organizer_state.is_running:
        raise HTTPException(status_code=409, detail="Scan in progress — apply after the scan completes.")
    root = Path(req.folder_path).expanduser().resolve()
    if not root.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder not found: {root}")
    records = await run_in_threadpool(load_manifest_records, root)
    return await run_in_threadpool(
        apply_changes,
        root,
        [item.model_dump() for item in req.items],
        records,
        organizer_state.mode,
        organizer_state.config.get("allowed_folders") or [],
        bool(organizer_state.config.get("exif_prefix")),
    )


@app.post("/api/v1/organizer/undo")
async def organizer_undo(req: OrganizerUndoRequest):
    """Reverse the last applied transaction recorded in .osia_organize_undo.json."""
    from organizer_engine import undo_last
    root = Path(req.folder_path).expanduser().resolve()
    if not root.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder not found: {root}")
    return await run_in_threadpool(undo_last, root)


# ── Health ───────────────────────────────────────────────────────────────────

@app.get("/api/v1/health", response_model=HealthResponse)
def health():
    """System state overview for debugging and dashboards."""
    eng = _require_engine()
    persona_name = eng.current_persona.get("name", "Unknown")
    scratchpad_preview = (eng.scratchpad or "")[:200]
    summary_preview = (eng.rolling_summary or "")[:200]
    
    import kobold_manager
    import llama_server_manager
    active_models = []
    for model_id in registry.all_models():
        if registry.provider_for(model_id) in ("llama_server", "koboldcpp"):
            if llama_server_manager.is_model_stopping(model_id):
                continue
            port = registry.get_port(model_id)
            if port and kobold_manager.is_port_in_use(port):
                active_models.append(model_id)
                
    from organizer_engine import organizer_state

    return HealthResponse(
        active_thread_id=eng.current_thread_id,
        active_persona=persona_name,
        scratchpad_preview=scratchpad_preview,
        session_length=len(eng.active_session),
        rolling_summary_preview=summary_preview,
        active_local_models=active_models,
        organizer_running=organizer_state.is_running,
    )


# ── System Hardware Metrics ──────────────────────────────────────────────────

@app.get("/api/v1/system/metrics")
def system_metrics():
    """Live CPU, RAM, GPU (util, VRAM, hotspot temp), and rolling mean TTFT."""
    from hardware_monitor import hardware_monitor
    return hardware_monitor.snapshot()


@app.get("/api/v1/system/capabilities")
def system_capabilities():
    """Return OS, CPU, RAM, GPU, and KoboldCpp capability metadata for installers/onboarding."""
    import kobold_manager
    return kobold_manager.detect_system_capabilities()


# ── Settings & Encrypted Secrets Vault ───────────────────────────────────────

class SecretUpdateRequest(BaseModel):
    value: str


def _reload_engine_clients() -> None:
    if engine is not None and hasattr(engine, "transport"):
        try:
            engine.transport.reload_clients()
        except Exception as e:
            print(f"⚠️ Failed to hot-reload LLM clients: {e}")


def _local_models_disk_status() -> list[dict]:
    import llama_server_manager
    import qwen4_profile
    models_dir = llama_server_manager.resolve_models_dir()
    items: list[dict] = []
    for model_id, cfg in registry.all_models().items():
        if cfg.get("provider") not in ("llama_server", "koboldcpp"):
            continue
        gguf = cfg.get("gguf_filename")
        if not gguf:
            continue
        gguf_path = models_dir / gguf
        exists = gguf_path.exists()
        total_bytes = qwen4_profile.total_model_size_bytes(gguf_path) if exists else 0
        size_gb = round(total_bytes / (1024 ** 3), 2) if exists else 0.0
        items.append({
            "id": model_id,
            "display_name": cfg.get("display_name", model_id),
            "filename": gguf,
            "installed": exists,
            "size_gb": size_gb,
        })
    return items


@app.get("/api/v1/settings")
def get_settings():
    """Return non-secret app settings, hardware capabilities, local GGUF status, slot cache stats, and user profile."""
    import kobold_manager
    import llama_server_manager
    from app_settings import app_settings

    return {
        "settings": app_settings.get_all(),
        "capabilities": kobold_manager.detect_system_capabilities(),
        "local_models": _local_models_disk_status(),
        "slot_cache": llama_server_manager.get_slot_cache_stats(),
        "user_profile": app_settings.get_user_profile(),
    }


@app.patch("/api/v1/settings")
def patch_settings(patch: dict):
    """Persist non-secret app settings and apply live runtime updates."""
    import llama_server_manager
    from app_settings import app_settings
    try:
        updated = app_settings.update(patch)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Apply live reranker idle timeout if updated
    if "reranker_idle_unload_s" in patch:
        try:
            import onnx_reranker
            onnx_reranker.RERANK_IDLE_UNLOAD_SECONDS = float(updated["reranker_idle_unload_s"])
        except Exception:
            pass

    # Immediately enforce new SSD slot cache limit if lowered
    if "slot_cache_max_gb" in patch:
        try:
            llama_server_manager._enforce_slot_cache_lru()
        except Exception:
            pass

    return {"settings": updated, "slot_cache": llama_server_manager.get_slot_cache_stats()}


@app.delete("/api/v1/settings/slot-cache")
def clear_slot_cache():
    """Delete all saved llama-server SSD KV/DeltaNet slot files."""
    import llama_server_manager
    return {"slot_cache": llama_server_manager.clear_all_slots()}


@app.put("/api/v1/settings/profile")
def update_user_profile(profile: dict):
    """Update user_profile.json and refresh active engine profile in memory."""
    from app_settings import app_settings
    saved = app_settings.update_user_profile(profile)
    if engine is not None and hasattr(engine, "db"):
        engine.db.user_profile = engine.db._load_profile()
    return {"user_profile": saved}


@app.get("/api/v1/settings/secrets")
def list_secrets():
    """Return masked status for all API keys (never raw secret values)."""
    from secrets_vault import vault
    return vault.list_status()


@app.put("/api/v1/settings/secrets/{key_id}")
def put_secret(key_id: str, req: SecretUpdateRequest):
    """Encrypt and store a single API key in the OS-protected vault, then hot-reload clients."""
    from secrets_vault import vault
    try:
        status = vault.set_secret(key_id, req.value)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _reload_engine_clients()
    return status


@app.delete("/api/v1/settings/secrets/{key_id}")
def delete_secret(key_id: str):
    """Remove a single API key from the vault and hot-reload clients."""
    from secrets_vault import vault
    try:
        removed = vault.delete_secret(key_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _reload_engine_clients()
    return {"key_id": key_id, "removed": removed}


@app.delete("/api/v1/settings/secrets")
def clear_all_secrets():
    """Remove all stored API keys from the encrypted vault."""
    from secrets_vault import vault
    vault.clear_all()
    _reload_engine_clients()
    return {"cleared": True}


@app.post("/api/v1/settings/secrets/{key_id}/test")
def test_secret(key_id: str):
    """Run a lightweight live connectivity check for a stored API key."""
    import time
    import requests
    from secrets_vault import vault, ALLOWED_SECRET_KEYS

    if key_id not in ALLOWED_SECRET_KEYS:
        raise HTTPException(status_code=400, detail=f"Unsupported key_id: {key_id}")

    key_val = vault.get_secret(key_id)
    if not key_val:
        return {"ok": False, "latency_ms": 0, "message": "Key not configured"}

    t0 = time.perf_counter()
    try:
        if key_id == "GEMINI_API_KEY":
            resp = requests.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": key_val, "pageSize": 1},
                timeout=8,
            )
            ok = resp.status_code == 200
            msg = "Connected" if ok else f"HTTP {resp.status_code}"
        elif key_id == "GROQ_API_KEY":
            resp = requests.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {key_val}"},
                timeout=8,
            )
            ok = resp.status_code == 200
            msg = "Connected" if ok else f"HTTP {resp.status_code}"
        elif key_id == "NVIDIA_API_KEY":
            resp = requests.get(
                "https://integrate.api.nvidia.com/v1/models",
                headers={"Authorization": f"Bearer {key_val}"},
                timeout=8,
            )
            ok = resp.status_code == 200
            msg = "Connected" if ok else f"HTTP {resp.status_code}"
        elif key_id == "TAVILY_API_KEY":
            resp = requests.post(
                "https://api.tavily.com/search",
                json={"api_key": key_val, "query": "ping", "max_results": 1},
                timeout=8,
            )
            ok = resp.status_code == 200
            msg = "Connected" if ok else f"HTTP {resp.status_code}"
        elif key_id == "LLAMA_CLOUD_API_KEY":
            resp = requests.get(
                "https://api.cloud.llamaindex.ai/api/v1/projects",
                headers={"Authorization": f"Bearer {key_val}"},
                timeout=8,
            )
            ok = resp.status_code == 200
            msg = "Connected" if ok else f"HTTP {resp.status_code}"
        elif key_id == "HF_TOKEN":
            resp = requests.get(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": f"Bearer {key_val}"},
                timeout=8,
            )
            ok = resp.status_code == 200
            if ok:
                user = resp.json().get("name") or "authenticated"
                msg = f"Signed in as {user}"
            else:
                msg = f"HTTP {resp.status_code}"
        else:
            ok, msg = False, "Unsupported provider"
    except Exception as e:
        ok = False
        msg = str(e)[:120]

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {"ok": ok, "latency_ms": latency_ms, "message": msg}


# ── Shutdown ─────────────────────────────────────────────────────────────────

@app.post("/api/v1/shutdown")
def shutdown_server():
    """Gracefully terminate the FastAPI / Uvicorn server (with hard-exit fallback)."""
    import signal
    import threading
    import time
    import kobold_manager
    from tools.tool_cancel import request_cancel
    from tools.safety_gate import cancel_all_pending

    # Immediately abort any running tools, organizer scan & pending confirmations
    try:
        from organizer_engine import organizer_state as _org_state
        if _org_state.is_running:
            _org_state.cancel_event.set()
    except Exception:
        pass
    try:
        request_cancel()
        cancel_all_pending()
    except Exception as e:
        print(f"⚠️ Error cancelling active tools during shutdown: {e}")

    # Synchronously force kill models before responding
    try:
        kobold_manager.shutdown_all()
    except Exception as e:
        print(f"⚠️ Error in pre-shutdown kill: {e}")

    def _do_shutdown():
        time.sleep(0.1)
        if sys.platform == "win32":
            # SIGINT lets Uvicorn run FastAPI lifespan teardown (SQLite WAL checkpoint)
            # instead of Win32 TerminateProcess triggered by os.kill(..., SIGTERM).
            signal.raise_signal(signal.SIGINT)
        else:
            os.kill(os.getpid(), signal.SIGTERM)
        # Fallback if open SSE sockets or worker threads block Uvicorn's graceful exit
        time.sleep(1.5)
        os._exit(0)

    threading.Thread(target=_do_shutdown, daemon=True).start()
    return {"status": "shutting_down"}


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import datetime
    import logging
    import threading

    class _TeeConsoleStream:
        """Tees stdout/stderr to a timestamped log file without altering console output."""

        def __init__(self, orig_stream, log_file, lock: threading.Lock, prefix: str = ""):
            self._orig = orig_stream
            self._log = log_file
            self._lock = lock
            self._prefix = prefix
            self._at_line_start = True

        def write(self, data: str) -> int:
            if not data:
                return 0
            written = self._orig.write(data)
            try:
                ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                with self._lock:
                    for part in data.splitlines(keepends=True):
                        if self._at_line_start:
                            self._log.write(f"[{ts}]{self._prefix} ")
                        self._log.write(part)
                        self._at_line_start = part.endswith(("\n", "\r"))
                    self._log.flush()
            except Exception:
                pass
            return written if isinstance(written, int) else len(data)

        def flush(self) -> None:
            self._orig.flush()
            try:
                with self._lock:
                    self._log.flush()
            except Exception:
                pass

        def isatty(self) -> bool:
            return self._orig.isatty()

        def fileno(self) -> int:
            return self._orig.fileno()

        def __getattr__(self, name: str):
            return getattr(self._orig, name)

    dump_path = Path(__file__).parent / "osia_console_dump.log"
    try:
        # Rotate if > 10 MB so the dump stays manageable across long test sessions
        if dump_path.exists() and dump_path.stat().st_size > 10 * 1024 * 1024:
            prev_path = dump_path.with_suffix(".log.prev")
            dump_path.replace(prev_path)
        _dump_fp = open(dump_path, "a", encoding="utf-8", errors="replace", buffering=1)
        _dump_fp.write(
            f"\n==================== OSIA Session Start: {datetime.datetime.now().isoformat(timespec='seconds')} ====================\n"
        )
        _dump_lock = threading.Lock()
        sys.stdout = _TeeConsoleStream(sys.stdout, _dump_fp, _dump_lock)
        sys.stderr = _TeeConsoleStream(sys.stderr, _dump_fp, _dump_lock, prefix=" [ERR]")
        print(f"📝 Console dump logging enabled -> {dump_path}")
    except Exception as exc:
        print(f"⚠️ Failed to initialize console dump log ({dump_path}): {exc}")

    class EndpointFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            # Uvicorn access log args are (client_addr, method, path, http_version, status_code)
            return not (
                isinstance(record.args, tuple)
                and len(record.args) >= 3
                and record.args[2] in ("/api/v1/health", "/api/v1/system/metrics")
            )
    
    logging.getLogger("uvicorn.access").addFilter(EndpointFilter())
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
