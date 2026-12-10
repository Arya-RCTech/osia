import time
import datetime
import threading
from typing import Optional
from db_manager import DBManager
from memory_engine import MemoryEngine, normalize_domain

VERBATIM_WINDOW = 12
MIN_SUMMARY_BATCH = 8
ACTIVE_SESSION_HARD_LIMIT = 160
SCRATCHPAD_LIMIT = 600
STICKY_TOOL_PACK_TTL = 3
MAX_ANCHORED_HISTORY = VERBATIM_WINDOW + 12  # 24 msgs (12 turns) hard ceiling if summarizer fails

class StateManager:
    def __init__(self):
        self._engine_lock = threading.RLock()
        self.db = DBManager()
        self.memory = MemoryEngine()
        try:
            from doc_rag_engine import doc_rag_engine
            doc_rag_engine.bind_runtime(memory_engine=self.memory, db_manager=self.db)
        except Exception as e:
            print(f"⚠️ StateManager: Failed to bind doc_rag_engine runtime ({e})")

        self.last_active_tool_packs: list[str] = []
        self.sticky_tool_turns_remaining: int = 0
        self._thread_tool_state: dict[int, tuple[list[str], int]] = {}
        self._recurrent_prefix_cache: dict[int, dict] = {}
        self._summary_busy: bool = False
        self._summary_generation: int = 0

        self.active_session = self.db.load_history(limit=50)
        self.rolling_summary = "Session just started."
        self.active_rag_doc_hash: Optional[str] = None
        self.thaw_thread(self.current_thread_id)
        self.history_anchor: int = max(0, len(self.active_session) - VERBATIM_WINDOW)
        self.summary_pointer: int = self.history_anchor

    @property
    def _engine_lock(self):
        lock = self.__dict__.get("_engine_lock_impl")
        if lock is None:
            lock = threading.RLock()
            self.__dict__["_engine_lock_impl"] = lock
        return lock

    @_engine_lock.setter
    def _engine_lock(self, value):
        if isinstance(value, type(threading.RLock())):
            self.__dict__["_engine_lock_impl"] = value
        else:
            self.__dict__["_engine_lock_impl"] = threading.RLock()

    @property
    def summary_generation(self) -> int:
        return getattr(self, "_summary_generation", 0)

    @summary_generation.setter
    def summary_generation(self, value: int) -> None:
        self._summary_generation = value

    @property
    def current_thread_id(self): return self.db.current_thread_id
    @current_thread_id.setter
    def current_thread_id(self, value): self.db.current_thread_id = value
    @property
    def current_persona(self): return self.db.current_persona
    @property
    def scratchpad(self): return self.db.scratchpad
    @scratchpad.setter
    def scratchpad(self, value): self.db.scratchpad = value
    @property
    def user_profile(self): return self.db.user_profile
    @property
    def conn(self): return self.db.conn

    def get_threads(self): return self.db.get_threads()
    def create_thread(self, name): return self.db.create_thread(name)
    def load_history(self, limit=50, thread_id=None): return self.db.load_history(limit=limit, thread_id=thread_id)
    def load_persona(self, persona_name): return self.db.load_persona(persona_name)
    _DEFAULT_THREAD_NAMES = frozenset({
        "",
        "new chat",
        "new conversation",
        "default thread",
        "general chat",
        "untitled",
    })

    def rename_thread(self, thread_id, new_name): return self.db.rename_thread(thread_id, new_name)

    def should_auto_rename_thread(self, thread_id: Optional[int]) -> bool:
        """Return True only if the thread still has a default/unnamed placeholder title."""
        if thread_id is None:
            return False
        if not hasattr(self.db, "get_thread_name"):
            return True
        current_name = self.db.get_thread_name(thread_id)
        if current_name is None:
            return True
        return current_name.strip().lower() in self._DEFAULT_THREAD_NAMES
    def delete_thread(self, thread_id):
        deleted = self.db.delete_thread(thread_id)
        if deleted:
            self.memory.delete_thread_vectors(thread_id)
            if hasattr(self, "_thread_tool_state") and self._thread_tool_state is not None:
                self._thread_tool_state.pop(thread_id, None)
            if hasattr(self, "_recurrent_prefix_cache") and self._recurrent_prefix_cache is not None:
                self._recurrent_prefix_cache.pop(thread_id, None)
            try:
                import llama_server_manager
                llama_server_manager.delete_thread_slots(thread_id)
            except Exception:
                pass
        return deleted

    def update_document_descriptions(self, descriptions): return self.db.update_document_descriptions(descriptions, self.current_thread_id)
    def save_system_note(self, content, iso_timestamp=None, thread_id=None):
        if iso_timestamp is None:
            iso_timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        target_tid = self.current_thread_id if thread_id is None else thread_id
        return self.db.save_system_note(target_tid, content, iso_timestamp)

    def save_interaction(self, user_msg, ai_msg, internal_note=None, domains=None, attachments=None, thread_id: int | None = None):
        if domains:
            normalized_domains = list(dict.fromkeys(normalize_domain(d) for d in domains))
            domain_str = ",".join(normalized_domains)
        else:
            normalized_domains = None
            domain_str = "auto"

        timestamp = time.time()
        iso_timestamp = datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc).isoformat()

        with self._engine_lock:
            target_thread_id = self.current_thread_id if thread_id is None else thread_id
            is_current = (target_thread_id == self.current_thread_id)
            if is_current:
                self.active_session.append({"role": "user", "content": user_msg, "iso_timestamp": iso_timestamp, "attachments": attachments})
                self.active_session.append({"role": "assistant", "content": ai_msg, "iso_timestamp": iso_timestamp})

            # SQLite first — reserve row with vector_id=NULL
            # We store the domains as a comma-separated string in SQLite for visibility
            row_id = self.db.save_chat_rows(
                target_thread_id, user_msg, ai_msg, internal_note, iso_timestamp,
                domain=domain_str, vector_id=None, attachments=attachments
            )
            if is_current:
                self._trim_active_session()

        # Background: embed → Chroma → backfill vector_ids
        def _bg_save():
            vector_ids = []
            target_domains = normalized_domains if normalized_domains is not None else [None]
            for d in target_domains:
                vid = self.memory.save_to_vector_db(
                    user_msg, ai_msg, internal_note, timestamp, target_thread_id, domain=d
                )
                if vid:
                    vector_ids.append(vid)
            if vector_ids:
                self.db.update_vector_id(row_id, ",".join(vector_ids))

        threading.Thread(target=_bg_save, daemon=True).start()

    def _trim_active_session(self):
        if len(self.active_session) <= ACTIVE_SESSION_HARD_LIMIT:
            return
        drop = len(self.active_session) - ACTIVE_SESSION_HARD_LIMIT
        self.active_session = self.active_session[drop:]
        self.summary_pointer = max(0, getattr(self, "summary_pointer", 0) - drop)
        self.history_anchor = max(0, getattr(self, "history_anchor", 0) - drop)
        
    def get_sticky_tool_packs(self) -> list[str]:
        return list(self.last_active_tool_packs) if self.sticky_tool_turns_remaining > 0 else []

    def get_recurrent_prefix_cache(self, thread_id: int) -> Optional[dict]:
        cache_map = getattr(self, "_recurrent_prefix_cache", None)
        if not cache_map:
            return None
        return cache_map.get(thread_id)

    def set_recurrent_prefix_cache(
        self,
        thread_id: int,
        model_id: str,
        system_content: str,
        messages: list[dict],
        thinking: bool,
        tools_sig: tuple[str, ...] = (),
        last_db_msg_id: Optional[int] = None,
        last_n_tokens: Optional[int] = None,
    ) -> None:
        if not hasattr(self, "_recurrent_prefix_cache") or self._recurrent_prefix_cache is None:
            self._recurrent_prefix_cache = {}
        self._recurrent_prefix_cache[thread_id] = {
            "model_id": model_id,
            "system": system_content,
            "messages": messages,
            "thinking": thinking,
            "tools_sig": tools_sig,
            "last_db_msg_id": last_db_msg_id,
            "last_n_tokens": last_n_tokens,
        }

    def hydrate_recurrent_prefix_cache_from_disk(
        self,
        thread_id: int,
        model_id: Optional[str] = None,
    ) -> Optional[dict]:
        """Re-hydrate in-memory rcache from a persisted .rcache.json sidecar if missing/mismatched."""
        existing = self.get_recurrent_prefix_cache(thread_id)
        if existing and (model_id is None or existing.get("model_id") == model_id):
            return existing
        try:
            import llama_server_manager
            if not llama_server_manager.is_llama_server_enabled():
                return existing
            target_model = model_id
            if not target_model:
                active = llama_server_manager.get_active_gpu_model_and_port()
                if active is not None:
                    target_model = active[0]
            if not target_model:
                return existing
            disk_rcache = llama_server_manager.load_slot_rcache_sidecar(thread_id, target_model)
            if disk_rcache:
                if not hasattr(self, "_recurrent_prefix_cache") or self._recurrent_prefix_cache is None:
                    self._recurrent_prefix_cache = {}
                self._recurrent_prefix_cache[thread_id] = disk_rcache
                return disk_rcache
        except Exception:
            pass
        return existing

    def clear_recurrent_prefix_cache(self, thread_id: Optional[int] = None) -> None:
        cache_map = getattr(self, "_recurrent_prefix_cache", None)
        if not cache_map:
            return
        if thread_id is None:
            cache_map.clear()
        else:
            cache_map.pop(thread_id, None)

    def record_turn_tool_activity(
        self,
        active_packs: list[str],
        executed_any_tool: bool,
        freshly_activated_packs: list[str] | None = None,
    ):
        non_core_active = list(dict.fromkeys(p for p in (active_packs or []) if p != "core"))
        non_core_fresh = list(dict.fromkeys(p for p in (freshly_activated_packs or []) if p != "core"))

        if executed_any_tool or non_core_fresh:
            if non_core_active:
                self.last_active_tool_packs = non_core_active
                self.sticky_tool_turns_remaining = STICKY_TOOL_PACK_TTL
            else:
                self.last_active_tool_packs = []
                self.sticky_tool_turns_remaining = 0
        else:
            if self.sticky_tool_turns_remaining > 0:
                self.sticky_tool_turns_remaining -= 1
                if self.sticky_tool_turns_remaining <= 0:
                    self.last_active_tool_packs = []

    def thaw_thread(self, thread_id):
        self.rolling_summary, self.scratchpad = self.db.thaw_thread(thread_id)
        self.active_rag_doc_hash = self.db.get_active_rag_doc(thread_id) if hasattr(self.db, "get_active_rag_doc") else None
        if not hasattr(self, "_thread_tool_state") or self._thread_tool_state is None:
            self._thread_tool_state = {}
        packs, turns = self._thread_tool_state.get(thread_id, ([], 0))
        self.last_active_tool_packs = list(packs)
        self.sticky_tool_turns_remaining = turns
        return self.rolling_summary, self.scratchpad

    def freeze_thread(self, thread_id):
        self.db.freeze_thread(thread_id, getattr(self, "rolling_summary", ""), self.scratchpad)
        if hasattr(self.db, "set_active_rag_doc"):
            self.db.set_active_rag_doc(thread_id, getattr(self, "active_rag_doc_hash", None))
        if not hasattr(self, "_thread_tool_state") or self._thread_tool_state is None:
            self._thread_tool_state = {}
        self._thread_tool_state[thread_id] = (
            list(getattr(self, "last_active_tool_packs", [])),
            getattr(self, "sticky_tool_turns_remaining", 0),
        )

    def set_active_rag_doc(self, doc_hash: Optional[str]):
        self.active_rag_doc_hash = doc_hash
        if self.current_thread_id and hasattr(self.db, "set_active_rag_doc"):
            self.db.set_active_rag_doc(self.current_thread_id, doc_hash)

    def switch_thread(self, new_thread_id):
        with self._engine_lock:
            if new_thread_id == self.current_thread_id: return
            
            if self.current_thread_id:
                try:
                    import llama_server_manager
                    llama_server_manager.flush_dirty_slot(thread_id=self.current_thread_id, sync=True)
                except Exception:
                    pass
                self.freeze_thread(self.current_thread_id)
                
            self.thaw_thread(new_thread_id)
            self.active_session = self.db.load_history(limit=50, thread_id=new_thread_id)
            self.history_anchor = max(0, len(self.active_session) - VERBATIM_WINDOW)
            self.summary_pointer = self.history_anchor
            self._summary_generation = getattr(self, "_summary_generation", 0) + 1
            self._summary_busy = False
            self.db.current_thread_id = new_thread_id
            self.hydrate_recurrent_prefix_cache_from_disk(new_thread_id)