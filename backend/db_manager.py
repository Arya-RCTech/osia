# db_manager.py — SQLite persistence, thread CRUD, persona JSON loader
#
# This module owns ALL disk I/O for structured data:
#   - SQLite connection, schema, chat history rows
#   - Thread freeze/thaw (summary + scratchpad persistence)
#   - Persona JSON file loading from personas/
#   - User profile loading from user_profile.json

import os
import json
import sqlite3
import uuid
import datetime
import threading
from typing import Optional, Dict, Any, List

# --- CONFIGURATION ---
SQL_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "osia_ledger.db")
PERSONAS_DIR = "personas"


class DBManager:
    """Manages SQLite chat storage, thread state, and persona configuration."""

    def __init__(self, sql_db_path=None, personas_dir=None):
        self.sql_db_path = sql_db_path or SQL_DB_PATH
        self.personas_dir = personas_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), PERSONAS_DIR)
        self._db_lock = threading.RLock()

        # Thread state
        self.current_thread_id = 1

        # Persona state
        self.current_persona = {}

        # Boot
        self._init_sqlite()
        self.current_thread_id = self.get_most_recent_thread_id()
        self.user_profile = self._load_profile()
        self.scratchpad = self._load_latest_scratchpad() or "No current internal notes."
        self.load_persona("default")

    # -------------------------------------------------------------------------
    # INTERNAL: Schema + Boot
    # -------------------------------------------------------------------------
    def _init_sqlite(self):
        with self._db_lock:
            self.conn = sqlite3.connect(self.sql_db_path, check_same_thread=False, timeout=10.0)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA busy_timeout=10000")
            cursor = self.conn.cursor()

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS threads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    last_summary TEXT DEFAULT '',
                    last_scratchpad TEXT DEFAULT '',
                    created_at TEXT
                )
            ''')

            # Ensure a default thread exists so the app never boots to nothing
            cursor.execute(
                "INSERT OR IGNORE INTO threads (id, name, created_at) VALUES (1, 'Starting Thread', datetime('now', 'utc'))"
            )

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id INTEGER DEFAULT 1,
                    role TEXT,
                    content TEXT,
                    iso_timestamp TEXT,
                    domain TEXT DEFAULT NULL,
                    vector_id TEXT DEFAULT NULL,
                    attachments TEXT DEFAULT NULL,
                    FOREIGN KEY(thread_id) REFERENCES threads(id)
                )
            """)

            # Indexes for efficient cross-thread retrieval and domain filtering
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_domain ON chat_history(domain)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_timestamp ON chat_history(iso_timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_thread ON chat_history(thread_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_vector_id ON chat_history(vector_id)")

            # DocumentDB: metadata-only table for uploaded files
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    location TEXT NOT NULL,
                    summary TEXT,
                    context_prompt TEXT DEFAULT NULL,
                    linked_domain TEXT,
                    file_hash TEXT,
                    approx_tokens INTEGER,
                    excerpt TEXT,
                    parser_tier TEXT,
                    original_filename TEXT DEFAULT NULL,
                    is_indexed INTEGER DEFAULT 0,
                    doc_map TEXT DEFAULT NULL,
                    added_at TEXT DEFAULT (datetime('now', 'utc'))
                )
            """)

            # Ensure schema migrations for existing databases
            cursor.execute("PRAGMA table_info(documents)")
            existing_cols = [row[1] for row in cursor.fetchall()]
            if "file_hash" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN file_hash TEXT")
            if "approx_tokens" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN approx_tokens INTEGER")
            if "excerpt" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN excerpt TEXT")
            if "parser_tier" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN parser_tier TEXT")
            if "original_filename" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN original_filename TEXT DEFAULT NULL")
            if "is_indexed" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN is_indexed INTEGER DEFAULT 0")
            if "doc_map" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN doc_map TEXT DEFAULT NULL")
            if "is_synced" not in existing_cols:
                cursor.execute("ALTER TABLE documents ADD COLUMN is_synced INTEGER DEFAULT 0")

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_documents_file_hash ON documents(file_hash)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_documents_is_synced ON documents(is_synced)")

            # Schema migrations for threads
            cursor.execute("PRAGMA table_info(threads)")
            thread_cols = [row[1] for row in cursor.fetchall()]
            if "pinned_doc_hash" not in thread_cols:
                cursor.execute("ALTER TABLE threads ADD COLUMN pinned_doc_hash TEXT DEFAULT NULL")
            if "pinned_message_id" not in thread_cols:
                cursor.execute("ALTER TABLE threads ADD COLUMN pinned_message_id INTEGER DEFAULT NULL")
            if "active_rag_doc_hash" not in thread_cols:
                cursor.execute("ALTER TABLE threads ADD COLUMN active_rag_doc_hash TEXT DEFAULT NULL")
            if "uuid" not in thread_cols:
                cursor.execute("ALTER TABLE threads ADD COLUMN uuid TEXT DEFAULT NULL")
            if "pinned_message_uuid" not in thread_cols:
                cursor.execute("ALTER TABLE threads ADD COLUMN pinned_message_uuid TEXT DEFAULT NULL")
            if "is_synced" not in thread_cols:
                cursor.execute("ALTER TABLE threads ADD COLUMN is_synced INTEGER DEFAULT 0")
            if "updated_at" not in thread_cols:
                cursor.execute("ALTER TABLE threads ADD COLUMN updated_at TEXT DEFAULT NULL")

            # Schema migrations for chat_history
            cursor.execute("PRAGMA table_info(chat_history)")
            chat_cols = [row[1] for row in cursor.fetchall()]
            if "uuid" not in chat_cols:
                cursor.execute("ALTER TABLE chat_history ADD COLUMN uuid TEXT DEFAULT NULL")
            if "thread_uuid" not in chat_cols:
                cursor.execute("ALTER TABLE chat_history ADD COLUMN thread_uuid TEXT DEFAULT NULL")
            if "is_synced" not in chat_cols:
                cursor.execute("ALTER TABLE chat_history ADD COLUMN is_synced INTEGER DEFAULT 0")

            # Backfill UUIDs and timestamps for existing rows to preserve 100% of PC history
            cursor.execute("SELECT id FROM threads WHERE uuid IS NULL OR uuid = ''")
            for (t_id,) in cursor.fetchall():
                cursor.execute("UPDATE threads SET uuid = ? WHERE id = ?", (str(uuid.uuid4()), t_id))

            cursor.execute("UPDATE threads SET updated_at = COALESCE(created_at, datetime('now', 'utc')) WHERE updated_at IS NULL OR updated_at = ''")
            cursor.execute("UPDATE threads SET is_synced = 0 WHERE is_synced IS NULL")

            cursor.execute("SELECT id FROM chat_history WHERE uuid IS NULL OR uuid = ''")
            for (m_id,) in cursor.fetchall():
                cursor.execute("UPDATE chat_history SET uuid = ? WHERE id = ?", (str(uuid.uuid4()), m_id))

            cursor.execute("UPDATE chat_history SET is_synced = 0 WHERE is_synced IS NULL")

            cursor.execute("""
                UPDATE chat_history
                SET thread_uuid = (SELECT uuid FROM threads WHERE threads.id = chat_history.thread_id)
                WHERE (thread_uuid IS NULL OR thread_uuid = '') AND thread_id IS NOT NULL
            """)

            cursor.execute("""
                UPDATE threads
                SET pinned_message_uuid = (SELECT uuid FROM chat_history WHERE chat_history.id = threads.pinned_message_id)
                WHERE (pinned_message_uuid IS NULL OR pinned_message_uuid = '') AND pinned_message_id IS NOT NULL
            """)

            cursor.execute("UPDATE documents SET is_synced = 0 WHERE is_synced IS NULL")

            # Backfill documents.file_hash if NULL or empty
            import hashlib
            cursor.execute("SELECT id, location FROM documents WHERE file_hash IS NULL OR file_hash = ''")
            for doc_id, doc_loc in cursor.fetchall():
                fallback_hash = hashlib.sha256((doc_loc or f"doc_{doc_id}").encode("utf-8")).hexdigest()
                cursor.execute("UPDATE documents SET file_hash = ? WHERE id = ?", (fallback_hash, doc_id))

            # Indexes for fast lookup and sync
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_threads_uuid ON threads(uuid)")
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_uuid ON chat_history(uuid)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_thread_uuid ON chat_history(thread_uuid)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_is_synced ON chat_history(is_synced)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_threads_is_synced ON threads(is_synced)")

            self.conn.commit()
            cursor.close()

    def _load_profile(self):
        try:
            profile_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "user_profile.json")
            if os.path.exists(profile_path):
                with open(profile_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            return "User Profile: Developer building a context-aware AI system."
        except Exception:
            return "User Profile: Unknown."

    def _load_latest_scratchpad(self, thread_id=None):
        """Load the most recent system_note (scratchpad dump) for the thread from chat_history."""
        target_tid = self.current_thread_id if thread_id is None else thread_id
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT content FROM chat_history WHERE role = 'system_note' AND thread_id = ? "
                    "ORDER BY id DESC LIMIT 1",
                    (target_tid,),
                )
                row = cursor.fetchone()
                cursor.close()
            if row and row[0]:
                print("   -> Loaded persisted scratchpad from DB.")
                return row[0]
        except Exception as e:
            print(f"⚠️ Failed to load scratchpad: {e}")
        return None

    # -------------------------------------------------------------------------
    # CHAT HISTORY: Save + Load
    # -------------------------------------------------------------------------
    def save_chat_rows(self, thread_id, user_msg, ai_msg, internal_note, iso_timestamp, domain=None, vector_id=None, attachments=None):
        """Insert user/assistant (and optional system_note) rows into chat_history.
        Returns the row ID of the user message (used for vector_id backfill)."""
        att_str = json.dumps(attachments) if attachments else None

        with self._db_lock:
            cursor = self.conn.cursor()

            # Resolve thread_uuid
            cursor.execute("SELECT uuid FROM threads WHERE id = ?", (thread_id,))
            t_row = cursor.fetchone()
            t_uuid = t_row[0] if t_row and t_row[0] else str(uuid.uuid4())

            user_uuid = str(uuid.uuid4())
            ai_uuid = str(uuid.uuid4())

            cursor.execute(
                "INSERT INTO chat_history (uuid, thread_uuid, thread_id, role, content, iso_timestamp, domain, vector_id, attachments, is_synced) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (user_uuid, t_uuid, thread_id, "user", user_msg, iso_timestamp, domain, vector_id, att_str),
            )
            user_row_id = cursor.lastrowid
            cursor.execute(
                "INSERT INTO chat_history (uuid, thread_uuid, thread_id, role, content, iso_timestamp, domain, vector_id, attachments, is_synced) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (ai_uuid, t_uuid, thread_id, "assistant", ai_msg, iso_timestamp, domain, vector_id, None),
            )
            if internal_note:
                note_uuid = str(uuid.uuid4())
                cursor.execute(
                    "INSERT INTO chat_history (uuid, thread_uuid, thread_id, role, content, iso_timestamp, is_synced) VALUES (?, ?, ?, ?, ?, ?, 0)",
                    (note_uuid, t_uuid, thread_id, "system_note", internal_note, iso_timestamp),
                )

            now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
            cursor.execute(
                "UPDATE threads SET updated_at = ?, is_synced = 0 WHERE id = ?",
                (now_utc, thread_id)
            )
            self.conn.commit()
            cursor.close()
            return user_row_id

    def save_system_note(self, thread_id, content, iso_timestamp=None):
        """Insert only a role='system_note' row into chat_history (e.g. for scratchpad archival)."""
        if not content:
            return None
        if iso_timestamp is None:
            iso_timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        with self._db_lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT uuid FROM threads WHERE id = ?", (thread_id,))
            t_row = cursor.fetchone()
            t_uuid = t_row[0] if t_row and t_row[0] else str(uuid.uuid4())
            note_uuid = str(uuid.uuid4())

            cursor.execute(
                "INSERT INTO chat_history (uuid, thread_uuid, thread_id, role, content, iso_timestamp, is_synced) VALUES (?, ?, ?, ?, ?, ?, 0)",
                (note_uuid, t_uuid, thread_id, "system_note", content, iso_timestamp),
            )
            row_id = cursor.lastrowid
            now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
            cursor.execute(
                "UPDATE threads SET updated_at = ?, is_synced = 0 WHERE id = ?",
                (now_utc, thread_id),
            )
            self.conn.commit()
            cursor.close()
            return row_id

    def load_history(self, limit=50, thread_id=None):
        """Fetch chat history for a thread, ordered oldest-first."""
        if thread_id is None:
            thread_id = self.current_thread_id
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT id, role, content, iso_timestamp, attachments, uuid, thread_uuid FROM chat_history "
                    "WHERE role != 'system_note' AND thread_id = ? "
                    "ORDER BY id DESC LIMIT ?",
                    (thread_id, limit),
                )
                rows = cursor.fetchall()
                cursor.close()

            def parse_attachments(val):
                if val:
                    try: return json.loads(val)
                    except: return None
                return None

            return [{
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "iso_timestamp": r[3],
                "attachments": parse_attachments(r[4]),
                "uuid": r[5],
                "thread_uuid": r[6],
            } for r in reversed(rows)]
        except Exception as e:
            print(f"❌ Error loading history: {e}")
            return []

    # -------------------------------------------------------------------------
    # THREADS: CRUD + Freeze/Thaw
    # -------------------------------------------------------------------------
    def get_most_recent_thread_id(self) -> int:
        """Return the ID of the most recently active thread (by latest non-system_note message or created_at)."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    """
                    SELECT t.id
                    FROM threads t
                    LEFT JOIN (
                        SELECT thread_id, MAX(iso_timestamp) AS last_msg
                        FROM chat_history
                        WHERE role != 'system_note'
                        GROUP BY thread_id
                    ) m ON t.id = m.thread_id
                    ORDER BY COALESCE(m.last_msg, t.created_at) DESC, t.id DESC
                    LIMIT 1
                    """
                )
                row = cursor.fetchone()
                cursor.close()
                if row and row[0] is not None:
                    return int(row[0])
        except Exception as e:
            print(f"⚠️ Failed to determine most recent thread: {e}")
        return 1

    def get_threads(self):
        """Returns list of tuples: [(id, name, created_at, uuid, last_active_at), ...] ordered by recency."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    """
                    SELECT t.id, t.name, t.created_at, t.uuid, COALESCE(m.last_msg, t.created_at) AS last_active_at
                    FROM threads t
                    LEFT JOIN (
                        SELECT thread_id, MAX(iso_timestamp) AS last_msg
                        FROM chat_history
                        WHERE role != 'system_note'
                        GROUP BY thread_id
                    ) m ON t.id = m.thread_id
                    ORDER BY COALESCE(m.last_msg, t.created_at) DESC, t.id DESC
                    """
                )
                rows = cursor.fetchall()
                cursor.close()
                return rows
        except Exception as e:
            print(f"⚠️ Failed to fetch threads: {e}")
            return [(1, "General", None, "default-thread-uuid", None)]

    def search_threads(self, query: str, recent_limit: int = 10) -> list[dict]:
        """Search threads by title and recent non-system_note message content."""
        q_clean = (query or "").strip().lower()
        if not q_clean:
            return []
        tokens = list(dict.fromkeys(t for t in q_clean.split() if t))
        if not tokens:
            return []

        scored_results: list[tuple[float, str, dict]] = []
        try:
            with self._db_lock:
                threads = self.get_threads()
                cursor = self.conn.cursor()
                for row in threads:
                    tid = row[0]
                    name = row[1] or ""
                    created_at = row[2]
                    t_uuid = row[3] if len(row) > 3 else None
                    last_active_at = row[4] if len(row) > 4 else created_at

                    name_lower = name.lower()
                    title_matched_tokens = [tok for tok in tokens if tok in name_lower]
                    title_full_match = q_clean in name_lower

                    cursor.execute(
                        "SELECT content FROM chat_history "
                        "WHERE thread_id = ? AND role != 'system_note' "
                        "ORDER BY id DESC LIMIT ?",
                        (tid, recent_limit),
                    )
                    msg_rows = cursor.fetchall()

                    msg_matched_tokens: set[str] = set()
                    msg_full_match = False
                    snippet = ""

                    for (content,) in msg_rows:
                        c_str = content or ""
                        if not c_str:
                            continue
                        c_lower = c_str.lower()
                        row_hits = [tok for tok in tokens if tok in c_lower]
                        if not row_hits:
                            continue
                        msg_matched_tokens.update(row_hits)
                        if q_clean in c_lower:
                            msg_full_match = True
                        if not snippet:
                            pos = c_lower.find(q_clean)
                            if pos == -1:
                                pos = c_lower.find(row_hits[0])
                            start = max(0, pos - 30)
                            end = min(len(c_str), start + 100)
                            raw_snip = " ".join(c_str[start:end].split())
                            prefix = "..." if start > 0 else ""
                            suffix = "..." if end < len(c_str) else ""
                            snippet = f"{prefix}{raw_snip}{suffix}"

                    if not title_matched_tokens and not msg_matched_tokens:
                        continue

                    score = float(len(msg_matched_tokens))
                    if msg_full_match:
                        score += 2.0
                    if title_matched_tokens:
                        score += 1.5 * len(title_matched_tokens)
                    if title_full_match:
                        score += 2.0

                    scored_results.append((
                        score,
                        last_active_at or "",
                        {
                            "id": tid,
                            "name": name,
                            "created_at": created_at,
                            "last_active_at": last_active_at,
                            "uuid": t_uuid,
                            "snippet": snippet,
                        },
                    ))
                cursor.close()
        except Exception as e:
            print(f"⚠️ Failed to search threads: {e}")
            return []

        scored_results.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored_results]

    def create_thread(self, name, thread_uuid=None):
        """Creates a new thread and returns its ID."""
        try:
            t_uuid = thread_uuid or str(uuid.uuid4())
            now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "INSERT INTO threads (uuid, name, created_at, updated_at, is_synced) VALUES (?, ?, ?, ?, 0)",
                    (t_uuid, name, now_utc, now_utc),
                )
                self.conn.commit()
                new_id = cursor.lastrowid
                cursor.close()
            print(f"✨ Created Thread {new_id} (uuid={t_uuid}): '{name}'")
            return new_id
        except Exception as e:
            print(f"❌ Failed to create thread: {e}")
            return None

    def freeze_thread(self, thread_id, summary, scratchpad):
        """Persist the rolling summary + scratchpad for a thread before switching away."""
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "UPDATE threads SET last_summary = ?, last_scratchpad = ?, updated_at = ?, is_synced = 0 WHERE id = ?",
                    (summary, scratchpad, now_utc, thread_id),
                )
                self.conn.commit()
                cursor.close()
        except Exception as e:
            print(f"⚠️ Failed to freeze thread state: {e}")

    def get_thread_name(self, thread_id):
        """Fetch the current title of an existing thread."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute("SELECT name FROM threads WHERE id = ?", (thread_id,))
                row = cursor.fetchone()
                cursor.close()
                return str(row[0]) if row and row[0] is not None else None
        except Exception:
            return None

    def rename_thread(self, thread_id, new_name):
        """Rename an existing thread."""
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "UPDATE threads SET name = ?, updated_at = ?, is_synced = 0 WHERE id = ?",
                    (new_name, now_utc, thread_id),
                )
                self.conn.commit()
                cursor.close()
            print(f"✏️ Renamed Thread {thread_id} to '{new_name}'")
            return True
        except Exception as e:
            print(f"❌ Failed to rename thread: {e}")
            return False

    def delete_thread(self, thread_id):
        """Delete a thread and all its chat history rows."""
        if thread_id == self.current_thread_id:
            print("⚠️ Cannot delete the currently active thread.")
            return False
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "DELETE FROM chat_history WHERE thread_id = ?", (thread_id,)
                )
                cursor.execute(
                    "DELETE FROM threads WHERE id = ?", (thread_id,)
                )
                self.conn.commit()
                cursor.close()
            print(f"🗑️ Deleted Thread {thread_id} and its history.")
            return True
        except Exception as e:
            print(f"❌ Failed to delete thread: {e}")
            return False

    def get_thread_message_count(self, thread_id):
        """Return the number of user+assistant messages in a thread."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT COUNT(*) FROM chat_history WHERE thread_id = ? AND role != 'system_note'",
                    (thread_id,),
                )
                row = cursor.fetchone()
                cursor.close()
                return row[0] if row else 0
        except Exception:
            return 0

    def thaw_thread(self, thread_id):
        """Load the saved summary + scratchpad for a thread. Returns (summary, scratchpad)."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT last_summary, last_scratchpad FROM threads WHERE id = ?",
                    (thread_id,),
                )
                row = cursor.fetchone()
                cursor.close()
            if row:
                summary = row[0] if row[0] else "Session just started."
                scratchpad = row[1] if row[1] else "No current internal notes."
                return summary, scratchpad
            else:
                print("⚠️ Thread not found in DB, starting fresh.")
                return "Session just started.", "No current internal notes."
        except Exception as e:
            print(f"❌ Error loading thread state: {e}")
            return "Session just started.", "No current internal notes."

    # -------------------------------------------------------------------------
    # PERSONAS
    # -------------------------------------------------------------------------
    def load_persona(self, persona_name):
        """Loads a JSON persona file from the personas/ directory."""
        filename = persona_name if persona_name.endswith(".json") else f"{persona_name}.json"
        path = os.path.join(self.personas_dir, filename)

        try:
            with open(path, "r", encoding="utf-8") as f:
                self.current_persona = json.load(f)
            print(f"🎭 Persona switched to: {self.current_persona.get('name', 'Unknown')}")
            return True
        except FileNotFoundError:
            print(f"⚠️ Persona file not found: {path}. Falling back to hardcoded default.")
            self.current_persona = {
                "role_definition": "You are Osia, a helpful AI assistant with persistent memory.",
                "style_guidelines": ["Be helpful and clear.", "Use a casual friendly tone."],
            }
            return False

    # -------------------------------------------------------------------------
    # VECTOR ID BACKFILL
    # -------------------------------------------------------------------------
    def update_vector_id(self, row_id, vector_id):
        """Backfill the vector_id on a chat_history row after ChromaDB write succeeds."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "UPDATE chat_history SET vector_id = ? WHERE id = ?",
                    (vector_id, row_id),
                )
                self.conn.commit()
                cursor.close()
        except Exception as e:
            print(f"⚠️ Failed to backfill vector_id for row {row_id}: {e}")

    def update_document_descriptions(self, descriptions, thread_id):
        if not descriptions:
            return
        with self._db_lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT id FROM documents 
                WHERE context_prompt = ? AND summary IS NULL
                ORDER BY added_at ASC
            ''', (f"Attached to thread {thread_id}",))
            doc_ids = [row[0] for row in cursor.fetchall()]
            for i, doc_id in enumerate(doc_ids):
                if i < len(descriptions):
                    cursor.execute('''
                        UPDATE documents SET summary = ? WHERE id = ?
                    ''', (descriptions[i], doc_id))
            self.conn.commit()
            cursor.close()

    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """Query document table by raw content SHA-256 hash for deduplication."""
        if not file_hash:
            return None
        with self._db_lock:
            cursor = self.conn.cursor()
            cursor.execute(
                """
                SELECT id, category, location, summary, context_prompt, linked_domain, 
                       file_hash, approx_tokens, excerpt, parser_tier,
                       original_filename, is_indexed, doc_map, added_at
                FROM documents 
                WHERE file_hash = ? 
                ORDER BY id DESC LIMIT 1
                """,
                (file_hash,)
            )
            row = cursor.fetchone()
            cursor.close()
        if not row:
            return None
        orig_filename = row[10]
        loc = row[2] or ""
        filename = orig_filename or os.path.basename(loc) or "Unknown Document"
        return {
            "id": row[0],
            "category": row[1],
            "location": loc,
            "summary": row[3],
            "context_prompt": row[4],
            "linked_domain": row[5],
            "file_hash": row[6],
            "approx_tokens": row[7],
            "excerpt": row[8],
            "parser_tier": row[9],
            "original_filename": orig_filename,
            "filename": filename,
            "is_indexed": bool(row[11]) if row[11] is not None else False,
            "doc_map": row[12],
            "added_at": row[13],
        }

    def save_document(
        self,
        category: str,
        location: str,
        summary: Optional[str] = None,
        context_prompt: Optional[str] = None,
        linked_domain: Optional[str] = None,
        file_hash: Optional[str] = None,
        approx_tokens: Optional[int] = None,
        excerpt: Optional[str] = None,
        parser_tier: Optional[str] = None,
        original_filename: Optional[str] = None,
        is_indexed: int = 0,
        doc_map: Optional[str] = None,
    ) -> Optional[int]:
        """Insert a document record into documents table."""
        if not original_filename and location:
            original_filename = os.path.basename(location)
        with self._db_lock:
            cursor = self.conn.cursor()
            cursor.execute(
                """
                INSERT INTO documents (
                    category, location, summary, context_prompt, linked_domain,
                    file_hash, approx_tokens, excerpt, parser_tier,
                    original_filename, is_indexed, doc_map, is_synced
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    category, location, summary, context_prompt, linked_domain,
                    file_hash, approx_tokens, excerpt, parser_tier,
                    original_filename, 1 if is_indexed else 0, doc_map
                )
            )
            self.conn.commit()
            doc_id = cursor.lastrowid
            cursor.close()
            return doc_id

    def get_document_by_location(self, location: str) -> Optional[Dict[str, Any]]:
        """Fetch document metadata by its filesystem path or relative server URL."""
        if not location:
            return None
        with self._db_lock:
            cursor = self.conn.cursor()
            cursor.execute(
                """
                SELECT id, category, location, summary, excerpt, approx_tokens, parser_tier,
                       original_filename, is_indexed, doc_map, file_hash, added_at
                FROM documents 
                WHERE location = ? OR location LIKE ?
                ORDER BY id DESC LIMIT 1
                """,
                (location, f"%{location}%")
            )
            row = cursor.fetchone()
            cursor.close()
        if not row:
            return None
        orig_filename = row[7]
        loc = row[2] or ""
        filename = orig_filename or os.path.basename(loc) or "Unknown Document"
        return {
            "id": row[0],
            "category": row[1],
            "location": loc,
            "summary": row[3],
            "excerpt": row[4],
            "approx_tokens": row[5],
            "parser_tier": row[6],
            "original_filename": orig_filename,
            "filename": filename,
            "is_indexed": bool(row[8]) if row[8] is not None else False,
            "doc_map": row[9],
            "file_hash": row[10],
            "added_at": row[11],
        }

    def update_document_summary(self, file_hash: str, summary: str):
        """Update the summary of a document identified by its file hash."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "UPDATE documents SET summary = ?, is_synced = 0 WHERE file_hash = ?",
                    (summary, file_hash),
                )
                self.conn.commit()
                cursor.close()
            print(f"📄 Updated document summary for {file_hash[:10]}")
        except Exception as e:
            print(f"⚠️ Failed to update document summary: {e}")

    def update_document_index_status(self, file_hash: str, is_indexed: bool, doc_map: Optional[str] = None):
        """Update index status and optional doc_map for all rows matching file_hash."""
        if not file_hash:
            return
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                if doc_map is not None:
                    cursor.execute(
                        "UPDATE documents SET is_indexed = ?, doc_map = ?, is_synced = 0 WHERE file_hash = ?",
                        (1 if is_indexed else 0, doc_map, file_hash),
                    )
                else:
                    cursor.execute(
                        "UPDATE documents SET is_indexed = ?, is_synced = 0 WHERE file_hash = ?",
                        (1 if is_indexed else 0, file_hash),
                    )
                self.conn.commit()
                cursor.close()
            print(f"📄 Updated document index status for {file_hash[:10]} (indexed={is_indexed})")
        except Exception as e:
            print(f"⚠️ Failed to update document index status for {file_hash[:10]}: {e}")

    def search_library_documents(self, query: str = "", limit: int = 10) -> List[Dict[str, Any]]:
        """
        Queries documents table WHERE category = 'document'.
        If query is provided, filters by original_filename LIKE ? OR location LIKE ? OR excerpt LIKE ? OR summary LIKE ? OR file_hash LIKE ?.
        Deduplicates by file_hash (returning the most recent row per unique file_hash).
        """
        q = (query or "").strip()
        select_cols = """
            SELECT id, file_hash, original_filename, location, approx_tokens,
                   excerpt, summary, parser_tier, is_indexed, doc_map, added_at
            FROM documents
            WHERE category = 'document'
        """
        with self._db_lock:
            cursor = self.conn.cursor()
            if q:
                param = f"%{q}%"
                sql = f"""
                    {select_cols}
                    AND (original_filename LIKE ? OR location LIKE ? OR excerpt LIKE ? OR summary LIKE ? OR file_hash LIKE ?)
                    ORDER BY id DESC
                """
                cursor.execute(sql, (param, param, param, param, param))
            else:
                sql = f"{select_cols} ORDER BY id DESC"
                cursor.execute(sql)

            rows = cursor.fetchall()
            cursor.close()
        results: List[Dict[str, Any]] = []
        seen_hashes = set()

        for row in rows:
            f_hash = row[1]
            if f_hash:
                if f_hash in seen_hashes:
                    continue
                seen_hashes.add(f_hash)

            orig_filename = row[2]
            loc = row[3] or ""
            filename = orig_filename or (os.path.basename(loc) if loc else "Unknown Document")

            results.append({
                "file_hash": f_hash or "",
                "filename": filename,
                "location": loc,
                "approx_tokens": row[4] or 0,
                "excerpt": row[5] or "",
                "summary": row[6] or "",
                "parser_tier": row[7] or "Tier 1",
                "is_indexed": bool(row[8]),
                "doc_map": row[9],
                "added_at": row[10] or "",
            })
            if len(results) >= limit:
                break

        return results

    def resolve_document_hash(self, hash_or_name: str) -> Optional[Dict[str, Any]]:
        """
        Resolve a document by exact file_hash, then prefix match file_hash LIKE ?,
        then filename match original_filename LIKE ? or location LIKE %?%.
        Returns the matching document dict or None.
        """
        if not hash_or_name or not hash_or_name.strip():
            return None
        target = hash_or_name.strip()

        def _format_row(row):
            if not row:
                return None
            orig_filename = row[2]
            loc = row[3] or ""
            filename = orig_filename or (os.path.basename(loc) if loc else "Unknown Document")
            return {
                "id": row[0],
                "file_hash": row[1] or "",
                "filename": filename,
                "original_filename": orig_filename,
                "location": loc,
                "approx_tokens": row[4] or 0,
                "excerpt": row[5] or "",
                "summary": row[6] or "",
                "parser_tier": row[7] or "Tier 1",
                "is_indexed": bool(row[8]),
                "doc_map": row[9],
                "added_at": row[10] or "",
            }

        select_cols = """
            SELECT id, file_hash, original_filename, location, approx_tokens,
                   excerpt, summary, parser_tier, is_indexed, doc_map, added_at
            FROM documents
        """

        with self._db_lock:
            cursor = self.conn.cursor()
            # 1. Exact file_hash match
            cursor.execute(f"{select_cols} WHERE file_hash = ? ORDER BY id DESC LIMIT 1", (target,))
            row = cursor.fetchone()
            if row:
                cursor.close()
                return _format_row(row)

            # 2. Prefix match on file_hash (e.g. prefix of hash, min 4 chars)
            if len(target) >= 4:
                cursor.execute(f"{select_cols} WHERE file_hash LIKE ? ORDER BY id DESC LIMIT 1", (f"{target}%",))
                row = cursor.fetchone()
                if row:
                    cursor.close()
                    return _format_row(row)

            # 3. Filename match: original_filename LIKE ? or location LIKE %?%
            cursor.execute(
                f"{select_cols} WHERE original_filename = ? OR original_filename LIKE ? OR location LIKE ? ORDER BY id DESC LIMIT 1",
                (target, f"%{target}%", f"%{target}%")
            )
            row = cursor.fetchone()
            cursor.close()
            if row:
                return _format_row(row)

        return None

    # -------------------------------------------------------------------------
    # THREAD PINNING (Message & Document Pins)
    # -------------------------------------------------------------------------
    def get_thread_pins(self, thread_id: int) -> Dict[str, Any]:
        """Fetch pinned document hash and pinned message ID/UUID for a given thread."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT pinned_doc_hash, pinned_message_id, pinned_message_uuid FROM threads WHERE id = ?",
                    (thread_id,),
                )
                row = cursor.fetchone()
                cursor.close()
            if row:
                return {
                    "pinned_doc_hash": row[0],
                    "pinned_message_id": row[1],
                    "pinned_message_uuid": row[2],
                }
        except Exception as e:
            print(f"⚠️ Failed to get thread pins: {e}")
        return {"pinned_doc_hash": None, "pinned_message_id": None, "pinned_message_uuid": None}

    def set_pinned_message(self, thread_id: int, message_id: Optional[int]):
        """Set or clear the pinned message ID for a thread."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                pinned_uuid = None
                if message_id:
                    cursor.execute("SELECT uuid FROM chat_history WHERE id = ?", (message_id,))
                    row = cursor.fetchone()
                    if row:
                        pinned_uuid = row[0]
                now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
                cursor.execute(
                    "UPDATE threads SET pinned_message_id = ?, pinned_message_uuid = ?, updated_at = ?, is_synced = 0 WHERE id = ?",
                    (message_id, pinned_uuid, now_utc, thread_id),
                )
                self.conn.commit()
                cursor.close()
            print(f"📌 Thread {thread_id} pinned message set to: {message_id} (uuid={pinned_uuid})")
        except Exception as e:
            print(f"⚠️ Failed to set pinned message: {e}")

    def set_pinned_document(self, thread_id: int, doc_hash: Optional[str]):
        """Set or clear the pinned document hash for a thread."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
                cursor.execute(
                    "UPDATE threads SET pinned_doc_hash = ?, updated_at = ?, is_synced = 0 WHERE id = ?",
                    (doc_hash, now_utc, thread_id),
                )
                self.conn.commit()
                cursor.close()
            print(f"📌 Thread {thread_id} pinned document set to: {doc_hash[:10] if doc_hash else None}")
        except Exception as e:
            print(f"⚠️ Failed to set pinned document: {e}")

    def get_active_rag_doc(self, thread_id: int) -> Optional[str]:
        """Fetch active RAG document hash for a given thread."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT active_rag_doc_hash FROM threads WHERE id = ?",
                    (thread_id,),
                )
                row = cursor.fetchone()
                cursor.close()
            if row:
                return row[0]
        except Exception as e:
            print(f"⚠️ Failed to get active RAG doc: {e}")
        return None

    def set_active_rag_doc(self, thread_id: int, doc_hash: Optional[str]):
        """Set or clear the active RAG document hash for a thread."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
                cursor.execute(
                    "UPDATE threads SET active_rag_doc_hash = ?, updated_at = ?, is_synced = 0 WHERE id = ?",
                    (doc_hash, now_utc, thread_id),
                )
                self.conn.commit()
                cursor.close()
            print(f"📄 Thread {thread_id} active RAG document set to: {doc_hash[:10] if doc_hash else None}")
        except Exception as e:
            print(f"⚠️ Failed to set active RAG document: {e}")

    def get_message_by_id(self, message_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single chat message by ID."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute(
                    "SELECT id, role, content, iso_timestamp, attachments, uuid, thread_uuid FROM chat_history WHERE id = ?",
                    (message_id,),
                )
                row = cursor.fetchone()
                cursor.close()
            if row:
                att = None
                if row[4]:
                    try:
                        att = json.loads(row[4])
                    except Exception:
                        pass
                return {
                    "id": row[0],
                    "role": row[1],
                    "content": row[2],
                    "iso_timestamp": row[3],
                    "attachments": att,
                    "uuid": row[5],
                    "thread_uuid": row[6],
                }
        except Exception as e:
            print(f"⚠️ Failed to fetch message {message_id}: {e}")
        return None

    # -------------------------------------------------------------------------
    # PC <-> PHONE SYNCHRONIZATION HELPERS
    # -------------------------------------------------------------------------
    def get_sync_payload(self, since_timestamp: Optional[str] = None) -> Dict[str, Any]:
        """
        Gathers unsynced rows from threads, chat_history, and documents for synchronization.
        Marks gathered rows as synced on PC so subsequent pulls return deltas.
        """
        with self._db_lock:
            cursor = self.conn.cursor()

            # 1. Threads
            if since_timestamp:
                cursor.execute("""
                    SELECT uuid, name, last_summary, last_scratchpad, pinned_doc_hash,
                           pinned_message_uuid, active_rag_doc_hash, is_synced, updated_at, created_at
                    FROM threads
                    WHERE is_synced = 0 OR updated_at > ?
                """, (since_timestamp,))
            else:
                cursor.execute("""
                    SELECT uuid, name, last_summary, last_scratchpad, pinned_doc_hash,
                           pinned_message_uuid, active_rag_doc_hash, is_synced, updated_at, created_at
                    FROM threads
                    WHERE is_synced = 0
                """)
            thread_rows = cursor.fetchall()
            threads_list = []
            pulled_thread_uuids = []
            for r in thread_rows:
                pulled_thread_uuids.append(r[0])
                threads_list.append({
                    "uuid": r[0],
                    "id": r[0],
                    "name": r[1] or "Untitled Thread",
                    "last_summary": r[2] or "",
                    "last_scratchpad": r[3] or "",
                    "pinned_doc_hash": r[4],
                    "pinned_message_uuid": r[5],
                    "active_rag_doc_hash": r[6],
                    "is_synced": 1,
                    "updated_at": r[8] or datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "created_at": r[9] or datetime.datetime.now(datetime.timezone.utc).isoformat(),
                })

            # 2. Chat history
            if since_timestamp:
                cursor.execute("""
                    SELECT uuid, thread_uuid, role, content, iso_timestamp, domain, vector_id, attachments, is_synced
                    FROM chat_history
                    WHERE role != 'system_note' AND (is_synced = 0 OR iso_timestamp > ?)
                """, (since_timestamp,))
            else:
                cursor.execute("""
                    SELECT uuid, thread_uuid, role, content, iso_timestamp, domain, vector_id, attachments, is_synced
                    FROM chat_history
                    WHERE role != 'system_note' AND is_synced = 0
                """)
            msg_rows = cursor.fetchall()
            messages_list = []
            pulled_msg_uuids = []
            for r in msg_rows:
                pulled_msg_uuids.append(r[0])
                att = []
                if r[7]:
                    try:
                        att = json.loads(r[7])
                    except Exception:
                        att = []
                messages_list.append({
                    "uuid": r[0],
                    "id": r[0],
                    "thread_uuid": r[1],
                    "role": r[2],
                    "content": r[3],
                    "iso_timestamp": r[4],
                    "domain": r[5],
                    "vector_id": r[6],
                    "attachments": att,
                    "is_synced": 1,
                })

            # 3. Documents
            if since_timestamp:
                cursor.execute("""
                    SELECT id, file_hash, category, location, summary, context_prompt, linked_domain,
                           approx_tokens, excerpt, parser_tier, original_filename, is_indexed, doc_map, is_synced, added_at
                    FROM documents
                    WHERE is_synced = 0 OR added_at > ?
                """, (since_timestamp,))
            else:
                cursor.execute("""
                    SELECT id, file_hash, category, location, summary, context_prompt, linked_domain,
                           approx_tokens, excerpt, parser_tier, original_filename, is_indexed, doc_map, is_synced, added_at
                    FROM documents
                    WHERE is_synced = 0
                """)
            doc_rows = cursor.fetchall()
            docs_list = []
            pulled_doc_ids = []
            for r in doc_rows:
                pulled_doc_ids.append(r[0])
                docs_list.append({
                    "file_hash": r[1] or "",
                    "category": r[2] or "document",
                    "location": r[3] or "",
                    "summary": r[4],
                    "context_prompt": r[5],
                    "linked_domain": r[6],
                    "approx_tokens": r[7] or 0,
                    "excerpt": r[8],
                    "parser_tier": r[9] or "Tier 1",
                    "original_filename": r[10] or "",
                    "filename": r[10] or "",
                    "is_indexed": bool(r[11]),
                    "doc_map": r[12],
                    "is_synced": 1,
                    "added_at": r[14] or datetime.datetime.now(datetime.timezone.utc).isoformat(),
                })

            # Mark as synced on PC so future pulls are delta-only
            if pulled_thread_uuids:
                cursor.executemany("UPDATE threads SET is_synced = 1 WHERE uuid = ?", [(u,) for u in pulled_thread_uuids])
            if pulled_msg_uuids:
                cursor.executemany("UPDATE chat_history SET is_synced = 1 WHERE uuid = ?", [(u,) for u in pulled_msg_uuids])
            if pulled_doc_ids:
                cursor.executemany("UPDATE documents SET is_synced = 1 WHERE id = ?", [(i,) for i in pulled_doc_ids])
            self.conn.commit()
            cursor.close()

        return {
            "threads": threads_list,
            "messages": messages_list,
            "documents": docs_list,
            "device_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    def apply_sync_payload(self, payload: Dict[str, Any], memory_engine=None) -> Dict[str, int]:
        """
        Applies incoming synchronization payload pushed from phone.
        Upserts threads, messages, and documents.
        Triggers background ChromaDB embedding for newly synced messages.
        """
        threads_data = payload.get("threads") or []
        messages_data = payload.get("messages") or []
        documents_data = payload.get("documents") or []

        applied_threads = 0
        applied_messages = 0
        applied_docs = 0
        newly_inserted_turns = []

        with self._db_lock:
            cursor = self.conn.cursor()

            # 1. Upsert Threads
            for t in threads_data:
                t_uuid = t.get("uuid") or t.get("id")
                if not t_uuid:
                    continue
                name = t.get("name") or "Untitled Thread"
                summary = t.get("last_summary") or ""
                scratchpad = t.get("last_scratchpad") or ""
                pinned_doc = t.get("pinned_doc_hash")
                pinned_msg = t.get("pinned_message_uuid") or t.get("pinned_message_id")
                active_rag = t.get("active_rag_doc_hash")
                updated_at = t.get("updated_at") or datetime.datetime.now(datetime.timezone.utc).isoformat()
                created_at = t.get("created_at") or updated_at

                cursor.execute("SELECT id FROM threads WHERE uuid = ?", (t_uuid,))
                existing = cursor.fetchone()
                if existing:
                    cursor.execute("""
                        UPDATE threads SET
                            name = ?,
                            last_summary = ?,
                            last_scratchpad = ?,
                            pinned_doc_hash = ?,
                            pinned_message_uuid = ?,
                            active_rag_doc_hash = ?,
                            updated_at = ?,
                            is_synced = 1
                        WHERE uuid = ?
                    """, (name, summary, scratchpad, pinned_doc, str(pinned_msg) if pinned_msg else None, active_rag, updated_at, t_uuid))
                else:
                    cursor.execute("""
                        INSERT INTO threads (uuid, name, last_summary, last_scratchpad, pinned_doc_hash, pinned_message_uuid, active_rag_doc_hash, updated_at, created_at, is_synced)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """, (t_uuid, name, summary, scratchpad, pinned_doc, str(pinned_msg) if pinned_msg else None, active_rag, updated_at, created_at))
                applied_threads += 1

            # 2. Upsert Documents
            for d in documents_data:
                file_hash = d.get("file_hash")
                if not file_hash:
                    continue
                category = d.get("category") or "document"
                location = d.get("location") or ""
                summary = d.get("summary")
                context_prompt = d.get("context_prompt")
                linked_domain = d.get("linked_domain")
                approx_tokens = d.get("approx_tokens") or 0
                excerpt = d.get("excerpt")
                parser_tier = d.get("parser_tier")
                orig_filename = d.get("original_filename") or d.get("filename")
                is_indexed = 1 if d.get("is_indexed") else 0
                doc_map = d.get("doc_map")
                added_at = d.get("added_at") or datetime.datetime.now(datetime.timezone.utc).isoformat()

                cursor.execute("SELECT id FROM documents WHERE file_hash = ?", (file_hash,))
                existing = cursor.fetchone()
                if existing:
                    cursor.execute("""
                        UPDATE documents SET
                            summary = COALESCE(?, summary),
                            context_prompt = COALESCE(?, context_prompt),
                            linked_domain = COALESCE(?, linked_domain),
                            approx_tokens = CASE WHEN ? > 0 THEN ? ELSE approx_tokens END,
                            excerpt = COALESCE(?, excerpt),
                            parser_tier = COALESCE(?, parser_tier),
                            original_filename = COALESCE(?, original_filename),
                            is_indexed = MAX(is_indexed, ?),
                            doc_map = COALESCE(?, doc_map),
                            is_synced = 1
                        WHERE file_hash = ?
                    """, (summary, context_prompt, linked_domain, approx_tokens, approx_tokens, excerpt, parser_tier, orig_filename, is_indexed, doc_map, file_hash))
                else:
                    cursor.execute("""
                        INSERT INTO documents (
                            category, location, summary, context_prompt, linked_domain,
                            file_hash, approx_tokens, excerpt, parser_tier, original_filename,
                            is_indexed, doc_map, is_synced, added_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """, (category, location, summary, context_prompt, linked_domain, file_hash, approx_tokens, excerpt, parser_tier, orig_filename, is_indexed, doc_map, added_at))
                applied_docs += 1

            # 3. Upsert Messages
            for m in messages_data:
                m_uuid = m.get("uuid") or m.get("id")
                if not m_uuid:
                    continue
                thread_uuid = m.get("thread_uuid")
                role = m.get("role") or "user"
                content = m.get("content") or ""
                iso_timestamp = m.get("iso_timestamp") or datetime.datetime.now(datetime.timezone.utc).isoformat()
                domain = m.get("domain")
                vector_id = m.get("vector_id")
                attachments = m.get("attachments")
                att_str = json.dumps(attachments) if attachments else None

                # Resolve thread_id from thread_uuid
                cursor.execute("SELECT id FROM threads WHERE uuid = ?", (thread_uuid,))
                t_row = cursor.fetchone()
                thread_id = t_row[0] if t_row else self.current_thread_id

                cursor.execute("SELECT id FROM chat_history WHERE uuid = ?", (m_uuid,))
                existing = cursor.fetchone()
                if existing:
                    cursor.execute("""
                        UPDATE chat_history SET
                            content = ?,
                            role = ?,
                            iso_timestamp = ?,
                            domain = COALESCE(?, domain),
                            vector_id = COALESCE(?, vector_id),
                            attachments = COALESCE(?, attachments),
                            is_synced = 1
                        WHERE uuid = ?
                    """, (content, role, iso_timestamp, domain, vector_id, att_str, m_uuid))
                else:
                    cursor.execute("""
                        INSERT INTO chat_history (
                            uuid, thread_uuid, thread_id, role, content,
                            iso_timestamp, domain, vector_id, attachments, is_synced
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """, (m_uuid, thread_uuid, thread_id, role, content, iso_timestamp, domain, vector_id, att_str))
                    applied_messages += 1
                    if role in ("user", "assistant"):
                        newly_inserted_turns.append({
                            "uuid": m_uuid,
                            "thread_id": thread_id,
                            "role": role,
                            "content": content,
                            "iso_timestamp": iso_timestamp,
                            "domain": domain or "general",
                        })

            self.conn.commit()
            cursor.close()

        # Trigger background embedding into PC's ChromaDB memory_engine for newly synced phone turns
        if newly_inserted_turns and memory_engine:
            def _bg_embed():
                try:
                    import time
                    from memory_engine import normalize_domain
                    col = getattr(memory_engine, "collection", None)
                    if not col:
                        return
                    for turn in newly_inserted_turns:
                        d = normalize_domain(turn.get("domain") or "general")
                        iso_ts = turn.get("iso_timestamp") or ""
                        try:
                            epoch_ts = datetime.datetime.fromisoformat(
                                iso_ts.replace("Z", "+00:00")
                            ).timestamp()
                        except Exception:
                            epoch_ts = time.time()
                        doc_text = f"{turn['role'].capitalize()}: {turn['content']}"
                        emb = memory_engine._embed_batch([doc_text], is_query=False)
                        if emb:
                            vid = f"synced_{turn['uuid']}"
                            vec = emb[0].tolist() if hasattr(emb[0], "tolist") else list(emb[0])
                            col.add(
                                documents=[doc_text],
                                embeddings=[vec],
                                metadatas=[{
                                    "type": "synced_phone_turn",
                                    "role": turn["role"],
                                    "uuid": turn["uuid"],
                                    "iso_timestamp": iso_ts,
                                    "epoch_timestamp": float(epoch_ts),
                                    "thread_id": turn["thread_id"],
                                    "domain": d,
                                }],
                                ids=[vid],
                            )
                            self.update_vector_id_by_uuid(turn["uuid"], vid)
                except Exception as ex:
                    print(f"⚠️ PC background embedding for synced phone turns failed: {ex}")

            threading.Thread(target=_bg_embed, daemon=True).start()

        return {
            "threads_applied": applied_threads,
            "messages_applied": applied_messages,
            "documents_applied": applied_docs,
            "embeddings_queued": len(newly_inserted_turns),
        }

    def mark_all_synced(
        self,
        thread_uuids: Optional[List[str]] = None,
        message_uuids: Optional[List[str]] = None,
        doc_hashes: Optional[List[str]] = None,
    ):
        """Marks specific items as synced (is_synced = 1)."""
        with self._db_lock:
            cursor = self.conn.cursor()
            if thread_uuids:
                cursor.executemany("UPDATE threads SET is_synced = 1 WHERE uuid = ?", [(u,) for u in thread_uuids])
            if message_uuids:
                cursor.executemany("UPDATE chat_history SET is_synced = 1 WHERE uuid = ?", [(u,) for u in message_uuids])
            if doc_hashes:
                cursor.executemany("UPDATE documents SET is_synced = 1 WHERE file_hash = ?", [(h,) for h in doc_hashes])
            self.conn.commit()
            cursor.close()

    def update_vector_id_by_uuid(self, message_uuid: str, vector_id: str):
        """Update vector_id on chat_history by message UUID."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute("UPDATE chat_history SET vector_id = ? WHERE uuid = ?", (vector_id, message_uuid))
                self.conn.commit()
                cursor.close()
        except Exception as e:
            print(f"⚠️ Failed to update vector_id by UUID {message_uuid}: {e}")

    def get_thread_by_uuid(self, thread_uuid: str) -> Optional[Dict[str, Any]]:
        """Fetch a single thread record by UUID."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute("""
                    SELECT id, uuid, name, last_summary, last_scratchpad, pinned_doc_hash,
                           pinned_message_uuid, active_rag_doc_hash, updated_at, created_at, is_synced
                    FROM threads WHERE uuid = ?
                """, (thread_uuid,))
                row = cursor.fetchone()
                cursor.close()
            if row:
                return {
                    "id": row[0],
                    "uuid": row[1],
                    "name": row[2],
                    "last_summary": row[3],
                    "last_scratchpad": row[4],
                    "pinned_doc_hash": row[5],
                    "pinned_message_uuid": row[6],
                    "active_rag_doc_hash": row[7],
                    "updated_at": row[8],
                    "created_at": row[9],
                    "is_synced": bool(row[10]),
                }
        except Exception as e:
            print(f"⚠️ Failed to fetch thread by uuid: {e}")
        return None

    def get_message_by_uuid(self, message_uuid: str) -> Optional[Dict[str, Any]]:
        """Fetch a single chat turn record by UUID."""
        try:
            with self._db_lock:
                cursor = self.conn.cursor()
                cursor.execute("""
                    SELECT id, uuid, thread_uuid, role, content, iso_timestamp, domain, vector_id, attachments, is_synced
                    FROM chat_history WHERE uuid = ?
                """, (message_uuid,))
                row = cursor.fetchone()
                cursor.close()
            if row:
                att = None
                if row[8]:
                    try: att = json.loads(row[8])
                    except: att = []
                return {
                    "id": row[0],
                    "uuid": row[1],
                    "thread_uuid": row[2],
                    "role": row[3],
                    "content": row[4],
                    "iso_timestamp": row[5],
                    "domain": row[6],
                    "vector_id": row[7],
                    "attachments": att,
                    "is_synced": bool(row[9]),
                }
        except Exception as e:
            print(f"⚠️ Failed to fetch message by uuid: {e}")
        return None

    # -------------------------------------------------------------------------
    # CLEANUP
    # -------------------------------------------------------------------------
    def close(self):
        """Close the SQLite connection gracefully."""
        with self._db_lock:
            if self.conn:
                try:
                    self.conn.close()
                    print("🔌 SQLite connection closed.")
                except Exception:
                    pass
