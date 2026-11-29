# migrate_v1.py — One-time migration script for OSIA v0 → v1
#
# What it does:
#   1. Creates the database/ directory structure
#   2. Moves my_chat_history.db → database/osia_ledger.db
#   3. Moves my_local_memory_db/ → database/vector_store/
#   4. Runs ALTER TABLE to add domain + vector_id columns to chat_history
#   5. Creates indexes on key columns
#   6. Creates the documents table
#   7. Renames the ChromaDB collection user_context_memory → general_chat
#   8. Backfills existing chat_history rows with domain = 'general_chat'
#   9. Creates empty collections for the remaining 5 domains
#
# Usage: python backend/migrate_v1.py
# Run from project root (osia v0/)

import os
import sys
import shutil
import sqlite3

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_SQLITE = os.path.join(PROJECT_ROOT, "my_chat_history.db")
OLD_CHROMA = os.path.join(PROJECT_ROOT, "my_local_memory_db")
NEW_DB_DIR = os.path.join(PROJECT_ROOT, "database")
NEW_SQLITE = os.path.join(NEW_DB_DIR, "osia_ledger.db")
NEW_CHROMA = os.path.join(NEW_DB_DIR, "vector_store")

DOMAINS = ["general_chat", "coding", "creative", "personal", "factual", "studies"]


def step(n, msg):
    print(f"\n{'='*60}")
    print(f"  Step {n}: {msg}")
    print(f"{'='*60}")


def migrate():
    # -------------------------------------------------------------------------
    # Step 1: Create database/ directory
    # -------------------------------------------------------------------------
    step(1, "Creating database/ directory")
    os.makedirs(NEW_DB_DIR, exist_ok=True)
    print(f"  ✅ {NEW_DB_DIR}")

    # -------------------------------------------------------------------------
    # Step 2: Move SQLite
    # -------------------------------------------------------------------------
    step(2, "Moving SQLite database")
    if os.path.exists(NEW_SQLITE):
        print(f"  ⚠️  {NEW_SQLITE} already exists — skipping move.")
    elif os.path.exists(OLD_SQLITE):
        shutil.move(OLD_SQLITE, NEW_SQLITE)
        print(f"  ✅ {OLD_SQLITE} → {NEW_SQLITE}")
    else:
        print(f"  ⚠️  {OLD_SQLITE} not found — will be created fresh on next boot.")

    # -------------------------------------------------------------------------
    # Step 3: Move ChromaDB
    # -------------------------------------------------------------------------
    step(3, "Moving ChromaDB vector store")
    if os.path.exists(NEW_CHROMA):
        print(f"  ⚠️  {NEW_CHROMA} already exists — skipping move.")
    elif os.path.exists(OLD_CHROMA):
        shutil.move(OLD_CHROMA, NEW_CHROMA)
        print(f"  ✅ {OLD_CHROMA} → {NEW_CHROMA}")
    else:
        print(f"  ⚠️  {OLD_CHROMA} not found — will be created fresh on next boot.")

    # -------------------------------------------------------------------------
    # Step 4: ALTER TABLE — add domain + vector_id columns
    # -------------------------------------------------------------------------
    step(4, "Altering chat_history table (adding domain, vector_id columns)")
    if not os.path.exists(NEW_SQLITE):
        print("  ❌ SQLite database not found at new path. Cannot alter.")
        return False

    conn = sqlite3.connect(NEW_SQLITE)
    cursor = conn.cursor()

    # Check if columns already exist (idempotent)
    cursor.execute("PRAGMA table_info(chat_history)")
    existing_cols = {row[1] for row in cursor.fetchall()}

    if "domain" not in existing_cols:
        cursor.execute("ALTER TABLE chat_history ADD COLUMN domain TEXT DEFAULT NULL")
        print("  ✅ Added column: domain")
    else:
        print("  ⚠️  Column 'domain' already exists — skipping.")

    if "vector_id" not in existing_cols:
        cursor.execute("ALTER TABLE chat_history ADD COLUMN vector_id TEXT DEFAULT NULL")
        print("  ✅ Added column: vector_id")
    else:
        print("  ⚠️  Column 'vector_id' already exists — skipping.")

    conn.commit()

    # -------------------------------------------------------------------------
    # Step 5: Create indexes
    # -------------------------------------------------------------------------
    step(5, "Creating indexes")
    indexes = [
        ("idx_chat_domain", "chat_history(domain)"),
        ("idx_chat_timestamp", "chat_history(iso_timestamp)"),
        ("idx_chat_thread", "chat_history(thread_id)"),
        ("idx_chat_vector_id", "chat_history(vector_id)"),
    ]
    for idx_name, idx_def in indexes:
        cursor.execute(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {idx_def}")
        print(f"  ✅ Index: {idx_name}")
    conn.commit()

    # -------------------------------------------------------------------------
    # Step 6: Create documents table
    # -------------------------------------------------------------------------
    step(6, "Creating documents table")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            location TEXT NOT NULL,
            summary TEXT,
            context_prompt TEXT DEFAULT NULL,
            linked_domain TEXT,
            added_at TEXT DEFAULT (datetime('now', 'utc'))
        )
    """)
    conn.commit()
    print("  ✅ documents table ready.")

    # -------------------------------------------------------------------------
    # Step 7: Rename ChromaDB collection
    # -------------------------------------------------------------------------
    step(7, "Renaming ChromaDB collection: user_context_memory → general_chat")
    if os.path.exists(NEW_CHROMA):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=NEW_CHROMA)

            # Check if old collection exists
            existing_collections = [c.name for c in client.list_collections()]
            print(f"  📋 Existing collections: {existing_collections}")

            if "user_context_memory" in existing_collections:
                old_collection = client.get_collection("user_context_memory")
                count = old_collection.count()
                print(f"  📊 Found {count} entries in user_context_memory")

                if "general_chat" not in existing_collections:
                    old_collection.modify(name="general_chat")
                    print("  ✅ Renamed user_context_memory → general_chat")
                else:
                    print("  ⚠️  general_chat already exists — skipping rename.")
            elif "general_chat" in existing_collections:
                print("  ⚠️  user_context_memory not found but general_chat exists — already migrated.")
            else:
                print("  ⚠️  No existing collections found — fresh start.")

        except Exception as e:
            print(f"  ❌ ChromaDB migration failed: {e}")
    else:
        print("  ⚠️  Vector store not found — will be created fresh on next boot.")

    # -------------------------------------------------------------------------
    # Step 8: Backfill domain on existing rows
    # -------------------------------------------------------------------------
    step(8, "Backfilling domain='general_chat' on existing chat_history rows")
    cursor.execute(
        "UPDATE chat_history SET domain = 'general_chat' "
        "WHERE domain IS NULL AND role IN ('user', 'assistant')"
    )
    updated = cursor.rowcount
    conn.commit()
    print(f"  ✅ Updated {updated} rows with domain='general_chat'")

    # -------------------------------------------------------------------------
    # Step 9: Create empty domain collections
    # -------------------------------------------------------------------------
    step(9, "Creating empty domain collections for remaining domains")
    if os.path.exists(NEW_CHROMA):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=NEW_CHROMA)
            for domain in DOMAINS:
                client.get_or_create_collection(
                    name=domain,
                    metadata={"hnsw:space": "cosine"},
                )
                print(f"  ✅ Collection ready: {domain}")
        except Exception as e:
            print(f"  ❌ Failed to create domain collections: {e}")

    conn.close()

    print(f"\n{'='*60}")
    print("  🎉 Migration complete!")
    print(f"{'='*60}")
    print(f"\n  SQLite:  {NEW_SQLITE}")
    print(f"  Chroma:  {NEW_CHROMA}")
    print(f"\n  You can now boot the app normally.")
    return True


if __name__ == "__main__":
    print("\n🔄 OSIA v0 → v1 Migration Script")
    print(f"   Project root: {PROJECT_ROOT}")

    confirm = input("\n⚠️  This will move and modify your databases. Continue? (y/n): ").strip().lower()
    if confirm != "y":
        print("Aborted.")
        sys.exit(0)

    success = migrate()
    sys.exit(0 if success else 1)
