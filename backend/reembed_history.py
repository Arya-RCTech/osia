import os
import sqlite3
import datetime
import shutil
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SQL_DB_PATH = os.path.join(PROJECT_ROOT, "database", "osia_ledger.db")
CHROMA_PATH = os.path.join(PROJECT_ROOT, "database", "vector_store")

def main():
    print("🔄 Starting Vector Store Re-embedding Process (Qwen3-Embedding-0.6B INT8 ONNX)")

    # 1. Preload ONNX Embedder via MemoryEngine
    import sys
    sys.path.append(os.path.join(PROJECT_ROOT, "backend"))
    from memory_engine import MemoryEngine

    # 2. Delete old ChromaDB completely
    if os.path.exists(CHROMA_PATH):
        print(f"🗑️ Deleting old vector store at {CHROMA_PATH} due to dimension mismatch...")
        shutil.rmtree(CHROMA_PATH)

    # 3. Initialize new MemoryEngine (uses cached in-process ONNX Runtime)
    memory = MemoryEngine(db_path=CHROMA_PATH)
    memory.preload()
    
    # 4. Fetch all turns from SQLite grouped by iso_timestamp
    print("📦 Reading chat history from SQLite...")
    conn = sqlite3.connect(SQL_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # We want to reconstruct the pairs. Since they share iso_timestamp, we group by it.
    cursor.execute("SELECT * FROM chat_history ORDER BY id ASC")
    rows = cursor.fetchall()
    
    turns = {}
    for r in rows:
        ts = r["iso_timestamp"]
        if ts not in turns:
            turns[ts] = {"user": "", "assistant": "", "system_note": "", "thread_id": r["thread_id"], "domain": r["domain"], "epoch_timestamp": 0, "user_row_id": None}
            # Convert ISO to epoch
            try:
                dt = datetime.datetime.fromisoformat(ts)
                turns[ts]["epoch_timestamp"] = dt.timestamp()
            except Exception:
                turns[ts]["epoch_timestamp"] = time.time()
                
        role = r["role"]
        content = r["content"] or ""
        turns[ts][role] = content
        
        # Save the row ID of the user message so we can backfill vector_id
        if role == "user":
            turns[ts]["user_row_id"] = r["id"]
            if r["domain"]:
                turns[ts]["domain"] = r["domain"]
                
    total_turns = len(turns)
    print(f"📊 Found {total_turns} complete conversation turns.")
    
    # 5. Re-embed
    print("📐 Re-embedding into ChromaDB...")
    success_count = 0
    for i, (ts, turn) in enumerate(turns.items()):
        domain = turn["domain"] or "general_chat"
        # Use memory_engine.py's native function which embeds via KoboldCPP
        vector_id = memory.save_to_vector_db(
            user_msg=turn["user"],
            ai_msg=turn["assistant"],
            internal_note=turn["system_note"],
            timestamp=turn["epoch_timestamp"],
            thread_id=turn["thread_id"],
            domain=domain
        )
        
        if vector_id and turn["user_row_id"]:
            # Backfill
            cursor.execute("UPDATE chat_history SET vector_id = ? WHERE id = ?", (vector_id, turn["user_row_id"]))
            cursor.execute("UPDATE chat_history SET vector_id = ? WHERE iso_timestamp = ? AND role = 'assistant'", (vector_id, ts))
            success_count += 1
            
        if (i + 1) % 50 == 0:
            print(f"   ... embedded {i+1}/{total_turns}")
            conn.commit()
            
    conn.commit()
    conn.close()
    
    print(f"\n🎉 Done! Successfully re-embedded {success_count} turns into Qwen3 space.")

if __name__ == "__main__":
    main()
