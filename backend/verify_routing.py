# verify_routing.py — Domain classification diagnostic for OSIA v1
#
# What it does:
#   1. Loads seed phrases from domain_seeds.json
#   2. Embeds all seed phrases using nomic-embed-text-v1.5
#   3. Reads all entries from the general_chat ChromaDB collection
#   4. For each entry, runs Multi-vector Semantic Max against the seed set
#   5. Logs every classification decision to a timestamped log file
#   6. Prints a summary breakdown of how entries would be reclassified
#
# IMPORTANT: This does NOT move any data — it's a read-only diagnostic.
#
# Usage: python backend/verify_routing.py
# Run from project root (osia v0/)

import os
import sys
import json
import time
import numpy as np
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, "database", "vector_store")
SQL_DB_PATH = os.path.join(PROJECT_ROOT, "database", "osia_ledger.db")
SEEDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "domain_seeds.json")
LOG_DIR = os.path.join(PROJECT_ROOT, "database")

DOMAINS = ["general_chat", "coding", "creative", "user_facts", "studies", "tool_calls"]

# Absolute minimum threshold to qualify for any non-fallback domain
ABSOLUTE_THRESHOLD = 0.60
# Margin under which two domains are considered tied
TIE_GAP_MARGIN = 0.02


def load_seeds():
    """Load seed phrases from domain_seeds.json."""
    with open(SEEDS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Filter out the _info key
    return {k: v for k, v in data.items() if k in DOMAINS}


def embed_texts(texts, is_query=False):
    """Embed a list of texts using the KoboldCPP Embedder API."""
    import urllib.request
    import json
    
    prefix = "search_query: " if is_query else "search_document: "
    prefixed = [prefix + t[:1000] for t in texts]
    embeddings = []
    
    url = "http://127.0.0.1:5003/v1/embeddings"
    headers = {'Content-Type': 'application/json'}
    
    for t in prefixed:
        data = json.dumps({"input": t}).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req) as response:
                resp_data = json.loads(response.read().decode())
                embeddings.append(np.array(resp_data["data"][0]["embedding"]))
        except Exception as e:
            print(f"⚠️ Embedder API failed: {e}")
            
    return embeddings

def multi_vector_semantic_max(query_embedding, seed_embeddings_by_domain):
    """
    Multi-vector Semantic Max: compare query against every seed vector,
    return max similarity score per domain.
    
    Returns: dict of {domain: max_similarity_score}
    """
    scores = {}
    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return {d: 0.0 for d in seed_embeddings_by_domain}

    for domain, seed_embs in seed_embeddings_by_domain.items():
        max_sim = -1.0
        for seed_emb in seed_embs:
            seed_norm = np.linalg.norm(seed_emb)
            if seed_norm == 0:
                continue
            sim = float(np.dot(query_embedding, seed_emb) / (query_norm * seed_norm))
            if sim > max_sim:
                max_sim = sim
        scores[domain] = max(0.0, max_sim)

    return scores


def classify_entry(scores):
    """
    Given per-domain scores, return a list of 1 or 2 chosen domains.
    - Absolute minimum threshold = 0.55
    - If < 0.55: fall back to personal or general_chat (whichever is higher)
    - Tie breaking gap = 0.05
    - Max domains written to = 2
    """
    if not scores:
        return ["general_chat"]

    sorted_domains = sorted(scores.items(), key=lambda x: -x[1])
    best_domain, best_score = sorted_domains[0]

    # Fallback if the absolute maximum is below the threshold
    if best_score < ABSOLUTE_THRESHOLD:
        pg_scores = {d: scores.get(d, 0.0) for d in ["user_facts", "general_chat"]}
        best_pg = max(pg_scores.keys(), key=lambda k: pg_scores[k])
        return [best_pg]

    results = [best_domain]

    # Check for near-ties that also clear the threshold
    if len(sorted_domains) > 1:
        second_domain, second_score = sorted_domains[1]
        if second_score >= ABSOLUTE_THRESHOLD and (best_score - second_score) < TIE_GAP_MARGIN:
            results.append(second_domain)

    return results


def main():
    print("\n🔍 OSIA v1 — Domain Classification Diagnostic")
    print(f"   Vector store: {DB_PATH}")
    print(f"   Seeds file:   {SEEDS_PATH}")

    # -------------------------------------------------------------------------
    # 1. Load seeds
    # -------------------------------------------------------------------------
    print("\n📂 Loading seed phrases...")
    seeds = load_seeds()
    total_seeds = sum(len(v) for v in seeds.values())
    for domain, phrases in seeds.items():
        print(f"   {domain}: {len(phrases)} phrases")
    print(f"   Total: {total_seeds} seed phrases")

    if total_seeds == 0:
        print("\n❌ No seed phrases found. Fill in domain_seeds.json first.")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # 2. Boot embedding model via KoboldCPP
    # -------------------------------------------------------------------------
    print("\n🧠 Booting embedding model (Qwen3 Embedder via KoboldCPP)...")
    sys.path.append(os.path.join(PROJECT_ROOT, "backend"))
    try:
        from kobold_manager import ensure_model_running
        ensure_model_running("Embedder")
    except ImportError:
        print("⚠️ Could not import kobold_manager, assuming Embedder is already running on port 5003.")

    # -------------------------------------------------------------------------
    # 3. Embed all seed phrases
    # -------------------------------------------------------------------------
    print("\n📐 Embedding seed phrases...")
    seed_embeddings = {}
    for domain, phrases in seeds.items():
        seed_embeddings[domain] = embed_texts(phrases, is_query=False)
        print(f"   ✅ {domain}: {len(seed_embeddings[domain])} vectors")

    # -------------------------------------------------------------------------
    # 4. Load user prompts from SQLite and embed them (Vector A)
    # -------------------------------------------------------------------------
    print("\n📦 Loading and embedding user prompts from SQLite (Vector A)...")
    import sqlite3
    import collections

    conn = sqlite3.connect(SQL_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM chat_history ORDER BY iso_timestamp ASC, id ASC")
    rows = cursor.fetchall()

    # Group by iso_timestamp
    turns = collections.defaultdict(lambda: {"user": "", "domain": "unknown"})
    for r in rows:
        ts = r["iso_timestamp"]
        role = r["role"]
        if role == "user":
            turns[ts]["user"] = r["content"] or ""
            turns[ts]["domain"] = r["domain"]
            
    conn.close()

    valid_turns = [data for ts, data in turns.items() if data["user"].strip()]
    
    all_ids = list(range(len(valid_turns)))
    all_docs = [data["user"] for data in valid_turns]
    
    print(f"   📊 Found {len(all_docs)} user prompts to evaluate.")
    print(f"   📐 Embedding user prompts dynamically (this may take a moment)...")
    
    all_embeddings = embed_texts(all_docs, is_query=True)
    print(f"   ✅ Embedded {len(all_embeddings)} user prompts.")

    # -------------------------------------------------------------------------
    # 5. Classify each entry and log results
    # -------------------------------------------------------------------------
    print("\n🏷️  Classifying entries...")

    # Prepare log file
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"classification_log_{timestamp_str}.txt")
    os.makedirs(LOG_DIR, exist_ok=True)

    domain_counts = {d: 0 for d in DOMAINS}
    classifications = []

    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"OSIA v1 Domain Classification Log\n")
        log.write(f"Generated: {datetime.now().isoformat()}\n")
        log.write(f"Threshold: {ABSOLUTE_THRESHOLD} (Tie gap: {TIE_GAP_MARGIN})\n")
        log.write(f"Total entries: {len(all_docs)}\n")
        log.write(f"{'='*80}\n\n")

        for i, (doc_id, doc_text, doc_emb) in enumerate(zip(all_ids, all_docs, all_embeddings)):
            query_emb = np.array(doc_emb)
            scores = multi_vector_semantic_max(query_emb, seed_embeddings)
            chosen_domains = classify_entry(scores)
            for d in chosen_domains:
                domain_counts[d] += 1
            
            chosen_domain_str = ", ".join(chosen_domains)

            # Extract a preview of the user prompt (first 150 chars)
            preview = str(doc_text)[:150].replace("\n", " ").strip()

            # Log every decision
            scores_str = " | ".join([f"{d}: {s:.3f}" for d, s in sorted(scores.items(), key=lambda x: -x[1])])
            log.write(f"[{i+1}/{len(all_docs)}] ID: {doc_id}\n")
            log.write(f"  Preview: {preview}\n")
            log.write(f"  Scores:  {scores_str}\n")
            log.write(f"  → Domain: {chosen_domain_str}\n\n")

            if (i + 1) % 50 == 0:
                print(f"   ... classified {i+1}/{len(all_docs)}")

        # Summary
        log.write(f"\n{'='*80}\n")
        log.write(f"SUMMARY\n")
        log.write(f"{'='*80}\n\n")
        for domain in DOMAINS:
            count = domain_counts[domain]
            pct = (count / len(all_docs) * 100) if len(all_docs) > 0 else 0
            log.write(f"  {domain:20s}: {count:5d} ({pct:.1f}%)\n")

    # -------------------------------------------------------------------------
    # 6. Print summary
    # -------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  Classification Summary ({len(all_docs)} entries)")
    print(f"{'='*60}")
    for domain in DOMAINS:
        count = domain_counts[domain]
        pct = (count / len(all_docs) * 100) if len(all_docs) > 0 else 0
        bar = "█" * int(pct / 2)
        print(f"  {domain:20s}: {count:5d} ({pct:5.1f}%) {bar}")

    print(f"\n📄 Full log written to: {log_path}")
    print(f"\n⚠️  This was a READ-ONLY diagnostic. No data was moved.")
    print(f"   Review the log and adjust domain_seeds.json as needed.")


if __name__ == "__main__":
    main()
