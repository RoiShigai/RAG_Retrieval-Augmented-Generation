import sqlite3
import sqlite_vec
import struct

def serialize_f32(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)

# 1. Setup sqlite-vec in your existing rag.db
conn = sqlite3.connect("rag_200k.db")
conn.enable_load_extension(True)
sqlite_vec.load(conn)
conn.enable_load_extension(False)

# Create vec0 table linked via SQLite's built-in rowid on `chunks`
conn.execute("""
    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_embeddings USING vec0(
        embedding float[768] distance_metric=cosine
    )
""")

# 2. Vector Search Helper
def vector_search(query_embedding: list[float], top_k: int = 30) -> list[str]:
    rows = conn.execute(
        """
        SELECT c.chunk_id
        FROM chunk_embeddings v
        JOIN chunks c ON c.rowid = v.rowid
        WHERE v.embedding MATCH ?
          AND k = ?
        ORDER BY v.distance
        """,
        (serialize_f32(query_embedding), top_k),
    ).fetchall()
    return [r[0] for r in rows]

# 3. Hybrid Search with Reciprocal Rank Fusion (RRF)
def hybrid_search(user_query: str, query_embedding: list[float], top_k: int = 10, rrf_k: int = 60):
    # Fetch top 30 from each retriever to give RRF enough overlap
    bm25_hits = bm25_search(user_query, top_k=30)  # From previous Tantivy step
    bm25_ids = [hit["chunk_id"] for hit in bm25_hits]
    vec_ids = vector_search(query_embedding, top_k=30)

    rrf_scores: dict[str, float] = {}

    for rank, cid in enumerate(bm25_ids, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    for rank, cid in enumerate(vec_ids, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    # Sort by highest fused score
    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
    if not top_ids:
        return []

    placeholders = ",".join("?" * len(top_ids))
    rows = conn.execute(
        f"SELECT chunk_id, doc_path, raw_content FROM chunks WHERE chunk_id IN ({placeholders})",
        top_ids,
    ).fetchall()
    row_map = {r[0]: r for r in rows}

    return [
        {
            "chunk_id": cid,
            "rrf_score": rrf_scores[cid],
            "doc_path": row_map[cid][1],
            "content": row_map[cid][2],
        }
        for cid in top_ids
        if cid in row_map
    ]

