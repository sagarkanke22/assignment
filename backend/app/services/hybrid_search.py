"""
Hybrid search: semantic (ChromaDB cosine) + keyword (BM25) fused with
Reciprocal Rank Fusion (RRF).

Why hybrid?
  - Semantic search finds conceptually related passages even with different wording
  - BM25 is better at exact terms, proper nouns, IDs, and short queries
  - RRF combines both ranking lists without needing score normalisation

Architecture
  - One BM25Okapi index per collection, held in-memory
  - Index is built lazily from ChromaDB on first query, then kept in sync
    as chunks are added/deleted
  - Thread-safety: Python's GIL is sufficient here (single process uvicorn)
"""
import re
from typing import Optional
from rank_bm25 import BM25Okapi
from app.logger import get_logger, log_event

logger = get_logger("hybrid_search")

RRF_K = 60  # standard smoothing constant

# ── In-memory BM25 state ──────────────────────────────────────────────────────
# collection_name -> {"bm25": BM25Okapi, "ids": [str], "docs": [str]}
_indexes: dict[str, dict] = {}


# ── Tokeniser ─────────────────────────────────────────────────────────────────

def _tokenise(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


# ── Index management ─────────────────────────────────────────────────────────

def _get_or_build(collection_name: str) -> Optional[dict]:
    """Return BM25 index for a collection, building from ChromaDB if needed."""
    if collection_name not in _indexes:
        _rebuild_from_chroma(collection_name)
    return _indexes.get(collection_name)


def _rebuild_from_chroma(collection_name: str) -> None:
    """Fetch all documents from ChromaDB and (re)build the BM25 index."""
    from app.services.vector_store import get_or_create_collection

    collection = get_or_create_collection(collection_name)
    result = collection.get(include=["documents", "metadatas"])

    ids: list[str] = result.get("ids", [])
    docs: list[str] = result.get("documents", []) or []
    metas: list[dict] = result.get("metadatas", []) or []

    if not docs:
        return

    tokenised = [_tokenise(d) for d in docs]
    _indexes[collection_name] = {
        "bm25": BM25Okapi(tokenised),
        "ids": ids,
        "docs": docs,
        "metas": metas,
    }
    log_event(logger, "bm25_built", collection=collection_name, doc_count=len(docs))


def add_to_index(collection_name: str, ids: list[str], docs: list[str], metas: list[dict]) -> None:
    """Incrementally extend the BM25 index when new chunks are added."""
    if collection_name not in _indexes:
        # Not loaded yet; it will be built lazily on first query
        return

    idx = _indexes[collection_name]
    idx["ids"].extend(ids)
    idx["docs"].extend(docs)
    idx["metas"].extend(metas)

    tokenised = [_tokenise(d) for d in idx["docs"]]
    idx["bm25"] = BM25Okapi(tokenised)


def remove_from_index(collection_name: str, filename: str) -> None:
    """Remove all chunks for a filename from the BM25 index."""
    if collection_name not in _indexes:
        return

    idx = _indexes[collection_name]
    keep = [i for i, m in enumerate(idx["metas"]) if m.get("filename") != filename]

    if len(keep) == len(idx["ids"]):
        return  # nothing to remove

    idx["ids"]   = [idx["ids"][i]   for i in keep]
    idx["docs"]  = [idx["docs"][i]  for i in keep]
    idx["metas"] = [idx["metas"][i] for i in keep]

    if idx["docs"]:
        idx["bm25"] = BM25Okapi([_tokenise(d) for d in idx["docs"]])
    else:
        del _indexes[collection_name]


def invalidate(collection_name: str) -> None:
    """Force a rebuild on next query (call after bulk deletes)."""
    _indexes.pop(collection_name, None)


# ── Core search ───────────────────────────────────────────────────────────────

def hybrid_search(
    collection_name: str,
    query: str,
    n_results: int,
    semantic_weight: float = 0.7,
) -> list[dict]:
    """
    Return top-n fused results. Each result dict has:
      filename, chunk_index, content, similarity (semantic score),
      bm25_score, rrf_score.

    semantic_weight controls the balance in RRF (0 = keyword only, 1 = semantic only).
    Default 0.7 gives semantic the edge but lets BM25 rescue exact-term matches.
    """
    import time
    from app.services.vector_store import query_collection

    start = time.perf_counter()

    # ── Semantic leg ──────────────────────────────────────────────────────────
    sem_results = query_collection(collection_name, query, n_results * 2)
    sem_docs  = sem_results.get("documents", [[]])[0]
    sem_metas = sem_results.get("metadatas", [[]])[0]
    sem_dists = sem_results.get("distances", [[]])[0]

    # Map doc content → (rank, metadata, distance) for RRF
    sem_ranked: dict[str, tuple[int, dict, float]] = {}
    for rank, (doc, meta, dist) in enumerate(zip(sem_docs, sem_metas, sem_dists)):
        sem_ranked[doc] = (rank, meta, dist)

    # ── Keyword (BM25) leg ────────────────────────────────────────────────────
    bm25_ranked: dict[str, tuple[int, dict, float]] = {}
    idx = _get_or_build(collection_name)
    if idx and idx["docs"]:
        tokens = _tokenise(query)
        scores = idx["bm25"].get_scores(tokens)

        # Sort by BM25 score descending, take top 2×n
        top_n = min(n_results * 2, len(scores))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]

        for rank, i in enumerate(top_indices):
            if scores[i] > 0:
                doc  = idx["docs"][i]
                meta = idx["metas"][i] if i < len(idx["metas"]) else {}
                bm25_ranked[doc] = (rank, meta, float(scores[i]))

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────────
    all_docs = set(sem_ranked) | set(bm25_ranked)
    fused: list[dict] = []

    for doc in all_docs:
        sem_rank = sem_ranked[doc][0] if doc in sem_ranked else len(all_docs)
        kw_rank  = bm25_ranked[doc][0] if doc in bm25_ranked else len(all_docs)

        sem_rrf = semantic_weight       / (RRF_K + sem_rank)
        kw_rrf  = (1 - semantic_weight) / (RRF_K + kw_rank)
        rrf_score = sem_rrf + kw_rrf

        meta = (sem_ranked.get(doc) or bm25_ranked.get(doc))[1]
        dist = sem_ranked[doc][2] if doc in sem_ranked else 1.0
        bm25_score = bm25_ranked[doc][2] if doc in bm25_ranked else 0.0

        fused.append({
            "content":      doc,
            "filename":     meta.get("filename", "unknown"),
            "chunk_index":  meta.get("chunk_index", 0),
            "similarity":   round(1 - dist, 3),
            "bm25_score":   round(bm25_score, 3),
            "rrf_score":    round(rrf_score, 6),
            "in_semantic":  doc in sem_ranked,
            "in_keyword":   doc in bm25_ranked,
        })

    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    results = fused[:n_results]

    latency_ms = round((time.perf_counter() - start) * 1000)
    log_event(logger, "hybrid_search",
              collection=collection_name,
              semantic_hits=len(sem_ranked),
              keyword_hits=len(bm25_ranked),
              fused_total=len(fused),
              returned=len(results),
              latency_ms=latency_ms)

    return results
