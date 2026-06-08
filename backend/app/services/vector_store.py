import time
from typing import Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.services.embeddings import embed_texts, embed_query
from app.logger import get_logger, log_event

logger = get_logger("vector_store")

_client: Optional[chromadb.ClientAPI] = None


def get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_or_create_collection(name: str) -> chromadb.Collection:
    client = get_client()
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def add_chunks(
    collection_name: str,
    chunks: list[str],
    metadatas: list[dict],
    ids: list[str],
) -> None:
    start = time.perf_counter()
    collection = get_or_create_collection(collection_name)
    embeddings = embed_texts(chunks)
    collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)
    latency_ms = round((time.perf_counter() - start) * 1000)
    log_event(logger, "chunks_indexed",
              collection=collection_name,
              chunk_count=len(chunks),
              latency_ms=latency_ms)

    # Keep BM25 index in sync
    from app.services.hybrid_search import add_to_index
    add_to_index(collection_name, ids, chunks, metadatas)


def query_collection(collection_name: str, query: str, n_results: int) -> dict:
    collection = get_or_create_collection(collection_name)
    count = collection.count()
    if count == 0:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    start = time.perf_counter()
    actual_n = min(n_results, count)
    embedding = embed_query(query)
    results = collection.query(query_embeddings=[embedding], n_results=actual_n)
    latency_ms = round((time.perf_counter() - start) * 1000)

    distances = results.get("distances", [[]])[0]
    log_event(logger, "retrieval",
              collection=collection_name,
              n_results=actual_n,
              latency_ms=latency_ms,
              top_similarity=round(1 - distances[0], 3) if distances else None)
    return results


def delete_by_filename(collection_name: str, filename: str) -> None:
    collection = get_or_create_collection(collection_name)
    results = collection.get(where={"filename": filename})
    if results["ids"]:
        collection.delete(ids=results["ids"])
        log_event(logger, "chunks_deleted",
                  collection=collection_name,
                  filename=filename,
                  count=len(results["ids"]))

    # Keep BM25 index in sync
    from app.services.hybrid_search import remove_from_index
    remove_from_index(collection_name, filename)


def list_documents(collection_name: str) -> list[str]:
    collection = get_or_create_collection(collection_name)
    results = collection.get(include=["metadatas"])
    seen: set[str] = set()
    filenames: list[str] = []
    for meta in results["metadatas"]:
        fn = meta.get("filename", "unknown")
        if fn not in seen:
            seen.add(fn)
            filenames.append(fn)
    return filenames


def get_collection_count(collection_name: str) -> int:
    collection = get_or_create_collection(collection_name)
    return collection.count()


def list_collections() -> list[str]:
    client = get_client()
    return [c.name for c in client.list_collections()]


def get_sample_text(collection_name: str, filename: str, max_chars: int = 3000) -> str:
    collection = get_or_create_collection(collection_name)
    results = collection.get(where={"filename": filename}, include=["documents"])
    docs = results.get("documents", [])
    combined = " ".join(docs[:5])
    return combined[:max_chars]
