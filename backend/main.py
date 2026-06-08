import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import documents, chat
from app.middleware import LoggingMiddleware
from app.services.vector_store import list_collections, get_collection_count
from app.config import settings

START_TIME = time.time()

app = FastAPI(title="Chat With Your Docs", version="1.0.0")

app.add_middleware(LoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health")
async def health():
    collections = list_collections()
    total_chunks = sum(get_collection_count(c) for c in collections)
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - START_TIME),
        "config": {
            "model": settings.claude_model,
            "embedding_model": settings.embedding_model,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": settings.top_k_results,
        },
        "vector_store": {
            "collections": len(collections),
            "total_chunks": total_chunks,
        },
    }
