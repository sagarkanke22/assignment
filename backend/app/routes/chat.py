import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.models import ChatRequest, ChatResponse
from app.services.vector_store import get_collection_count
from app.services.hybrid_search import hybrid_search
from app.services.llm import ask, ask_stream
from app.services.output_validator import validate
from app.config import settings
from app.logger import get_logger, log_event

logger = get_logger("routes.chat")

router = APIRouter(prefix="/chat", tags=["chat"])

MAX_QUERY_LENGTH = 2000
SIMILARITY_THRESHOLD = 0.25


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    query, sources = _retrieve(request)

    if not sources:
        return ChatResponse(
            answer="I couldn't find relevant information in the uploaded documents to answer your question. "
                   "Try rephrasing, or check that the right documents are uploaded.",
            sources=[],
            confidence="low",
            is_non_answer=True,
        )

    answer = ask(query, sources, request.history)
    validation = validate(answer, sources)

    log_event(logger, "chat_completed",
              collection=request.collection_name,
              sources_used=len(sources),
              answer_len=len(answer),
              confidence=validation.confidence,
              faithfulness=validation.faithfulness_score,
              flags=validation.flags)

    return ChatResponse(
        answer=answer,
        sources=sources,
        confidence=validation.confidence,
        faithfulness_score=validation.faithfulness_score,
        is_non_answer=validation.is_non_answer,
        flags=validation.flags,
    )


def _retrieve(request: ChatRequest):
    """Shared retrieval logic for both chat endpoints."""
    query = request.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if len(query) > MAX_QUERY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Message too long (max {MAX_QUERY_LENGTH} characters)",
        )
    if get_collection_count(request.collection_name) == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents found in this collection. Please upload documents first.",
        )

    raw_results = hybrid_search(
        collection_name=request.collection_name,
        query=query,
        n_results=settings.top_k_results,
        semantic_weight=0.7,
    )
    sources = [
        r for r in raw_results
        if r["similarity"] >= SIMILARITY_THRESHOLD or r["bm25_score"] > 0
    ]

    log_event(logger, "retrieval_result",
              collection=request.collection_name,
              total_fused=len(raw_results),
              sources_above_threshold=len(sources))

    return query, sources


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    query, sources = _retrieve(request)

    if not sources:
        _no_info = "I couldn't find relevant information in the uploaded documents to answer your question."

        async def no_sources():
            yield "data: " + json.dumps({"type": "sources", "sources": []}) + "\n\n"
            yield "data: " + json.dumps({"type": "token", "token": _no_info}) + "\n\n"
            yield "data: " + json.dumps({"type": "meta", "confidence": "low", "faithfulness_score": 0.0, "is_non_answer": True, "flags": []}) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

        return StreamingResponse(no_sources(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})

    async def event_stream():
        yield "data: " + json.dumps({"type": "sources", "sources": sources}) + "\n\n"

        full_text = ""
        for token in ask_stream(query, sources, request.history):
            full_text += token
            yield "data: " + json.dumps({"type": "token", "token": token}) + "\n\n"

        validation = validate(full_text, sources)
        log_event(logger, "chat_completed",
                  collection=request.collection_name,
                  sources_used=len(sources),
                  answer_len=len(full_text),
                  confidence=validation.confidence,
                  faithfulness=validation.faithfulness_score,
                  flags=validation.flags)

        yield "data: " + json.dumps({"type": "meta", "confidence": validation.confidence, "faithfulness_score": validation.faithfulness_score, "is_non_answer": validation.is_non_answer, "flags": validation.flags}) + "\n\n"
        yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})
