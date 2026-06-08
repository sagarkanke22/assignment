from fastapi import APIRouter, HTTPException
from app.models import ChatRequest, ChatResponse
from app.services.vector_store import get_collection_count
from app.services.hybrid_search import hybrid_search
from app.services.llm import ask
from app.services.output_validator import validate
from app.config import settings
from app.logger import get_logger, log_event

logger = get_logger("routes.chat")

router = APIRouter(prefix="/chat", tags=["chat"])

MAX_QUERY_LENGTH = 2000
SIMILARITY_THRESHOLD = 0.25


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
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

    # ── Hybrid retrieval (semantic + BM25 fused with RRF) ────────────────────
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
              sources_above_threshold=len(sources),
              semantic_only=sum(1 for r in sources if r["in_semantic"] and not r["in_keyword"]),
              keyword_only=sum(1 for r in sources if r["in_keyword"] and not r["in_semantic"]),
              both=sum(1 for r in sources if r["in_semantic"] and r["in_keyword"]))

    if not sources:
        return ChatResponse(
            answer="I couldn't find relevant information in the uploaded documents to answer your question. "
                   "Try rephrasing, or check that the right documents are uploaded.",
            sources=[],
            confidence="low",
            is_non_answer=True,
        )

    # ── LLM call ─────────────────────────────────────────────────────────────
    answer = ask(query, sources, request.history)

    # ── Output validation ─────────────────────────────────────────────────────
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
