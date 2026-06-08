import re
import time
from typing import Optional
import anthropic
from app.config import settings
from app.models import ChatMessage
from app.logger import get_logger, log_event

logger = get_logger("llm")

_client: Optional[anthropic.Anthropic] = None

SYSTEM_PROMPT = """You are a helpful document assistant. Answer questions based strictly on the provided document context.

Rules:
- Only use information from the provided context to answer questions
- If the context doesn't contain enough information to answer, say so clearly — do not guess
- Cite which document(s) your answer comes from when relevant
- Be concise and accurate
- Do not make up or infer information not present in the context"""

SUGGEST_PROMPT = """You are given excerpts from a document. Generate exactly 3 concise, specific questions a user might want to ask about this document.

Return ONLY a JSON array of 3 strings, no other text. Example:
["What is X?", "How does Y work?", "What are the requirements for Z?"]"""


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return _client


def build_context_block(sources: list[dict]) -> str:
    parts = []
    for i, source in enumerate(sources, 1):
        filename = source.get("filename", "unknown")
        content = source.get("content", "")
        parts.append(f"[Source {i} — {filename}]\n{content}")
    return "\n\n---\n\n".join(parts)


def ask_stream(query: str, sources: list[dict], history: list[ChatMessage]):
    """Yields text tokens from a streaming Claude response."""
    client = get_client()
    context = build_context_block(sources)

    messages = []
    for msg in history[-10:]:
        messages.append({"role": msg.role, "content": msg.content})

    user_content = f"Context from documents:\n\n{context}\n\n---\n\nQuestion: {query}"
    messages.append({"role": "user", "content": user_content})

    start = time.perf_counter()

    with client.messages.stream(
        model=settings.claude_model,
        max_tokens=settings.max_tokens,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text
        final = stream.get_final_message()

    latency_ms = round((time.perf_counter() - start) * 1000)
    log_event(logger, "llm_call_stream",
              model=settings.claude_model,
              input_tokens=final.usage.input_tokens,
              output_tokens=final.usage.output_tokens,
              latency_ms=latency_ms,
              sources_used=len(sources))


def ask(query: str, sources: list[dict], history: list[ChatMessage]) -> str:
    client = get_client()
    context = build_context_block(sources)

    messages = []
    for msg in history[-10:]:
        messages.append({"role": msg.role, "content": msg.content})

    user_content = f"Context from documents:\n\n{context}\n\n---\n\nQuestion: {query}"
    messages.append({"role": "user", "content": user_content})

    start = time.perf_counter()
    response = client.messages.create(
        model=settings.claude_model,
        max_tokens=settings.max_tokens,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    latency_ms = round((time.perf_counter() - start) * 1000)

    log_event(logger, "llm_call",
              model=settings.claude_model,
              input_tokens=response.usage.input_tokens,
              output_tokens=response.usage.output_tokens,
              latency_ms=latency_ms,
              sources_used=len(sources))

    return response.content[0].text


def suggest_questions(text_sample: str) -> list[str]:
    import json
    client = get_client()
    response = client.messages.create(
        model=settings.claude_model,
        max_tokens=256,
        system=SUGGEST_PROMPT,
        messages=[{"role": "user", "content": f"Document excerpt:\n\n{text_sample[:3000]}"}],
    )
    raw = response.content[0].text.strip()
    # Strip markdown code fences if present: ```json\n[...]\n```
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    try:
        result = json.loads(raw.strip())
        if isinstance(result, list):
            return [str(q) for q in result[:3]]
    except Exception:
        log_event(logger, "suggest_questions_parse_failed", raw=raw[:100])
    return []


