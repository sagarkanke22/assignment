"""
Output validation for LLM responses.

Three checks run after every LLM call:

1. Non-answer detection
   Pattern-match the response for "I don't know / not in context" phrases.
   These indicate the retrieval failed, not a hallucination risk — we surface
   them differently in the UI.

2. Faithfulness scoring
   Split the answer into sentences, embed each, then measure cosine similarity
   against the source chunks. A high average similarity means the answer stays
   grounded; a low score suggests the model may have drifted beyond the context.
   This is a lightweight proxy for faithfulness — not a guarantee.

3. Confidence level
   Combines retrieval quality (average source similarity, BM25 overlap) with
   the faithfulness score into a single LOW / MEDIUM / HIGH signal.
"""
import re
import numpy as np
from dataclasses import dataclass
from app.logger import get_logger, log_event

logger = get_logger("output_validator")

# ── Patterns that indicate the LLM refused to answer from context ─────────────
_NON_ANSWER_PATTERNS = [
    r"i (don't|do not|cannot|can't) (find|see|locate|answer)",
    r"(not|isn't|is not) (mentioned|covered|discussed|found|present|available) in",
    r"(the |this )?(document|context|provided (text|material|content)) (does not|doesn't|do not|don't) (contain|include|mention|discuss|address)",
    r"(no|not enough) (relevant |sufficient )?(information|context|detail|data)",
    r"(outside|beyond) (the |my )?(scope|context|documents|provided)",
    r"based on (the |my )?(provided |available )?(context|documents|information),\s*(i cannot|i don't|there is no)",
]
_NON_ANSWER_RE = re.compile(
    "|".join(_NON_ANSWER_PATTERNS),
    re.IGNORECASE,
)


@dataclass
class ValidationResult:
    is_non_answer: bool           # LLM said "can't find in context"
    faithfulness_score: float     # 0-1, how grounded the answer is
    confidence: str               # "high" | "medium" | "low"
    flags: list[str]              # human-readable warnings


def validate(answer: str, sources: list[dict]) -> ValidationResult:
    """Run all checks and return a ValidationResult."""
    flags: list[str] = []

    # ── 1. Non-answer detection ───────────────────────────────────────────────
    is_non_answer = bool(_NON_ANSWER_RE.search(answer))

    # ── 2. Faithfulness scoring ───────────────────────────────────────────────
    faithfulness = _faithfulness_score(answer, sources)

    if faithfulness < 0.25:
        flags.append("low_faithfulness")
    if len(answer.strip()) < 20:
        flags.append("very_short_answer")

    # ── 3. Confidence level ───────────────────────────────────────────────────
    avg_similarity = (
        sum(s.get("similarity", 0) for s in sources) / len(sources)
        if sources else 0.0
    )
    both_legs = sum(1 for s in sources if s.get("in_semantic") and s.get("in_keyword"))

    confidence = _compute_confidence(
        faithfulness=faithfulness,
        avg_similarity=avg_similarity,
        both_legs=both_legs,
        source_count=len(sources),
        is_non_answer=is_non_answer,
    )

    log_event(logger, "output_validated",
              is_non_answer=is_non_answer,
              faithfulness=round(faithfulness, 3),
              confidence=confidence,
              flags=flags,
              avg_similarity=round(avg_similarity, 3))

    return ValidationResult(
        is_non_answer=is_non_answer,
        faithfulness_score=round(faithfulness, 3),
        confidence=confidence,
        flags=flags,
    )


# ── Faithfulness scorer ───────────────────────────────────────────────────────

def _faithfulness_score(answer: str, sources: list[dict]) -> float:
    """
    Split answer into sentences, embed each, compare against source embeddings.
    Returns the mean of per-sentence max-similarity scores.
    """
    if not sources or not answer.strip():
        return 0.0

    from app.services.embeddings import embed_texts

    sentences = _split_sentences(answer)
    if not sentences:
        return 0.0

    source_texts = [s.get("content", "") for s in sources if s.get("content")]
    if not source_texts:
        return 0.0

    # Embed everything in one batch
    all_texts  = sentences + source_texts
    all_embeds = np.array(embed_texts(all_texts), dtype="float32")

    # Normalise
    norms = np.linalg.norm(all_embeds, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normed = all_embeds / norms

    sent_vecs   = normed[: len(sentences)]
    source_vecs = normed[len(sentences):]

    # For each answer sentence, find the most similar source chunk
    sim_matrix = sent_vecs @ source_vecs.T          # (n_sent, n_sources)
    max_sims   = sim_matrix.max(axis=1)             # best match per sentence

    return float(max_sims.mean())


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw if len(s.strip()) > 15]


# ── Confidence level ──────────────────────────────────────────────────────────

def _compute_confidence(
    faithfulness: float,
    avg_similarity: float,
    both_legs: int,
    source_count: int,
    is_non_answer: bool,
) -> str:
    if is_non_answer or source_count == 0:
        return "low"

    score = (
        faithfulness    * 0.50 +   # strongest signal
        avg_similarity  * 0.30 +   # retrieval quality
        min(both_legs / max(source_count, 1), 1.0) * 0.20  # hybrid coverage
    )

    if score >= 0.55:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"
