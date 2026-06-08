"""
Document processor: text extraction (with OCR fallback) + smart chunking.

Chunking strategies
───────────────────
• markdown  → MarkdownHeaderTextSplitter (header-aware) then split large sections
• semantic  → sentence-level embedding similarity to find natural break-points
• recursive → RecursiveCharacterTextSplitter (fast fallback)
• auto      → markdown for .md/.rst, semantic for everything else
"""
import io
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import settings
from app.logger import get_logger, log_event

logger = get_logger("doc_processor")

# ── Supported formats ─────────────────────────────────────────────────────────
TEXT_EXTENSIONS  = {".txt", ".md", ".rst"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}
PDF_EXTENSION    = ".pdf"
ALL_EXTENSIONS   = {PDF_EXTENSION} | TEXT_EXTENSIONS | IMAGE_EXTENSIONS


@dataclass
class ExtractionResult:
    text: str
    ocr_used: bool


# ══════════════════════════════════════════════════════════════════════════════
# TEXT EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_text(file_bytes: bytes, filename: str) -> ExtractionResult:
    ext = Path(filename).suffix.lower()
    ocr_used = False

    if ext == PDF_EXTENSION:
        text, ocr_used = _extract_pdf(file_bytes)
    elif ext in TEXT_EXTENSIONS:
        text = file_bytes.decode("utf-8", errors="replace")
    elif ext in IMAGE_EXTENSIONS:
        text = _ocr_image_bytes(file_bytes)
        ocr_used = True
    else:
        raise ValueError(f"Unsupported file type: {ext!r}. Allowed: {sorted(ALL_EXTENSIONS)}")

    log_event(logger, "text_extracted",
              filename=filename,
              file_size_kb=round(len(file_bytes) / 1024, 1),
              char_count=len(text),
              ocr_used=ocr_used)
    return ExtractionResult(text=text, ocr_used=ocr_used)


def _extract_pdf(file_bytes: bytes) -> tuple[str, bool]:
    """
    Extract text from a PDF using PyMuPDF.
    Pages with fewer than `ocr_min_chars_per_page` characters are treated as
    scanned images and re-processed with Tesseract OCR (if available).
    Returns (text, ocr_was_used).
    """
    import fitz  # PyMuPDF

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages: list[str] = []
    ocr_pages = 0

    for page in doc:
        text = page.get_text("text").strip()

        if len(text) < settings.ocr_min_chars_per_page:
            ocr_text = _ocr_pdf_page(page)
            if ocr_text:
                text = ocr_text
                ocr_pages += 1

        if text:
            pages.append(text)

    doc.close()

    if ocr_pages:
        log_event(logger, "ocr_applied", ocr_pages=ocr_pages, total_pages=len(pages))

    return "\n\n".join(pages), ocr_pages > 0


def _ocr_pdf_page(page) -> str:
    """Render a PyMuPDF page to an image, then run Tesseract on it."""
    try:
        import pytesseract
        from PIL import Image

        mat = page.get_pixmap(dpi=200)  # 200 dpi is good for OCR
        img = Image.frombytes("RGB", [mat.width, mat.height], mat.samples)
        return pytesseract.image_to_string(img, lang="eng", config="--psm 6").strip()
    except Exception as exc:
        log_event(logger, "ocr_failed", reason=str(exc))
        return ""


def _ocr_image_bytes(file_bytes: bytes) -> str:
    """Run Tesseract OCR on a raw image file."""
    try:
        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        text = pytesseract.image_to_string(img, lang="eng", config="--psm 6").strip()
        if not text:
            raise ValueError("OCR returned no text from this image")
        return text
    except ImportError:
        raise ValueError(
            "OCR requires Tesseract. Install it with: sudo apt-get install tesseract-ocr"
        )


# ══════════════════════════════════════════════════════════════════════════════
# SMART CHUNKING
# ══════════════════════════════════════════════════════════════════════════════

def chunk_text(
    text: str,
    filename: str,
    strategy: Optional[str] = None,
) -> tuple[list[str], list[dict], list[str]]:
    ext = Path(filename).suffix.lower()
    strategy = strategy or settings.chunking_strategy

    if strategy == "auto":
        strategy = "markdown" if ext in (".md", ".rst") else "semantic"

    if strategy == "markdown":
        chunks = _chunk_markdown(text)
    elif strategy == "semantic":
        chunks = _chunk_semantic(text)
    else:
        chunks = _chunk_recursive(text)

    # Final safety pass: split any chunk still above 2× chunk_size
    chunks = _split_oversized(chunks)
    chunks = [c.strip() for c in chunks if c.strip()]

    metadatas = [
        {"filename": filename, "chunk_index": i, "strategy": strategy}
        for i, _ in enumerate(chunks)
    ]
    ids = [str(uuid.uuid4()) for _ in chunks]

    log_event(logger, "text_chunked",
              filename=filename,
              strategy=strategy,
              chunk_count=len(chunks),
              avg_chunk_len=round(sum(len(c) for c in chunks) / max(len(chunks), 1)))

    return chunks, metadatas, ids


# ── Markdown header-aware chunking ────────────────────────────────────────────

def _chunk_markdown(text: str) -> list[str]:
    from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter  # type: ignore[import]

    headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False)
    sections = splitter.split_text(text)

    # Each section = one semantic unit; split sections that are still too large
    sub_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[str] = []
    for section in sections:
        content = section.page_content.strip()
        if not content:
            continue
        if len(content) <= settings.chunk_size:
            chunks.append(content)
        else:
            chunks.extend(sub_splitter.split_text(content))
    return chunks if chunks else _chunk_recursive(text)


# ── Semantic chunking (embedding-based breakpoints) ───────────────────────────

def _chunk_semantic(text: str) -> list[str]:
    """
    Split text into sentences, embed them, then find breakpoints where
    consecutive cosine distance exceeds the threshold (= topic shift).
    Adjacent sentences between breakpoints are merged into one chunk.
    """
    from app.services.embeddings import embed_texts

    sentences = _split_sentences(text)
    if len(sentences) <= 3:
        return _chunk_recursive(text)

    embeddings = np.array(embed_texts(sentences), dtype="float32")

    # Normalise for cosine distance
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normed = embeddings / norms

    # Cosine distance between consecutive sentence pairs
    distances = 1.0 - np.sum(normed[:-1] * normed[1:], axis=1)

    breakpoints = _find_breakpoints(distances, settings.semantic_breakpoint_threshold)

    # Merge sentences into chunks at each breakpoint
    raw_chunks: list[str] = []
    start = 0
    for bp in breakpoints:
        chunk = " ".join(sentences[start : bp + 1]).strip()
        if chunk:
            raw_chunks.append(chunk)
        start = bp + 1
    tail = " ".join(sentences[start:]).strip()
    if tail:
        raw_chunks.append(tail)

    # Merge micro-chunks (< 200 chars) into their neighbour to avoid
    # single-sentence chunks that are too small for useful retrieval
    MIN_CHUNK_CHARS = 200
    chunks: list[str] = []
    for chunk in raw_chunks:
        if chunks and len(chunk) < MIN_CHUNK_CHARS:
            chunks[-1] = chunks[-1] + " " + chunk
        else:
            chunks.append(chunk)

    return chunks if chunks else _chunk_recursive(text)


def _split_sentences(text: str) -> list[str]:
    """Simple but robust sentence splitter."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Split on sentence boundaries: ". ", "! ", "? ", "\n\n"
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z\"])|(?<=\n)\n+", text)
    sentences = []
    for s in raw:
        s = s.strip()
        if len(s) < 10:
            # Merge tiny fragments with the previous sentence
            if sentences:
                sentences[-1] += " " + s
            else:
                sentences.append(s)
        else:
            sentences.append(s)
    return [s for s in sentences if s]


def _find_breakpoints(distances: np.ndarray, threshold: float) -> list[int]:
    """
    Return indices where a semantic break occurs.
    Uses a dynamic threshold: base threshold + 0.5 × std-dev of distances,
    so it adapts to how "uniform" the document is.
    """
    adaptive = threshold + 0.5 * float(np.std(distances))
    return [i for i, d in enumerate(distances) if d >= adaptive]


# ── Recursive fallback ────────────────────────────────────────────────────────

def _chunk_recursive(text: str) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


# ── Oversized chunk guard ─────────────────────────────────────────────────────

def _split_oversized(chunks: list[str]) -> list[str]:
    """Hard-split any chunk larger than 2 × chunk_size (safety net)."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    max_size = settings.chunk_size * 2
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    result: list[str] = []
    for chunk in chunks:
        if len(chunk) > max_size:
            result.extend(splitter.split_text(chunk))
        else:
            result.append(chunk)
    return result
