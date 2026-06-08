"""
Test fixtures: temp ChromaDB path, mocked LLM, FastAPI test client.
"""
import os

# Must be set before any app module is imported (config.py reads env at module level)
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-used")

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


@pytest.fixture()
def tmp_chroma(tmp_path, monkeypatch):
    """Point ChromaDB to a fresh temp directory per test."""
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))
    # Reset the singleton so the next call creates a new client
    import app.services.vector_store as vs
    vs._client = None
    yield tmp_path
    vs._client = None


@pytest.fixture()
def mock_llm():
    """Stub Anthropic client so tests never hit the real API."""
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="Mocked answer from the document.")]
    mock_response.usage = MagicMock(input_tokens=100, output_tokens=20)

    with patch("app.services.llm._client", None), \
         patch("anthropic.Anthropic") as MockAnthropic:
        instance = MockAnthropic.return_value
        instance.messages.create.return_value = mock_response
        yield instance


@pytest.fixture()
def client(tmp_chroma, mock_llm):
    """FastAPI TestClient with isolated storage and mocked LLM."""
    from main import app
    with TestClient(app) as c:
        yield c


def make_pdf_bytes(text: str = "Hello world. This is a test PDF document.") -> bytes:
    """Return a minimal valid PDF with the given text."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]\n"
        b"/Contents 4 0 R /Resources << /Font << /F1 << /Type /Font "
        b"/Subtype /Type1 /BaseFont /Helvetica >> >> >> >>\nendobj\n"
        b"4 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf 100 700 Td ("
        + text.encode()
        + b") Tj ET\nendstream\nendobj\n"
        b"xref\n0 5\n0000000000 65535 f \n"
        b"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n0\n%%EOF"
    )
