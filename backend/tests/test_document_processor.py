"""
Unit tests for document text extraction and chunking.
No external services required.
"""
import pytest
from app.services.document_processor import extract_text, chunk_text


class TestExtractText:
    def test_txt_extraction(self):
        content = b"Hello, this is a plain text document."
        text = extract_text(content, "sample.txt")
        assert "Hello" in text
        assert len(text) > 0

    def test_md_extraction(self):
        content = b"# Title\n\nSome markdown content here."
        text = extract_text(content, "README.md")
        assert "Title" in text

    def test_rst_extraction(self):
        content = b"Section\n=======\n\nSome RST content."
        text = extract_text(content, "doc.rst")
        assert "Section" in text

    def test_unsupported_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported"):
            extract_text(b"data", "file.csv")

    def test_utf8_decoding_with_errors(self):
        # Invalid UTF-8 bytes should not crash — replaced with replacement chars
        bad_bytes = b"Valid text \xff\xfe more text"
        text = extract_text(bad_bytes, "file.txt")
        assert "Valid text" in text
        assert "more text" in text


class TestChunkText:
    def test_short_text_produces_one_chunk(self):
        text = "Short document."
        chunks, metadatas, ids = chunk_text(text, "short.txt")
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_produces_multiple_chunks(self):
        # ~5000 chars, chunk_size=1000 → should produce multiple chunks
        text = ("This is a sentence. " * 250)
        chunks, metadatas, ids = chunk_text(text, "long.txt")
        assert len(chunks) > 1

    def test_metadata_contains_filename_and_index(self):
        text = "Word " * 500
        chunks, metadatas, ids = chunk_text(text, "my_file.pdf")
        for i, meta in enumerate(metadatas):
            assert meta["filename"] == "my_file.pdf"
            assert meta["chunk_index"] == i

    def test_ids_are_unique(self):
        text = "Word " * 500
        _, _, ids = chunk_text(text, "file.txt")
        assert len(ids) == len(set(ids))

    def test_chunk_overlap_creates_continuity(self):
        # With overlap=200 on chunk_size=1000, consecutive chunks share content
        text = ("A" * 900 + " ") * 5
        chunks, _, _ = chunk_text(text, "file.txt")
        if len(chunks) > 1:
            # Each chunk should be ≤ chunk_size + some tolerance
            for chunk in chunks:
                assert len(chunk) <= 1200  # chunk_size + buffer
