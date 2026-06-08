"""
Integration tests for the FastAPI endpoints.
ChromaDB runs in a temp dir; LLM is mocked.
"""
import io
import json
import pytest


class TestHealth:
    def test_health_returns_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "config" in data
        assert "vector_store" in data

    def test_health_has_uptime(self, client):
        r = client.get("/health")
        assert r.json()["uptime_seconds"] >= 0


class TestDocumentUpload:
    def test_upload_txt(self, client):
        content = b"This is a test document about machine learning and neural networks."
        r = client.post(
            "/documents/upload",
            files={"file": ("test.txt", io.BytesIO(content), "text/plain")},
            data={"collection_name": "default"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["filename"] == "test.txt"
        assert data["chunk_count"] >= 1
        assert data["collection_name"] == "default"

    def test_upload_md(self, client):
        content = b"# My Doc\n\nThis is markdown content with enough text to be useful."
        r = client.post(
            "/documents/upload",
            files={"file": ("readme.md", io.BytesIO(content), "text/markdown")},
            data={"collection_name": "default"},
        )
        assert r.status_code == 200

    def test_upload_unsupported_extension_rejected(self, client):
        r = client.post(
            "/documents/upload",
            files={"file": ("data.csv", io.BytesIO(b"a,b,c"), "text/csv")},
            data={"collection_name": "default"},
        )
        assert r.status_code == 400
        assert "Unsupported" in r.json()["detail"]

    def test_upload_empty_file_rejected(self, client):
        r = client.post(
            "/documents/upload",
            files={"file": ("empty.txt", io.BytesIO(b"   "), "text/plain")},
            data={"collection_name": "default"},
        )
        assert r.status_code == 400
        assert "No extractable text" in r.json()["detail"]

    def test_upload_adds_to_collection(self, client):
        content = b"Important facts about climate change and renewable energy."
        client.post(
            "/documents/upload",
            files={"file": ("climate.txt", io.BytesIO(content), "text/plain")},
            data={"collection_name": "default"},
        )
        r = client.get("/documents/default")
        assert r.status_code == 200
        assert "climate.txt" in r.json()["documents"]


class TestDocumentDelete:
    def _delete(self, client, body: dict):
        return client.request(
            "DELETE", "/documents/",
            content=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )

    def test_delete_removes_document(self, client):
        content = b"Document to be deleted."
        client.post(
            "/documents/upload",
            files={"file": ("todelete.txt", io.BytesIO(content), "text/plain")},
            data={"collection_name": "default"},
        )
        r = self._delete(client, {"filename": "todelete.txt", "collection_name": "default"})
        assert r.status_code == 200

        r2 = client.get("/documents/default")
        assert "todelete.txt" not in r2.json()["documents"]

    def test_delete_without_filename_rejected(self, client):
        r = self._delete(client, {"collection_name": "default"})
        assert r.status_code == 400


class TestChat:
    def _upload(self, client, text: str = "The sky is blue. Water boils at 100 degrees Celsius."):
        client.post(
            "/documents/upload",
            files={"file": ("facts.txt", io.BytesIO(text.encode()), "text/plain")},
            data={"collection_name": "default"},
        )

    def test_chat_returns_answer(self, client):
        self._upload(client)
        r = client.post("/chat/", json={"message": "What color is the sky?", "history": []})
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data
        assert isinstance(data["answer"], str)
        assert len(data["answer"]) > 0

    def test_chat_returns_sources(self, client):
        self._upload(client)
        r = client.post("/chat/", json={"message": "What is the boiling point of water?", "history": []})
        assert r.status_code == 200
        sources = r.json()["sources"]
        assert isinstance(sources, list)

    def test_chat_no_documents_rejected(self, client):
        r = client.post("/chat/", json={"message": "Hello?", "collection_name": "empty_col"})
        assert r.status_code == 400

    def test_chat_empty_message_rejected(self, client):
        self._upload(client)
        r = client.post("/chat/", json={"message": "  ", "history": []})
        assert r.status_code == 400

    def test_chat_too_long_message_rejected(self, client):
        self._upload(client)
        long_msg = "a" * 2001
        r = client.post("/chat/", json={"message": long_msg, "history": []})
        assert r.status_code == 400
        assert "too long" in r.json()["detail"]

    def test_chat_with_history(self, client):
        self._upload(client)
        history = [
            {"role": "user", "content": "What is the sky?"},
            {"role": "assistant", "content": "The sky is blue."},
        ]
        r = client.post("/chat/", json={"message": "Tell me more.", "history": history})
        assert r.status_code == 200
