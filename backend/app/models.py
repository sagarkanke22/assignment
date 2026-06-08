from pydantic import BaseModel
from typing import Optional


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []
    collection_name: str = "default"


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    confidence: str = "medium"          # "high" | "medium" | "low"
    faithfulness_score: float = 0.0
    is_non_answer: bool = False
    flags: list[str] = []


class DocumentInfo(BaseModel):
    id: str
    filename: str
    chunk_count: int
    collection_name: str
    chunking_strategy: str = "unknown"
    ocr_used: bool = False


class CollectionInfo(BaseModel):
    name: str
    document_count: int
    documents: list[str]


class DeleteRequest(BaseModel):
    collection_name: str = "default"
    filename: Optional[str] = None
