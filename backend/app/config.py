from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str
    claude_model: str = "claude-sonnet-4-6"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_persist_dir: str = "./chroma_db"
    max_tokens: int = 2048
    top_k_results: int = 5
    # chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200
    # "auto" picks semantic for PDFs/txt, header-based for markdown
    chunking_strategy: str = "auto"
    semantic_breakpoint_threshold: float = 0.4  # cosine distance threshold
    ocr_min_chars_per_page: int = 50  # pages with fewer chars trigger OCR

    model_config = {"env_file": ".env"}


settings = Settings()
