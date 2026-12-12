"""Конфигурација на LexMK (се чита од .env / променливи на околината)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class Settings:
    # --- LLM (OpenAI или компатибилен API) ---
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    # --- Embeddings: "openai" или "local" (HuggingFace / sentence-transformers) ---
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large").strip()

    # --- Векторска база ---
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma")))

    # --- RAG ---
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "1400"))

    # --- Админ / стартување ---
    admin_token: str = os.getenv("ADMIN_TOKEN", "").strip()
    auto_seed: bool = _bool("AUTO_SEED", True)
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))


settings = Settings()
