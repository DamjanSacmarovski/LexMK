"""Постојана ChromaDB колекција (одделна колекција по embedding-модел, за да не се мешаат димензии)."""
import re
from functools import lru_cache

import chromadb

from .config import settings


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()[:40] or "default"


@lru_cache(maxsize=1)
def _client() -> chromadb.ClientAPI:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def collection_name() -> str:
    return f"lexmk_{_slug(settings.embedding_provider)}_{_slug(settings.embedding_model)}"


def get_collection():
    return _client().get_or_create_collection(
        name=collection_name(), metadata={"hnsw:space": "cosine"}
    )
