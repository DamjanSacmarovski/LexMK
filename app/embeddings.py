"""Embeddings: OpenAI-компатибилен API (пр. qwen3-embedding преку LiteLLM) или локален модел (langchain-huggingface)."""
import threading
import time
from functools import lru_cache
from typing import List

from .config import settings

_EMB_LOCK = threading.Lock()  # проксито: едно барање истовремено по модел


class _OpenAIEmbeddings:
    BATCH = 64

    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=settings.openai_api_key or None, base_url=settings.openai_base_url or None, timeout=120
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        from openai import RateLimitError

        for attempt in range(8):
            with _EMB_LOCK:
                try:
                    res = self.client.embeddings.create(model=settings.embedding_model, input=texts)
                    return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
                except RateLimitError:
                    pass
            time.sleep(1.0 + attempt)
        raise RuntimeError("Embedding API е зафатен (429).")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.BATCH):
            out += self._embed(texts[i : i + self.BATCH])
        return out

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]


class EmbeddingService:
    def __init__(self) -> None:
        provider = settings.embedding_provider
        self.query_prefix = ""
        self.doc_prefix = ""

        if provider == "openai":
            # Директно преку openai клиентот (без langchain-openai -> полесен Docker image)
            self.model = _OpenAIEmbeddings()
            # Qwen3-Embedding е трениран со инструкција само на прашањата (не на документите)
            if "qwen3-embedding" in settings.embedding_model.lower() and settings.query_instruction:
                self.query_prefix = f"Instruct: {settings.query_instruction}\nQuery: "
        elif provider == "local":
            from langchain_huggingface import HuggingFaceEmbeddings

            self.model = HuggingFaceEmbeddings(
                model_name=settings.embedding_model,
                encode_kwargs={"normalize_embeddings": True},
            )
            # E5 моделите бараат префикси "query: " / "passage: "
            if "e5" in settings.embedding_model.lower():
                self.query_prefix = "query: "
                self.doc_prefix = "passage: "
        else:
            raise ValueError(
                f"Непознат EMBEDDING_PROVIDER '{provider}'. Користете 'openai' или 'local'."
            )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.embed_documents([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> List[float]:
        return self.model.embed_query(self.query_prefix + text)


@lru_cache(maxsize=1)
def get_embeddings() -> EmbeddingService:
    return EmbeddingService()
