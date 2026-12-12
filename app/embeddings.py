"""Embeddings преку LangChain: OpenAI (text-embedding-3-large) или локален multilingual-e5-large / bge-m3."""
from functools import lru_cache
from typing import List

from .config import settings


class EmbeddingService:
    def __init__(self) -> None:
        provider = settings.embedding_provider
        self.query_prefix = ""
        self.doc_prefix = ""

        if provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            kwargs = dict(
                model=settings.embedding_model,
                api_key=settings.openai_api_key or None,
                chunk_size=64,
                check_embedding_ctx_length=False,
            )
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
            self.model = OpenAIEmbeddings(**kwargs)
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
