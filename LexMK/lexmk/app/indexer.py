"""Индексирање: chunking -> embeddings -> ChromaDB. Список/бришење на документи и seed."""
from typing import Dict, List

from .embeddings import get_embeddings
from .ingest import chunk_document, make_doc_id
from .store import get_collection


def index_document(title: str, pages: List[str], source: str) -> int:
    chunks = chunk_document(title, pages, source)
    if not chunks:
        raise ValueError("Не е пронајден текст за индексирање во документот.")
    col = get_collection()
    col.delete(where={"doc_id": make_doc_id(title)})  # повторно прикачување = замена
    texts = [c["text"] for c in chunks]
    embeddings = get_embeddings().embed_documents(texts)
    col.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def delete_document(doc_id: str) -> None:
    get_collection().delete(where={"doc_id": doc_id})


def list_documents() -> List[Dict]:
    data = get_collection().get(include=["metadatas"])
    docs: Dict[str, Dict] = {}
    for meta in data["metadatas"] or []:
        d = docs.setdefault(
            meta["doc_id"],
            {"doc_id": meta["doc_id"], "title": meta["doc_title"], "source": meta.get("source", ""), "chunks": 0},
        )
        d["chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["title"])


def count_chunks() -> int:
    return get_collection().count()


def seed() -> int:
    """Вчитува демо-документи од seed_data.py. Враќа вкупен број на chunks."""
    from seed_data import SEED_DOCUMENTS

    total = 0
    for doc in SEED_DOCUMENTS:
        total += index_document(doc["title"], [doc["text"]], doc["source"])
    return total
