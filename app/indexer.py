"""Индексирање: chunking -> embeddings -> ChromaDB. Список/бришење на документи и seed."""
from typing import Dict, List

from .embeddings import get_embeddings
from .ingest import chunk_document, make_doc_id
from .store import get_collection


def index_document(title: str, pages: List[str], source: str, short: str = "", file: str = "") -> int:
    chunks = chunk_document(title, pages, source, short, file)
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
            {"doc_id": meta["doc_id"], "title": meta["doc_title"], "short": meta.get("doc_short", ""), "source": meta.get("source", ""), "chunks": 0},
        )
        d["chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["title"])


def count_chunks() -> int:
    return get_collection().count()


def seed() -> int:
    """Ги индексира вистинските закони од sources/manifest.json. Враќа вкупен број на chunks."""
    import json

    from .config import BASE_DIR
    from .ingest import parse_file

    src_dir = BASE_DIR / "sources"
    total = 0
    for doc in json.loads((src_dir / "manifest.json").read_text(encoding="utf-8")):
        path = src_dir / doc["file"]
        n = index_document(doc["title"], parse_file(path.name, path.read_bytes()), doc["gazette"], doc.get("short", ""), doc["file"])
        print(f"[LexMK] {doc['title']}: {n} делови")
        total += n
    return total
