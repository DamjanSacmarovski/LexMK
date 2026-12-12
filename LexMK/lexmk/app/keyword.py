"""Класично пребарување по клучни зборови (за демо-споредба): сите зборови од прашањето мора дословно да се појават."""
import re
from typing import Dict, List

from .store import get_collection

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def keyword_search(query: str, limit: int = 4) -> Dict:
    q_tokens = list(dict.fromkeys(tokenize(query)))
    data = get_collection().get(include=["documents", "metadatas"])
    docs = data["documents"] or []
    metas = data["metadatas"] or []

    corpus_tokens = set()
    results: List[Dict] = []
    for doc, meta in zip(docs, metas):
        toks = set(tokenize(doc))
        corpus_tokens |= toks
        if q_tokens and all(t in toks for t in q_tokens):
            body = doc.split("\n", 1)[1] if "\n" in doc else doc
            results.append(
                {
                    "title": meta["doc_title"],
                    "article": meta.get("article", ""),
                    "paragraph": meta.get("paragraph", ""),
                    "text": body.strip(),
                }
            )
    missing = [t for t in q_tokens if t not in corpus_tokens]
    return {
        "count": len(results),
        "results": results[:limit],
        "tokens": q_tokens,
        "missing_tokens": missing,
    }
