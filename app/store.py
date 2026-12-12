"""Мала векторска база на numpy (замена за ChromaDB, со ист подмножество од API).

Зошто: ChromaDB носи ~1 GB зависности (onnxruntime, grpc, kubernetes...) и Docker build-от не
стигнува во временскиот прозорец на RepoRun. Нашиот индекс е ~2000 вектори x 512 димензии —
точно (brute-force) косинусно пребарување со numpy трае под 1 ms и е попрецизно од HNSW.

Се чува во CHROMA_DIR/<колекција>/ : vectors.npy + records.json. Одделна колекција по embedding-модел.
"""
import json
import re
import threading
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np

from .config import settings


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()[:40] or "default"


def collection_name() -> str:
    return f"lexmk_{_slug(settings.embedding_provider)}_{_slug(settings.embedding_model)}"


def _match(meta: Dict[str, Any], where: Optional[Dict[str, Any]]) -> bool:
    """Поддржува {"поле": вредност} и {"$and": [ {...}, {...} ]} (еднаквост)."""
    if not where:
        return True
    if "$and" in where:
        return all(_match(meta, w) for w in where["$and"])
    return all(meta.get(k) == v for k, v in where.items())


class VectorCollection:
    def __init__(self, path) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.ids: List[str] = []
        self.docs: List[str] = []
        self.metas: List[Dict[str, Any]] = []
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        self._load()

    # ------------------------------------------------------------ persistence
    def _load(self) -> None:
        rec, vec = self.path / "records.json", self.path / "vectors.npy"
        if rec.exists() and vec.exists():
            data = json.loads(rec.read_text(encoding="utf-8"))
            self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
            self.vecs = np.load(vec)

    def _save(self) -> None:
        tmp_rec, tmp_vec = self.path / "records.json.tmp", self.path / "vectors.tmp.npy"
        tmp_rec.write_text(
            json.dumps({"ids": self.ids, "documents": self.docs, "metadatas": self.metas}, ensure_ascii=False),
            encoding="utf-8",
        )
        np.save(tmp_vec, self.vecs)
        tmp_rec.replace(self.path / "records.json")
        tmp_vec.replace(self.path / "vectors.npy")

    # ------------------------------------------------------------ API (Chroma-подмножество)
    def count(self) -> int:
        return len(self.ids)

    def upsert(self, ids: List[str], embeddings, documents: List[str], metadatas: List[Dict[str, Any]]) -> None:
        new = np.asarray(embeddings, dtype=np.float32)
        new /= np.linalg.norm(new, axis=1, keepdims=True) + 1e-12  # нормализирани -> косинус = скаларен производ
        with self._lock:
            drop = set(ids)
            keep = [i for i, x in enumerate(self.ids) if x not in drop]
            self.ids = [self.ids[i] for i in keep] + list(ids)
            self.docs = [self.docs[i] for i in keep] + list(documents)
            self.metas = [self.metas[i] for i in keep] + list(metadatas)
            old = self.vecs[keep] if len(self.vecs) else np.zeros((0, new.shape[1]), dtype=np.float32)
            self.vecs = np.vstack([old, new])
            self._save()

    def delete(self, where: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            keep = [i for i, m in enumerate(self.metas) if not _match(m, where)]
            if len(keep) == len(self.ids):
                return
            self.ids = [self.ids[i] for i in keep]
            self.docs = [self.docs[i] for i in keep]
            self.metas = [self.metas[i] for i in keep]
            self.vecs = self.vecs[keep] if keep else np.zeros((0, self.vecs.shape[1]), dtype=np.float32)
            self._save()

    def get(self, where: Optional[Dict[str, Any]] = None, include: Optional[List[str]] = None) -> Dict[str, Any]:
        idx = [i for i, m in enumerate(self.metas) if _match(m, where)]
        return {
            "ids": [self.ids[i] for i in idx],
            "documents": [self.docs[i] for i in idx],
            "metadatas": [self.metas[i] for i in idx],
        }

    def query(self, query_embeddings, n_results: int = 4, where: Optional[Dict[str, Any]] = None,
              include: Optional[List[str]] = None) -> Dict[str, Any]:
        out: Dict[str, List] = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        idx = np.array([i for i, m in enumerate(self.metas) if _match(m, where)], dtype=np.int64)
        for q in query_embeddings:
            if not len(idx):
                for k in out:
                    out[k].append([])
                continue
            qv = np.asarray(q, dtype=np.float32)
            qv /= np.linalg.norm(qv) + 1e-12
            sims = self.vecs[idx] @ qv
            top = np.argsort(-sims)[:n_results]
            sel = idx[top]
            out["ids"].append([self.ids[i] for i in sel])
            out["documents"].append([self.docs[i] for i in sel])
            out["metadatas"].append([self.metas[i] for i in sel])
            out["distances"].append([float(1.0 - s) for s in sims[top]])  # косинусна далечина, како Chroma
        return out


@lru_cache(maxsize=1)
def get_collection() -> VectorCollection:
    return VectorCollection(settings.chroma_dir / collection_name())
