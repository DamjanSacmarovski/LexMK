"""LexMK — FastAPI backend + статички фронтенд."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import indexer
from .config import BASE_DIR, settings
from .keyword import keyword_search
from .rag import answer_question, retrieve

FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Автоматски вчитај демо-податоци ако базата е празна (корисно на бесплатни хостинзи со ефемерен диск)
    if settings.auto_seed:
        try:
            if indexer.count_chunks() == 0:
                n = indexer.seed()
                print(f"[LexMK] Вчитани демо-податоци: {n} делови.")
        except Exception as exc:
            print(f"[LexMK] Автоматското вчитување на демо-податоци не успеа: {exc}")
    yield


app = FastAPI(title="LexMK", version="1.0.0", lifespan=lifespan)


def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    if settings.admin_token and x_admin_token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Погрешен или недостасува админ токен.")


class QueryIn(BaseModel):
    query: str = Field(min_length=3, max_length=500)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "chunks": indexer.count_chunks(),
        "llm_configured": bool(settings.openai_api_key),
        "embedding": f"{settings.embedding_provider}:{settings.embedding_model}",
        "llm_model": settings.llm_model,
        "admin_protected": bool(settings.admin_token),
    }


@app.post("/api/search")
def search(body: QueryIn):
    try:
        return answer_question(body.query.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Грешка при пребарување: {exc}")


@app.post("/api/compare")
def compare(body: QueryIn):
    q = body.query.strip()
    try:
        kw = keyword_search(q)
        sem = retrieve(q)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Грешка при споредба: {exc}")
    return {"query": q, "keyword": kw, "semantic": sem}


@app.get("/api/documents")
def documents():
    return {"documents": indexer.list_documents(), "chunks": indexer.count_chunks()}


@app.post("/api/upload", dependencies=[Depends(require_admin)])
async def upload(files: List[UploadFile] = File(...), title: Optional[str] = Form(default=None)):
    from .ingest import parse_file

    results = []
    for f in files:
        data = await f.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            results.append({"file": f.filename, "ok": False, "error": f"Датотеката е поголема од {settings.max_upload_mb} MB."})
            continue
        doc_title = (title or "").strip() if len(files) == 1 and title else ""
        doc_title = doc_title or Path(f.filename or "Документ").stem.replace("_", " ").strip()
        try:
            pages = parse_file(f.filename or "", data)
            n = indexer.index_document(doc_title, pages, source=f.filename or "upload")
            results.append({"file": f.filename, "title": doc_title, "ok": True, "chunks": n})
        except Exception as exc:
            results.append({"file": f.filename, "ok": False, "error": str(exc)})
    return {"results": results}


@app.delete("/api/documents/{doc_id}", dependencies=[Depends(require_admin)])
def delete_document(doc_id: str):
    indexer.delete_document(doc_id)
    return {"ok": True}


@app.post("/api/seed", dependencies=[Depends(require_admin)])
def seed():
    try:
        return {"ok": True, "chunks": indexer.seed()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Грешка при вчитување на демо-податоци: {exc}")


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
