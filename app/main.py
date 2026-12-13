"""LexMK — FastAPI backend + статички фронтенд."""
import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
import json

from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import analytics, indexer
from .config import BASE_DIR, settings
from .keyword import keyword_search
from .rag import _display_text as display_text, answer_question, answer_stream, search as semantic_search, transcribe
from .store import get_collection

FRONTEND_DIR = BASE_DIR / "frontend"
SOURCES_DIR = BASE_DIR / "sources"


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Автоматски вчитај демо-податоци ако базата е празна (корисно на бесплатни хостинзи со ефемерен диск)
    # Индексирање (прв старт, ~2–3 мин) и загревање во позадина -> серверот веднаш одговара
    import threading

    threading.Thread(target=_startup_background, daemon=True).start()
    yield


def _startup_background() -> None:
    if settings.auto_seed:
        try:
            if indexer.count_chunks() == 0:
                print("[LexMK] Базата е празна — ги индексирам законите од sources/ …")
                n = indexer.seed()
                print(f"[LexMK] Индексирани {n} делови.")
        except Exception as exc:
            print(f"[LexMK] Автоматското индексирање не успеа: {exc}")
    if settings.warm_examples and settings.openai_api_key and indexer.count_chunks() > 0:
        _warm_examples()


WARM_QUESTIONS = [
    "Што ми треба за да го препишам имотот на син ми?",
    "Купив стан, кога станувам вистински сопственик?",
    "Може ли да го вратам подарокот ако син ми ме навреди?",
    "Мојот дедо имал земја која никогаш не била запишана, како да ја запишеме?",
    "Колку чини виза за САД?",
]


def _warm_examples() -> None:
    """Однапред ги одговара примерите од UI (кеш на чести прашања) -> клик на пример е моментален."""
    for q in WARM_QUESTIONS:
        try:
            for _ in answer_stream(q):
                pass
            print(f"[LexMK] Загреано: {q}")
        except Exception as exc:
            print(f"[LexMK] Загревањето не успеа за „{q}“: {exc}")


app = FastAPI(title="LexMK", version="1.0.0", lifespan=lifespan)


def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    if settings.admin_token and x_admin_token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Погрешен или недостасува админ токен.")


class Turn(BaseModel):
    """Претходен чекор од разговорот: прашање и одговорот што го доби."""
    q: str = Field(default="", max_length=1000)
    a: str = Field(default="", max_length=6000)


class QueryIn(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    lang: str = "mk"  # јазик на одговорот: mk | sq | en
    session_id: Optional[str] = Field(default=None, max_length=100)  # за статистика на дополнителни прашања
    history: List[Turn] = Field(default_factory=list, max_length=20)  # претходни прашања/одговори во разговорот

    @field_validator("query")
    @classmethod
    def _strip_query(cls, v: str) -> str:
        # „     “ ја поминува min_length, но е празно прашање -> 422 наместо залудни повици кон LLM
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Внесете најмалку 3 карактери.")
        return v


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "chunks": indexer.count_chunks(),
        "llm_configured": bool(settings.openai_api_key),
        "embedding": f"{settings.embedding_provider}:{settings.embedding_model}",
        "llm_model": settings.llm_model,
        "rewrite_query": settings.rewrite_query,
        "rerank_pool": settings.rerank_pool,
        "admin_protected": bool(settings.admin_token),
    }


@app.post("/api/search")
def search(body: QueryIn):
    try:
        res = answer_question(body.query.strip(), body.lang, [h.model_dump() for h in body.history])
    except Exception as exc:
        analytics.log_question(body.query, body.lang, body.session_id, False, True)
        raise HTTPException(status_code=500, detail=f"Грешка при пребарување: {exc}")
    analytics.log_question(body.query, body.lang, body.session_id, res.get("not_found", False), res.get("error", False))
    return res


@app.post("/api/search/stream")
def search_stream(body: QueryIn):
    """Server-Sent Events: прво изворите, потоа одговорот дел по дел."""

    def events():
        # 2 KB коментар-полнење: ги „пробива“ баферите на reverse proxy/прелистувач -> токените стигнуваат веднаш
        yield ":" + " " * 2048 + "\n\n"
        try:
            for ev in answer_stream(body.query.strip(), body.lang, [h.model_dump() for h in body.history]):
                if ev.get("type") == "done":
                    analytics.log_question(body.query, body.lang, body.session_id, ev.get("not_found", False),
                                           ev.get("error", False), ev.get("cached", False), len(body.history))
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as exc:
            analytics.log_question(body.query, body.lang, body.session_id, False, True)
            yield f"data: {json.dumps({'type': 'error', 'detail': f'Грешка при пребарување: {exc}'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",  # nginx: не баферирај
    })


@app.post("/api/transcribe")
async def transcribe_audio(audio: UploadFile = File(...), lang: Optional[str] = Form(default=None)):
    """Микрофон: снимка од прелистувачот -> Whisper -> текст на прашањето."""
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="Говорот не е достапен (LLM API не е конфигуриран).")
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="Празна снимка.")
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Снимката е предолга (макс. ~5 мин).")
    try:
        text = transcribe(audio.filename or "audio.wav", data, lang)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Препознавањето говор не успеа: {exc}")
    return {"text": text}


class TTSIn(BaseModel):
    text: str = Field(min_length=1, max_length=50000)
    lang: str = "mk"
    voice: Literal["female", "male"] = "female"

    @field_validator("text")
    @classmethod
    def _strip_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Празен текст.")
        return v


TTS_TIMEOUT_S = 60  # edge-tts без рок може да „виси“ минути -> пробај резервен глас / јави грешка


_TTS_CACHE: dict = {}
# гласови по јазик и пол (прв = главен, втор = резерва); македонски: од config (TTS_VOICE*)
TTS_VOICES = {
    ("sq", "female"): ("sq-AL-AnilaNeural", "sq-AL-IlirNeural"),
    ("sq", "male"): ("sq-AL-IlirNeural", "sq-AL-AnilaNeural"),  # албански има само еден машки глас
    ("en", "female"): ("en-US-JennyNeural", "en-GB-SoniaNeural"),
    ("en", "male"): ("en-US-GuyNeural", "en-GB-RyanNeural"),
}


@app.post("/api/tts")
async def tts(body: TTSIn):
    """Копче „Слушни“: текст -> MP3 со неврален глас на избраниот јазик (edge-tts). Работи во секој прелистувач."""
    import edge_tts

    # UI праќа делови до ~450 знаци; подолг текст -> прочитај го почетокот (edge-tts е бавен за долги текстови)
    text = body.text.strip()[:3000]
    mk_voices = ((settings.tts_voice_male, settings.tts_fallback_voice_male) if body.voice == "male"
                 else (settings.tts_voice, settings.tts_fallback_voice))
    voices = TTS_VOICES.get((body.lang, body.voice), mk_voices)
    key = (voices[0], text)  # (глас, текст): различен глас -> различен запис
    if key in _TTS_CACHE:
        audio = _TTS_CACHE[key]
    else:
        audio, last_exc = b"", None
        async def synth(voice: str) -> bytes:
            out = b""
            async for chunk in edge_tts.Communicate(text, voice).stream():
                if chunk["type"] == "audio":
                    out += chunk["data"]
            return out

        for voice in dict.fromkeys(v for v in voices if v):
            try:
                audio = await asyncio.wait_for(synth(voice), timeout=TTS_TIMEOUT_S)
                if audio:
                    break
            except asyncio.TimeoutError:
                last_exc = f"истече рокот од {TTS_TIMEOUT_S} s"
            except Exception as exc:
                last_exc = exc
        if not audio:
            raise HTTPException(status_code=502, detail=f"Читањето на глас не успеа: {last_exc or 'нема аудио'}")
        if len(_TTS_CACHE) > 100:
            _TTS_CACHE.clear()
        _TTS_CACHE[key] = audio
    return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/compare")
def compare(body: QueryIn):
    q = body.query.strip()
    try:
        kw = keyword_search(q)
        sem = semantic_search(q)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Грешка при споредба: {exc}")
    return {"query": q, "keyword": kw, "semantic": sem["sources"], "rewrite": sem["rewrite"]}


@app.get("/api/documents")
def documents():
    return {"documents": indexer.list_documents(), "chunks": indexer.count_chunks()}


@app.get("/api/articles")
def shared_articles(ids: str):
    """Членови за споделен линк /?law=<id>,<id>… — примачот го генерира PDF-от во својот прелистувач."""
    want = [x for x in ids.split(",") if re.fullmatch(r"[0-9a-f]{12}:\d{1,6}", x)][:30]
    if not want:
        raise HTTPException(status_code=400, detail="Неважечки линк.")
    data = get_collection().get(include=["documents", "metadatas"])
    found = {cid: (doc, meta) for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]) if cid in want}
    out = []
    for cid in want:
        if cid not in found:
            continue
        doc, meta = found[cid]
        out.append({
            "id": cid, "doc_id": meta["doc_id"], "title": meta["doc_title"],
            "short": meta.get("doc_short", "") or meta["doc_title"], "file": meta.get("file", ""),
            "article": meta.get("article", ""), "article_title": meta.get("article_title", ""),
            "chapter": meta.get("chapter", ""), "paragraph": meta.get("paragraph", ""), "page": meta.get("page", 0),
            "source": meta.get("source", ""), "text": display_text(doc),
        })
    if not out:
        raise HTTPException(status_code=404, detail="Членовите не се пронајдени.")
    return {"articles": out}


@app.post("/api/admin/login", dependencies=[Depends(require_admin)])
def admin_login():
    """Проверка на админ клучот (UI го отклучува панелот само ако ова успее)."""
    return {"ok": True, "protected": bool(settings.admin_token)}


@app.get("/api/admin/stats", dependencies=[Depends(require_admin)])
def admin_stats():
    return analytics.stats()


@app.delete("/api/admin/stats", dependencies=[Depends(require_admin)])
def admin_stats_reset():
    analytics.reset()
    return {"ok": True}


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


@app.get("/api/file")
def source_file(path: str):
    """Оригиналниот PDF на закон (само датотеки од sources/manifest.json). UI додава #page=N."""
    manifest = json.loads((SOURCES_DIR / "manifest.json").read_text(encoding="utf-8"))
    if path not in {d["file"] for d in manifest}:
        raise HTTPException(status_code=404, detail="Документот не е пронајден.")
    return FileResponse(SOURCES_DIR / path, media_type="application/pdf",
                        headers={"Content-Disposition": "inline"})


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
