"""RAG пајплајн: семантичко пребарување (Top-K) + генерирање на одговор само од контекстот."""
from typing import Dict, List

from .config import settings
from .embeddings import get_embeddings
from .store import get_collection

NOT_FOUND = "Во достапните документи не е пронајдена точна информација за ова прашање."

SYSTEM_PROMPT = f"""Ти си LexMK — правен асистент за закони, прописи и интерни правилници на Северна Македонија.

СТРОГИ ПРАВИЛА:
1. Одговарај ИСКЛУЧИВО на македонски јазик.
2. Користи САМО информации од дадениот КОНТЕКСТ (најрелевантните извадоци). Никогаш не користи надворешно знаење и не измислувај правни правила, членови, рокови или износи.
3. За СЕКОЈА тврдња наведи го точниот назив на законот/документот и членот во квадратни загради, во формат [Назив на закон, Член N] (ако има став: [Назив на закон, Член N, Став M]). Користи ги назвите и броевите на членови точно како во контекстот.
4. Ако контекстот не содржи доволно информации за да се одговори на прашањето, одговори ТОЧНО со една реченица: "{NOT_FOUND}" — без ништо повеќе.
5. Структура: прво кратко директно резиме (1–2 реченици), потоа, ако е потребно, листа со чекори/услови (секоја ставка започнува со "- ") со цитати.
6. Пишувај јасно, на разбирлив јазик за граѓани. Не давај лични мислења и не измислувај цитати."""


def _display_text(doc: str) -> str:
    """Го отстранува воведниот ред „<Назив> — <Член>“ од зачуваниот текст."""
    parts = doc.split("\n", 1)
    return parts[1].strip() if len(parts) == 2 else doc.strip()


def retrieve(query: str, k: int | None = None) -> List[Dict]:
    k = k or settings.top_k
    col = get_collection()
    if col.count() == 0:
        return []
    emb = get_embeddings().embed_query(query)
    res = col.query(
        query_embeddings=[emb],
        n_results=min(k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    out: List[Dict] = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        score = max(0.0, min(1.0, 1.0 - float(dist)))  # cosine similarity
        out.append(
            {
                "id": cid,
                "doc_id": meta["doc_id"],
                "title": meta["doc_title"],
                "article": meta.get("article", ""),
                "paragraph": meta.get("paragraph", ""),
                "page": meta.get("page", 0),
                "source": meta.get("source", ""),
                "score": round(score * 100, 1),
                "text": _display_text(doc),
            }
        )
    return out


def _build_context(sources: List[Dict]) -> str:
    blocks = []
    for i, s in enumerate(sources, start=1):
        loc = s["article"] + (f", {s['paragraph']}" if s["paragraph"] else "")
        page = f", стр. {s['page']}" if s["page"] else ""
        blocks.append(f"[{i}] Документ: {s['title']} | {loc}{page}\n{s['text']}")
    return "\n\n".join(blocks)


def generate_answer(query: str, sources: List[Dict]) -> Dict:
    if not sources:
        return {"answer": NOT_FOUND, "not_found": True, "error": False}
    if not settings.openai_api_key:
        return {
            "answer": "LLM не е конфигуриран (недостасува OPENAI_API_KEY во .env). "
            "Подолу се прикажани најрелевантните извори од пребарувањето.",
            "not_found": False,
            "error": True,
        }
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)
        resp = client.chat.completions.create(
            model=settings.llm_model,
            temperature=0,
            max_tokens=900,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"КОНТЕКСТ:\n{_build_context(sources)}\n\nПРАШАЊЕ: {query}"},
            ],
        )
        answer = (resp.choices[0].message.content or "").strip()
    except Exception as exc:  # мрежна/API грешка
        return {
            "answer": f"Грешка при генерирање на одговор: {exc}. Подолу се прикажани релевантните извори.",
            "not_found": False,
            "error": True,
        }
    return {"answer": answer, "not_found": NOT_FOUND in answer, "error": False}


def answer_question(query: str) -> Dict:
    sources = retrieve(query)
    result = generate_answer(query, sources)
    result["sources"] = sources
    result["query"] = query
    return result
