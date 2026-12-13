"""RAG пајплајн: правна преформулација на прашањето -> семантичко пребарување (Top-K) -> одговор само од контекстот."""
import re
import threading
import time
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .config import settings
from .embeddings import get_embeddings
from .store import get_collection

# Јазици на одговорот (законите се на македонски; одговорот се пишува на избраниот јазик)
LANGS = ("mk", "sq", "en")
NOT_FOUND_BY_LANG = {
    "mk": "Во достапните документи не е пронајдена точна информација за ова прашање.",
    "sq": "Në dokumentet e disponueshme nuk u gjet informacion i saktë për këtë pyetje.",
    "en": "No precise information on this question was found in the available documents.",
}
NOT_FOUND = NOT_FOUND_BY_LANG["mk"]
_LANG_RULE = {
    "mk": "1. Одговарај ИСКЛУЧИВО на македонски јазик.",
    "sq": "1. Одговарај ИСКЛУЧИВО на АЛБАНСКИ јазик (shqip), иако контекстот е на македонски — преведи ги верно правилата. "
          "Цитатите во загради остави ги ТОЧНО како во контекстот, на македонски (пр. [ЗКН, Член 142]). "
          "Користи ја албанската правна терминологија од Северна Македонија (не од Албанија/Косово): "
          "катастар на недвижности = „kadastër i patundshmërive“, недвижност = „patundshmëri“, имотен лист = „fletë-pronësi“, "
          "катастарска парцела = „parcelë kadastrale“, катастарска општина = „komunë kadastrale“, запишување = „regjistrim“, "
          "носител на право = „bartës i së drejtës“, стварни права = „të drejta sendore“, договор за подарок = „kontratë dhurimi“, "
          "купопродажба = „shitblerje“, нотар = „noter“, овластен геодет = „gjeodet i autorizuar“, "
          "неблагодарност = „mosmirënjohje“, дарувач = „dhurues“, даропримач = „pranues i dhuratës“, наследник = „trashëgimtar“, "
          "Агенција за катастар на недвижности = „Agjencia për Kadastër të Patundshmërive“. "
          "Не измислувај зборови: ако не си сигурен за термин, напиши го описно на албански. "
          "Цитатите НИКОГАШ не ги преведувај и не ги транслитерирај — ниту една буква (пишува „Член“ и „Став“ на кирилица).",
    "en": "1. Одговарај ИСКЛУЧИВО на АНГЛИСКИ јазик (English), иако контекстот е на македонски — преведи ги верно правилата. "
          "Цитатите во загради остави ги ТОЧНО како во контекстот, на македонски (пр. [ЗКН, Член 142]). "
          "Терминологија: катастар на недвижности = „real estate cadastre“, недвижност = „real estate“, имотен лист = „property certificate“, "
          "катастарска парцела = „cadastral parcel“, катастарска општина = „cadastral municipality“, запишување = „registration“, "
          "носител на право = „right holder“, стварни права = „real rights“, договор за подарок = „gift contract“, "
          "купопродажба = „sale and purchase“, нотар = „notary“, овластен геодет = „authorised surveyor“, "
          "неблагодарност = „ingratitude“, дарувач = „donor“, даропримач = „recipient of the gift“, наследник = „heir“, "
          "Агенција за катастар на недвижности = „Agency for Real Estate Cadastre“. "
          "Цитатите НИКОГАШ не ги преведувај и не ги транслитерирај — ниту една буква (пишува „Член“ и „Став“ на кирилица).",
}
_POLITE = {
    "mk": "секогаш учтиво со „Вие“ (пр. „Треба да склучите…“)",
    "sq": "секогаш учтиво со „Ju“ (пр. „Duhet të lidhni…“)",
    "en": "учтиво, директно обраќање (пр. „You need to conclude…“)",
}
_ANSWER_IN = {
    "mk": "",
    # кратка листа на поими на крајот од пораката: моделот ја почитува подобро отколку листата во системската порака
    "sq": "\n\n(Përgjigju në shqip. Përdor saktësisht këta terma: неблагодарност = mosmirënjohje; дарување/подарок = dhurim/dhuratë; "
          "отповикување на подарок = revokimi i dhuratës; катастар = kadastër; имотен лист = fletë-pronësi; недвижност = patundshmëri; "
          "запишување = regjistrim; купопродажба = shitblerje. Citimet në kllapa lëri në cirilicë, pa i ndryshuar.)",
    "en": "\n\n(Answer in English. Keep the bracketed citations in Cyrillic exactly as given.)",
}


def norm_lang(lang: Optional[str]) -> str:
    return lang if lang in LANGS else "mk"


def system_prompt(lang: str = "mk") -> str:
    lang = norm_lang(lang)
    return f"""Ти си LexMK — правен асистент за закони, прописи и интерни правилници на Северна Македонија.

СТРОГИ ПРАВИЛА:
{_LANG_RULE[lang]}
2. Користи САМО информации од дадениот КОНТЕКСТ (нумерирани извадоци). Никогаш не користи надворешно знаење и не измислувај правни правила, членови, рокови или износи.
3. По секоја тврдња стави цитат во квадратни загради со КРАТКИОТ назив на документот од контекстот: [ЗКН, Член 142] или со став: [ЗОО, Член 556, Став 1]. Броевите на членови и ставови користи ги точно како во контекстот.
4. Не претпоставувај околности што граѓанинот не ги кажал (пр. не претворај подарок во купопродажба). Ако контекстот покрива само дел од прашањето, одговори на тој дел и во последната реченица кажи што не е опфатено во достапните документи.
5. Ако контекстот воопшто не е релевантен за прашањето, одговори ТОЧНО со една реченица: "{NOT_FOUND_BY_LANG[lang]}" — без ништо повеќе.
6. Форма: 1–2 реченици директен одговор, потоа најмногу 5 кратки чекори/услови (секој започнува со "- "). Вкупно до 170 зборови. Без наслови (#), без табели.
7. Пишувај јасно, на разбирлив јазик за граѓани, {_POLITE[lang]}. Не давај лични мислења и не измислувај цитати."""


SYSTEM_PROMPT = system_prompt("mk")

# ---------------------------------------------------------------- разговор (дополнителни прашања)
# историја = низа (прашање, одговор) од претходните чекори; се праќа од прелистувачот
History = Tuple[Tuple[str, str], ...]
MAX_HISTORY_TURNS = 4
MAX_HISTORY_ANSWER_CHARS = 1200

_CONVERSATION_RULE = """
8. Ова е дел од РАЗГОВОР: претходните прашања и одговори се дадени погоре. Користи ги САМО за да разбереш на што се однесува новото прашање (пр. „тоа“, „таму“, „а ако…“). Фактите и цитатите земи ги исклучиво од КОНТЕКСТОТ на последната порака. Не го повторувај претходниот одговор — одговори само на новото прашање."""

CONDENSE_PROMPT = """Ти си помошник на правен асистент. Дадена е историја на разговор и НОВО прашање од граѓанинот.
Преформулирај го новото прашање во САМОСТОЈНО прашање што е разбирливо без историјата: замени ги зборовите како „тоа“, „таму“, „него“, „истото“, „а ако…“, „колку чини“ со конкретниот предмет и околностите од разговорот.
Пиши на ИСТИОТ јазик на кој е новото прашање. Не додавај околности што не се спомнати.
Ако новото прашање е веќе самостојно или е сосема нова тема, врати го НЕПРОМЕНЕТО.
Врати САМО едно прашање, без објаснување."""


def norm_history(history: Optional[Sequence]) -> History:
    """[{q, a}] или [(q, a)] -> последните MAX_HISTORY_TURNS чекори, скратени (hashable за кеш)."""
    out = []
    for h in history or []:
        q, a = (h.get("q", ""), h.get("a", "")) if isinstance(h, dict) else (h[0], h[1])
        q, a = str(q or "").strip()[:500], str(a or "").strip()[:MAX_HISTORY_ANSWER_CHARS]
        if q and a:
            out.append((q, a))
    return tuple(out[-MAX_HISTORY_TURNS:])


def _is_not_found(answer: str) -> bool:
    return any(s in answer for s in NOT_FOUND_BY_LANG.values())

REWRITE_PROMPT = """Ти си експерт за македонското право (катастар, сопственост, недвижности).
Граѓанинот прашува на секојдневен јазик — може и на албански или англиски; преформулацијата и поимите СЕКОГАШ пиши ги на македонски.
Албански/англиски поими -> македонски: fletë-pronësi / fletëpronësi / property certificate / title deed = имотен лист; kadastër / cadastre = катастар на недвижности;
patundshmëri / real estate = недвижност; parcelë kadastrale / cadastral parcel = катастарска парцела; komunë kadastrale / cadastral municipality = катастарска општина;
regjistrim / registration = запишување; dhuratë, dhurim / gift = подарок, договор за подарок; shitblerje / sale = купопродажба; trashëgimi / inheritance = наследување;
bashkëpronësi / co-ownership = сосопственост; gjeodet / surveyor = овластен геодет; noter / notary = нотар; hipotekë / mortgage = хипотека.
Преформулирај го прашањето со ПРАВНИ ТЕРМИНИ што би се појавиле во текстот на законот (пр. „пренос на право на сопственост“, „пријава за запишување“, „имотен лист“, „овластен геодет“, „укнижување“, „предбележување“, „катастарска култура“).
Користи стандардна МАКЕДОНСКА правна терминологија како во законите (дар, дарувач, даропримач, запишување, сосопственост, нотарски акт) — не српски/хрватски зборови.
НЕ додавај околности што граѓанинот не ги кажал (брак, наследство, спор...). Пиши кратко.
Врати САМО една реченица со правна преформулација, па нов ред со 5-8 клучни правни поими одделени со запирка. Без наслови, без објаснувања."""


# ---------------------------------------------------------------- LLM клиент
# Проксито дозволува само едно барање истовремено по клуч и модел -> сериски + retry на 429.
_LLM_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI

    return OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None, timeout=90)


def chat(messages: List[Dict], max_tokens: int = 1200) -> str:
    from openai import RateLimitError

    kwargs: Dict = {}
    if settings.openai_base_url and not settings.llm_thinking:
        # Qwen (vLLM): исклучи „размислување“ -> ~5x побрз одговор
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    last_exc: Optional[Exception] = None
    for attempt in range(6):
        with _LLM_LOCK:
            try:
                resp = _client().chat.completions.create(
                    model=settings.llm_model, temperature=0, max_tokens=max_tokens, messages=messages, **kwargs
                )
                return (resp.choices[0].message.content or "").strip()
            except RateLimitError as exc:  # друг процес го користи истиот клуч
                last_exc = exc
        time.sleep(1.0 + attempt)
    raise last_exc  # type: ignore[misc]


def chat_stream(messages: List[Dict], max_tokens: int = 1500) -> Iterator[str]:
    """Како chat(), но враќа делови од текстот веднаш штом пристигнат."""
    from openai import RateLimitError

    kwargs: Dict = {}
    if settings.openai_base_url and not settings.llm_thinking:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    for attempt in range(6):
        with _LLM_LOCK:
            try:
                stream = _client().chat.completions.create(
                    model=settings.llm_model, temperature=0, max_tokens=max_tokens,
                    messages=messages, stream=True, **kwargs,
                )
            except RateLimitError:
                stream = None
            if stream is not None:
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
        time.sleep(1.0 + attempt)
    raise RuntimeError("LLM е зафатен (429). Обидете се повторно.")


_STT_LOCK = threading.Lock()
STT_PROMPTS = {
    "mk": "Прашање за закон, имот, катастар, сопственост, наследство, подарок, договор, нотар.",
    "sq": "Pyetje për ligjin, pronën, kadastrin, pronësinë, trashëgiminë, dhuratën, kontratën, noterin.",
    "en": "Question about the law, property, cadastre, ownership, inheritance, gift, contract, notary.",
}
STT_PROMPT = STT_PROMPTS["mk"]


def transcribe(filename: str, data: bytes, lang: Optional[str] = None) -> str:
    """Whisper: аудио (WAV од прелистувачот) -> текст на избраниот јазик. Сериски + retry на 429."""
    from openai import RateLimitError

    stt_lang = norm_lang(lang) if lang else (settings.stt_language or "mk")
    last_exc: Optional[Exception] = None
    for attempt in range(4):
        with _STT_LOCK:
            try:
                res = _client().audio.transcriptions.create(
                    model=settings.stt_model, file=(filename or "audio.wav", data),
                    language=stt_lang or None, prompt=STT_PROMPTS.get(stt_lang, STT_PROMPT),
                )
                return (res.text or "").strip()
            except RateLimitError as exc:
                last_exc = exc
        time.sleep(1.0 + attempt)
    raise last_exc  # type: ignore[misc]


@lru_cache(maxsize=256)
def expand_query(query: str) -> str:
    """Правна преформулација (за пребарување). При грешка враќа празно -> пребарува со оригиналот."""
    if not (settings.rewrite_query and settings.openai_api_key):
        return ""
    try:
        return chat(
            [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": query}], max_tokens=300
        )
    except Exception as exc:
        print(f"[LexMK] Преформулацијата не успеа: {exc}")
        return ""


@lru_cache(maxsize=256)
def condense_question(query: str, history: History) -> str:
    """Дополнително прашање -> самостојно прашање (за пребарување). Без историја/при грешка: оригиналот."""
    if not history or not settings.openai_api_key:
        return query
    convo = "\n\n".join(f"ГРАЃАНИН: {q}\nLEXMK: {a}" for q, a in history)
    try:
        out = chat(
            [{"role": "system", "content": CONDENSE_PROMPT},
             {"role": "user", "content": f"ИСТОРИЈА:\n{convo}\n\nНОВО ПРАШАЊЕ: {query}"}],
            max_tokens=200,
        )
    except Exception as exc:
        print(f"[LexMK] Самостојното прашање не успеа: {exc}")
        return query
    out = out.strip().strip('"„“').splitlines()[0].strip() if out.strip() else ""
    return out if len(out) >= 3 else query


# ---------------------------------------------------------------- пребарување
def _display_text(doc: str) -> str:
    """Го отстранува воведниот ред „<Назив> — <Член> — <Наслов>“ од зачуваниот текст."""
    parts = doc.split("\n", 1)
    return parts[1].strip() if len(parts) == 2 else doc.strip()


def _doc_ids() -> List[str]:
    metas = get_collection().get(include=["metadatas"])["metadatas"] or []
    return sorted({m["doc_id"] for m in metas})


def retrieve(query: str, k: Optional[int] = None, rewrite: str = "", per_doc: int = 0) -> List[Dict]:
    """Top-k по косинусна сличност. per_doc>0: дополнително најдобрите per_doc од СЕКОЈ документ,
    за еден голем закон да не ги истисне другите од базенот за rerank."""
    k = k or settings.top_k
    col = get_collection()
    if col.count() == 0:
        return []
    emb = get_embeddings().embed_query(f"{query}\n{rewrite}" if rewrite else query)
    out = _query(col, emb, min(k, col.count()))
    if per_doc:
        seen = {r["id"] for r in out}
        for doc_id in _doc_ids():
            out += [r for r in _query(col, emb, per_doc, {"doc_id": doc_id}) if r["id"] not in seen]
        out.sort(key=lambda r: -r["score"])
    return out


def _query(col, emb: List[float], n: int, where: Optional[Dict] = None) -> List[Dict]:
    res = col.query(
        query_embeddings=[emb],
        n_results=n,
        where=where,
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
                "short": meta.get("doc_short", "") or meta["doc_title"],
                "file": meta.get("file", ""),
                "article": meta.get("article", ""),
                "article_title": meta.get("article_title", ""),
                "chapter": meta.get("chapter", ""),
                "paragraph": meta.get("paragraph", ""),
                "page": meta.get("page", 0),
                "source": meta.get("source", ""),
                "score": round(score * 100, 1),
                "text": _display_text(doc),
            }
        )
    return out


RERANK_PROMPT = """Ти си правен експерт. Дадено е прашање од граѓанин и нумерирани извадоци од закони.
Избери ги до 4 извадоци што НАЈДИРЕКТНО одговараат на прашањето, подредени од најрелевантен.
Врати САМО броеви одделени со запирка (пр. 3,7,1). Без објаснување."""


def rerank(query: str, cands: List[Dict], k: int) -> List[Dict]:
    """LLM ги избира k најрелевантни од поширок базен (hit@4 на eval: 70% -> 95%). При грешка: редослед по сличност."""
    if len(cands) <= k or not settings.openai_api_key:
        return cands[:k]
    listing = "\n\n".join(
        f"[{i}] {c['short']} — {c['article']} — {c['article_title']}\n{c['text'][:400]}"
        for i, c in enumerate(cands, start=1)
    )
    try:
        out = chat(
            [
                {"role": "system", "content": RERANK_PROMPT},
                {"role": "user", "content": f"ПРАШАЊЕ: {query}\n\nИЗВАДОЦИ:\n{listing}"},
            ],
            max_tokens=30,
        )
    except Exception as exc:
        print(f"[LexMK] Rerank не успеа: {exc}")
        return cands[:k]
    picked = [int(x) - 1 for x in re.findall(r"\d+", out) if 0 < int(x) <= len(cands)]
    # еден извор по член (членот може да е поделен на повеќе делови)
    top: List[Dict] = []
    seen = set()
    for i in picked + list(range(len(cands))):  # ако LLM избере помалку, дополни по сличност
        key = (cands[i]["short"], cands[i]["article"])
        if key not in seen:
            seen.add(key)
            top.append(cands[i])
        if len(top) == k:
            break
    return top


def search(query: str) -> Dict:
    """Преформулација -> Top-N по сличност -> LLM rerank -> Top-K. Враќа {rewrite, sources}."""
    rewrite = expand_query(query)
    k = settings.top_k
    pool = retrieve(query, k=max(k, settings.rerank_pool), rewrite=rewrite, per_doc=3 if settings.rerank_pool else 0)
    return {"rewrite": rewrite, "sources": rerank(query, pool, k)}


# ---------------------------------------------------------------- одговор
def _build_context(sources: List[Dict]) -> str:
    blocks = []
    for i, s in enumerate(sources, start=1):
        loc = s["article"] + (f" ({s['article_title']})" if s.get("article_title") else "")
        loc += f", {s['paragraph']}" if s["paragraph"] else ""
        page = f", стр. {s['page']}" if s["page"] else ""
        blocks.append(f"[{i}] {s['short']} = {s['title']} | {loc}{page}\n{s['text']}")
    return "\n\n".join(blocks)


def _answer_messages(query: str, sources: List[Dict], lang: str = "mk", history: History = (),
                     standalone: str = "") -> List[Dict]:
    lang = norm_lang(lang)
    msgs = [{"role": "system", "content": system_prompt(lang) + (_CONVERSATION_RULE if history else "")}]
    for q, a in history:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    meant = f"\n(Во контекст на разговорот, прашањето значи: {standalone})" if standalone and standalone != query else ""
    msgs.append({"role": "user",
                 "content": f"КОНТЕКСТ:\n{_build_context(sources)}\n\nПРАШАЊЕ: {query}{meant}{_ANSWER_IN[lang]}"})
    return msgs


# Албански: моделот измислува правни зборови кога пишува директно на албански (пр. „përdobërgëzim“ за неблагодарност).
# Затоа: одговор на македонски -> превод со задолжителна терминологија.
TRANSLATE_SQ_PROMPT = """Ти си професионален правен преведувач од македонски на албански јазик како што се користи во Северна Македонија.
Преведи го текстот ВЕРНО и природно на албански. Задолжителна терминологија (користи ТОЧНО вака):
неблагодарност = mosmirënjohje; дарување = dhurim; подарок/дар = dhuratë; договор за дарување/подарок = kontratë dhurimi;
отповикување на подарокот = revokimi i dhuratës; дарувач = dhurues; даропримач = pranues i dhuratës; наследник = trashëgimtar;
наследство = trashëgimi; сопственост = pronësi; сосопственост = bashkëpronësi; стварни права = të drejta sendore;
недвижност = patundshmëri; катастар на недвижности = kadastër i patundshmërive; имотен лист = fletë-pronësi;
катастарска парцела = parcelë kadastrale; катастарска општина = komunë kadastrale; запишување = regjistrim;
носител на право = bartës i së drejtës; купопродажба = shitblerje; договор за купопродажба = kontratë shitblerjeje;
нотар = noter; нотарски акт = akt noterial; заверка = vërtetim; предбележување = parashënim; прибележување = shënim;
хипотека = hipotekë; овластен геодет = gjeodet i autorizuar; рок = afat; суд = gjykatë; тужба = padi;
Агенција за катастар на недвижности = Agjencia për Kadastër të Patundshmërive; Закон за облигационите односи = Ligji për marrëdhëniet e detyrimeve.
Обраќај се учтиво со „Ju“. Цитатите во квадратни загради (пр. [ЗОО, Член 563, Став 1]) препиши ги БУКВА ПО БУКВА, на кирилица, без промена.
Задржи ја структурата (редови што почнуваат со "- ", **болд**). Врати САМО преводот, без ништо пред или после."""


def _translate_messages(mk_answer: str) -> List[Dict]:
    return [{"role": "system", "content": TRANSLATE_SQ_PROMPT}, {"role": "user", "content": mk_answer}]


def generate_answer(query: str, sources: List[Dict], lang: str = "mk", history: History = (),
                    standalone: str = "") -> Dict:
    lang = norm_lang(lang)
    if lang == "sq" and sources and settings.openai_api_key:
        res = generate_answer(query, sources, "mk", history, standalone)
        if res["error"] or res["not_found"]:
            return {**res, "answer": NOT_FOUND_BY_LANG["sq"]} if res["not_found"] else res
        try:
            return {"answer": chat(_translate_messages(res["answer"]), max_tokens=1800), "not_found": False, "error": False}
        except Exception as exc:
            return {"answer": f"Gabim gjatë përkthimit: {exc}", "not_found": False, "error": True}
    if not sources:
        return {"answer": NOT_FOUND_BY_LANG[lang], "not_found": True, "error": False}
    if not settings.openai_api_key:
        return {
            "answer": "LLM не е конфигуриран (недостасува OPENAI_API_KEY во .env). "
            "Подолу се прикажани најрелевантните извори од пребарувањето.",
            "not_found": False,
            "error": True,
        }
    try:
        answer = chat(_answer_messages(query, sources, lang, history, standalone), max_tokens=1500)
    except Exception as exc:  # мрежна/API грешка
        return {
            "answer": f"Грешка при генерирање на одговор: {exc}. Подолу се прикажани релевантните извори.",
            "not_found": False,
            "error": True,
        }
    return {"answer": answer, "not_found": _is_not_found(answer), "error": False}


@lru_cache(maxsize=128)
def _answer_cached(query: str, lang: str = "mk", history: History = ()) -> Dict:
    standalone = condense_question(query, history)
    found = search(standalone)
    result = generate_answer(query, found["sources"], lang, history, standalone)
    result.update(found)
    result["query"] = query
    result["standalone"] = standalone if standalone != query else ""
    return result


def answer_question(query: str, lang: str = "mk", history: Optional[Sequence] = None) -> Dict:
    result = dict(_answer_cached(query, norm_lang(lang), norm_history(history)))
    if result.get("error"):  # не кеширај грешки
        _answer_cached.cache_clear()
    return result


# ---------------------------------------------------------------- стриминг (за UI)
_STREAM_CACHE: Dict[str, Dict] = {}


def answer_stream(query: str, lang: str = "mk", history: Optional[Sequence] = None) -> Iterator[Dict]:
    """Настани: {type: sources, rewrite, standalone, sources} -> {type: delta, text}* -> {type: done, not_found, error}.
    history: претходни чекори од разговорот [{q, a}] -> дополнителните прашања се разбираат во контекст."""
    lang = norm_lang(lang)
    hist = norm_history(history)
    cache_key = f"{lang}\x00{query}"
    if not hist and cache_key in _STREAM_CACHE:  # одговорот на дополнително прашање зависи од разговорот -> без кеш
        cached = _STREAM_CACHE[cache_key]
        yield {"type": "sources", "rewrite": cached["rewrite"], "sources": cached["sources"]}
        # и кешираните одговори се „пишуваат“ постепено, како живиот стрим
        for piece in re.findall(r"\S+\s*", cached["answer"]):
            yield {"type": "delta", "text": piece}
            time.sleep(0.015)
        yield {"type": "done", "not_found": cached["not_found"], "error": False, "cached": True}
        return

    standalone = condense_question(query, hist)
    found = search(standalone)
    found["standalone"] = standalone if standalone != query else ""
    yield {"type": "sources", **found}
    sources = found["sources"]
    if not sources or not settings.openai_api_key:
        res = generate_answer(query, sources, lang, hist, standalone)
        yield {"type": "delta", "text": res["answer"]}
        yield {"type": "done", "not_found": res["not_found"], "error": res["error"]}
        return

    parts: List[str] = []
    try:
        if lang == "sq":
            mk_answer = chat(_answer_messages(query, sources, "mk", hist, standalone), max_tokens=1500)
            if _is_not_found(mk_answer):
                msgs = None
                parts.append(NOT_FOUND_BY_LANG["sq"])
                yield {"type": "delta", "text": NOT_FOUND_BY_LANG["sq"]}
            else:
                msgs = _translate_messages(mk_answer)
        else:
            msgs = _answer_messages(query, sources, lang, hist, standalone)
        for piece in (chat_stream(msgs, max_tokens=1800) if msgs else []):
            parts.append(piece)
            yield {"type": "delta", "text": piece}
    except Exception as exc:
        yield {"type": "delta", "text": f"\n\nГрешка при генерирање на одговор: {exc}"}
        yield {"type": "done", "not_found": False, "error": True}
        return
    answer = "".join(parts).strip()
    not_found = _is_not_found(answer)
    if not hist:
        if len(_STREAM_CACHE) > 200:
            _STREAM_CACHE.clear()
        _STREAM_CACHE[cache_key] = {**found, "answer": answer, "not_found": not_found}
    yield {"type": "done", "not_found": not_found, "error": False}
