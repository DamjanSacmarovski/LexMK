"""Парсирање на .pdf/.txt и chunking по членови (Член N) со зачувани метаподатоци."""
import hashlib
import io
import re
from typing import Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

# "Член 42", "ЧЛЕН 42а", "Член 42-а", "Член 42 Наслов", "Член 42." на почеток на ред
HEADING_RE = re.compile(
    r"^\s*(?:Член|ЧЛЕН|Чл\.)\s+(\d+(?:\s?-?\s?[а-шa-z](?![а-шa-z]))?)\s*[.:]?\s*(.*)$"
)
PARA_RE = re.compile(r"^\s*\((\d+)\)", re.MULTILINE)

# Хедери/футери на страници во PDF од Службен весник и консолидирани текстови
NOISE_RES = [
    re.compile(r"^\s*\d{1,4}\s*$"),                                   # само број на страница
    re.compile(r"^\s*\d+\s+од\s+\d+\s*$"),                            # "1 од 16"
    re.compile(r"^\s*\d{10,}\s*$"),                                   # баркод на Сл. весник
    re.compile(r"^\s*Стр\.\s*\d+\s*-\s*Бр\.\s*\d+.*$"),               # "Стр. 2 - Бр. 155 ... 25 јули 2024"
    re.compile(r"^\s*Службен весник на (?:Р?С?М|РСМ|РМ).*бр\..*\d{4}\s*година\s*$"),
]
# Наслов на глава: "I. ОПШТИ ОДРЕДБИ", "IV. ПРЕМЕР НА НЕДВИЖНОСТИ"
CHAPTER_RE = re.compile(r"^\s*([IVXLC]+(?:\.\d+)*)\.\s+([А-ШЃЌЉЊЏЅЈ\s,\-]{3,})$")
# "ГЛАВА III.", "Глава I. ОСНОВНИ ОДРЕДБИ", "ОДДЕЛ 1", "Дел први" (името може да е во следниот ред)
SECTION_RE = re.compile(
    r"^\s*(ГЛАВА|Глава|ОДДЕЛ|Оддел|ОТСЕК|Отсек|ДЕЛ|Дел)\s+([IVXLC]+|\d+|[а-ш]+)\.?\s*([А-ШЃЌЉЊЏЅЈ\s,\-]*)$"
)
CAPS_NAME_RE = re.compile(r"^\s*[А-ШЃЌЉЊЏЅЈ][А-ШЃЌЉЊЏЅЈ\s,\-()]{3,}$")


def make_doc_id(title: str) -> str:
    return hashlib.md5(title.strip().lower().encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- парсирање
def _decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1251"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="ignore")


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ").replace("﻿", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not any(r.match(ln) for r in NOISE_RES) and not _is_latin_line(ln)]
    return "\n".join(lines).strip()


def _is_latin_line(line: str) -> bool:
    """Службен весник објавува и албанска верзија (латиница) — ја отфрламе за македонскиот индекс."""
    lat = len(re.findall(r"[A-Za-zËëÇç]", line))
    cyr = len(re.findall(r"[А-Ша-шЃЌЉЊЏЅЈѓќљњџѕј]", line))
    return lat >= 15 and lat > 3 * cyr


def parse_file(filename: str, data: bytes) -> List[str]:
    """Враќа листа од страници (текст). За .txt има една 'страница'."""
    name = filename.lower()
    if name.endswith(".txt"):
        return [_clean(_decode_text(data))]
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [_clean(p.extract_text() or "") for p in reader.pages]
        if not any(pages):
            raise ValueError(
                "PDF-от не содржи текст што може да се прочита (веројатно е скениран). "
                "Користете PDF со текст или .txt."
            )
        return pages
    raise ValueError("Поддржани се само .pdf и .txt датотеки.")


# ---------------------------------------------------------------- chunking
def _is_heading(m: "re.Match") -> bool:
    rest = m.group(2).strip()
    # "Член 5 од овој закон..." е референца во текст, не наслов
    return rest == "" or (rest[0].isupper() and len(rest) <= 160)


def _is_title_line(line: str) -> bool:
    """Краток ред без завршна интерпункција што започнува со голема буква = наслов на член."""
    s = line.strip()
    return (
        3 <= len(s) <= 120
        and s[0].isupper()
        and not s.startswith("(")
        and s[-1] not in ".;:,"
        and not HEADING_RE.match(s)
        and not (len(s) > 4 and s.isupper())  # „ЗА ИЗМЕНУВАЊЕ НА ЗАКОНОТ...“, „ОПШТИ НАЧЕЛА“ не се наслови на член
    )


def _pop_trailing_title(lines: List[str]) -> List[str]:
    """Насловот на член стои НАД „Член N“: го вади од крајот на претходниот член (најмногу 2 реда)."""
    while lines and not lines[-1].strip():
        lines.pop()
    title: List[str] = []
    for _ in range(2):
        if not lines or not _is_title_line(lines[-1]):
            break
        # не крши реченица што продолжува од претходниот ред
        prev = next((ln for ln in reversed(lines[:-1]) if ln.strip()), "")
        if prev and prev.rstrip()[-1:] not in ".;:" and not _is_title_line(prev) and not CHAPTER_RE.match(prev):
            break
        title.insert(0, lines.pop().strip())
        while lines and not lines[-1].strip():
            lines.pop()
    return title


def _split_articles(pages: List[str]):
    articles: List[Dict] = []
    preamble: List[str] = []
    cur = None
    chapter = ""
    want_name = False  # по „ГЛАВА III.“ следниот ред со големи букви е името на главата
    for pno, page in enumerate(pages, start=1):
        for line in page.split("\n"):
            cm = CHAPTER_RE.match(line)
            if cm:
                chapter = f"{cm.group(1)}. {cm.group(2).strip().capitalize()}"
                want_name = False
                continue
            sm = SECTION_RE.match(line)
            if sm:
                name = sm.group(3).strip()
                chapter = f"{sm.group(1).capitalize()} {sm.group(2)}" + (f". {name.capitalize()}" if name else "")
                want_name = not name
                continue
            if want_name and CAPS_NAME_RE.match(line):
                chapter += f". {line.strip().capitalize()}"
                want_name = False
                continue
            want_name = False
            m = HEADING_RE.match(line)
            if m and _is_heading(m):
                num = re.sub(r"\s+", "", m.group(1))
                title = _pop_trailing_title(cur["lines"] if cur else preamble)
                rest = m.group(2).strip()
                if rest:
                    title.append(rest)
                # Еден наслов често важи за група последователни членови -> наследи го
                inherited = cur["title"] if (cur and not title and cur["chapter"] == chapter) else ""
                cur = {
                    "article": f"Член {num}",
                    "title": " ".join(title) or inherited,
                    "chapter": chapter,
                    "page": pno,
                    "lines": [],
                }
                articles.append(cur)
            elif cur is None:
                preamble.append(line)
            else:
                cur["lines"].append(line)
    return articles, "\n".join(preamble).strip()


def _unwrap(text: str) -> str:
    """Спојува редови скршени од PDF-от; задржува нов ред пред ставови „(N)“ и алинеи „-“."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # пре-\nнос
    return re.sub(r"\n(?!\(\d+\)|-\s|\d+\)|\n)", " ", text)


def _paragraph_label(part: str) -> str:
    nums = [int(n) for n in PARA_RE.findall(part)]
    if not nums:
        return ""
    if len(nums) == 1 or nums[0] == nums[-1]:
        return f"Став {nums[0]}"
    return f"Ставови {nums[0]}–{nums[-1]}"


def chunk_document(title: str, pages: List[str], source: str, short: str = "", file: str = "") -> List[Dict]:
    """Враќа листа од {id, text, metadata}. text = „<Назив> — <Член>\\n<содржина>“."""
    doc_id = make_doc_id(title)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.max_chunk_chars,
        chunk_overlap=150,
        # lookahead/lookbehind: „(N)“ останува на почеток на став, „.“/„;“ на крај на реченица
        separators=[r"\n(?=\(\d)", r"\n\n", r"\n", r"(?<=;) ", r"(?<=\.) ", " "],
        is_separator_regex=True,
    )
    articles, preamble = _split_articles(pages)
    raw: List[Dict] = []  # {article, title, chapter, page, body}

    if articles:
        if len(preamble) >= 200:
            for part in splitter.split_text(_unwrap(preamble)):
                raw.append({"article": "Вовед", "page": 1, "body": part})
        for art in articles:
            body = _unwrap("\n".join(art["lines"]).strip())
            if not body:
                continue
            parts = [body] if len(body) <= settings.max_chunk_chars else splitter.split_text(body)
            for part in parts:
                raw.append(
                    {
                        "article": art["article"],
                        "title": art["title"],
                        "chapter": art["chapter"],
                        "page": art["page"],
                        "body": part,
                    }
                )
    else:
        # Документ без членови (пр. интерен правилник во слободен текст) — делови по страница
        n = 0
        for pno, page in enumerate(pages, start=1):
            if not page.strip():
                continue
            for part in splitter.split_text(page):
                n += 1
                raw.append({"article": f"Дел {n}", "page": pno, "body": part})

    chunks: List[Dict] = []
    for i, r in enumerate(raw):
        # Првиот ред (назив — член — наслов) се вградува заедно со текстот: насловот носи многу значење
        head = " — ".join(x for x in (title, r["article"], r.get("title", "")) if x)
        text = f"{head}\n{r['body']}"
        chunks.append(
            {
                "id": f"{doc_id}:{i}",
                "text": text,
                "metadata": {
                    "doc_id": doc_id,
                    "doc_title": title,
                    "doc_short": short or title,
                    "file": file,
                    "article": r["article"],
                    "article_title": r.get("title", ""),
                    "chapter": r.get("chapter", ""),
                    "paragraph": _paragraph_label(r["body"]),
                    "page": int(r["page"]) if len(pages) > 1 else 0,
                    "source": source,
                    "chunk_index": i,
                },
            }
        )
    return chunks
