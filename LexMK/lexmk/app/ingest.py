"""Парсирање на .pdf/.txt и chunking по членови (Член N) со зачувани метаподатоци."""
import hashlib
import io
import re
from typing import Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

# "Член 42", "ЧЛЕН 42а", "Член 42 Наслов", "Член 42." на почеток на ред
HEADING_RE = re.compile(r"^\s*(?:Член|ЧЛЕН|Чл\.)\s+(\d+\s?[а-шa-z]?)\s*[.:]?\s*(.*)$")
PARA_RE = re.compile(r"^\s*\((\d+)\)", re.MULTILINE)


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
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).rstrip() for ln in text.split("\n")]
    return "\n".join(lines).strip()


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


def _split_articles(pages: List[str]):
    articles: List[Dict] = []
    preamble: List[str] = []
    cur = None
    for pno, page in enumerate(pages, start=1):
        for line in page.split("\n"):
            m = HEADING_RE.match(line)
            if m and _is_heading(m):
                num = re.sub(r"\s+", "", m.group(1))
                cur = {"article": f"Член {num}", "page": pno, "lines": []}
                rest = m.group(2).strip()
                if rest:
                    cur["lines"].append(rest)
                articles.append(cur)
            elif cur is None:
                preamble.append(line)
            else:
                cur["lines"].append(line)
    return articles, "\n".join(preamble).strip()


def _paragraph_label(part: str) -> str:
    nums = [int(n) for n in PARA_RE.findall(part)]
    if not nums:
        return ""
    if len(nums) == 1 or nums[0] == nums[-1]:
        return f"Став {nums[0]}"
    return f"Ставови {nums[0]}–{nums[-1]}"


def chunk_document(title: str, pages: List[str], source: str) -> List[Dict]:
    """Враќа листа од {id, text, metadata}. text = „<Назив> — <Член>\\n<содржина>“."""
    doc_id = make_doc_id(title)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.max_chunk_chars,
        chunk_overlap=150,
        separators=["\n(", "\n\n", "\n", ". ", " "],
    )
    articles, preamble = _split_articles(pages)
    raw: List[Dict] = []  # {article, page, body}

    if articles:
        if len(preamble) >= 200:
            for part in splitter.split_text(preamble):
                raw.append({"article": "Вовед", "page": 1, "body": part})
        for art in articles:
            body = "\n".join(art["lines"]).strip()
            if not body:
                continue
            parts = [body] if len(body) <= settings.max_chunk_chars else splitter.split_text(body)
            for part in parts:
                raw.append({"article": art["article"], "page": art["page"], "body": part})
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
        text = f"{title} — {r['article']}\n{r['body']}"
        chunks.append(
            {
                "id": f"{doc_id}:{i}",
                "text": text,
                "metadata": {
                    "doc_id": doc_id,
                    "doc_title": title,
                    "article": r["article"],
                    "paragraph": _paragraph_label(r["body"]),
                    "page": int(r["page"]) if len(pages) > 1 else 0,
                    "source": source,
                    "chunk_index": i,
                },
            }
        )
    return chunks
