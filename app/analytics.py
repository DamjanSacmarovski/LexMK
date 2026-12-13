"""Статистика за админ панелот: најчести прашања и прашања по кои следи дополнително прашање.

Секое прашање се запишува како еден JSON ред во data/analytics.jsonl.
„Дополнително прашање“ = истиот корисник (session_id од прелистувачот) поставил ново, различно
прашање во рок од FOLLOWUP_WINDOW_S по претходното -> знак дека одговорот не бил доволно добар.
"""
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .config import BASE_DIR

ANALYTICS_FILE = Path(os.getenv("ANALYTICS_FILE", str(BASE_DIR / "data" / "analytics.jsonl")))
FOLLOWUP_WINDOW_S = int(os.getenv("FOLLOWUP_WINDOW_S", "600"))  # 10 мин

_lock = threading.Lock()


def normalize(q: str) -> str:
    """Клуч за групирање: мали букви, без интерпункција, едно празно место."""
    q = re.sub(r"[^\w\s]", " ", q.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", q).strip()


def log_question(query: str, lang: str, session_id: Optional[str], not_found: bool, error: bool,
                 cached: bool = False, turn: int = 0) -> None:
    rec = {
        "ts": time.time(),
        "sid": (session_id or "")[:100],
        "q": query[:500],
        "lang": lang,
        "not_found": bool(not_found),
        "error": bool(error),
        "cached": bool(cached),
        "turn": turn,  # 0 = ново прашање, N = N-то дополнително прашање во разговорот
    }
    try:
        with _lock:
            ANALYTICS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with ANALYTICS_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as exc:  # статистиката никогаш не смее да го сруши пребарувањето
        print(f"[LexMK] Запишувањето статистика не успеа: {exc}")


def _load() -> List[Dict]:
    if not ANALYTICS_FILE.exists():
        return []
    out = []
    with _lock, ANALYTICS_FILE.open(encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def stats(limit: int = 15) -> Dict:
    records = sorted(_load(), key=lambda r: r.get("ts", 0))
    groups: Dict[str, Dict] = {}
    texts: Dict[str, Counter] = defaultdict(Counter)

    def group(key: str) -> Dict:
        return groups.setdefault(key, {"count": 0, "followups": 0, "not_found": 0, "last_ts": 0,
                                       "followup_examples": []})

    for r in records:
        key = normalize(r.get("q", ""))
        if not key:
            continue
        g = group(key)
        g["count"] += 1
        g["not_found"] += 1 if r.get("not_found") else 0
        g["last_ts"] = max(g["last_ts"], r.get("ts", 0))
        texts[key][r["q"]] += 1

    # дополнителни прашања: последователни прашања во иста сесија
    pairs: List[Dict] = []
    by_session: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        if r.get("sid"):
            by_session[r["sid"]].append(r)
    for rs in by_session.values():
        for prev, nxt in zip(rs, rs[1:]):
            gap = nxt.get("ts", 0) - prev.get("ts", 0)
            kp, kn = normalize(prev.get("q", "")), normalize(nxt.get("q", ""))
            if not kp or kp == kn or gap > FOLLOWUP_WINDOW_S:
                continue  # исто прашање повторно (пр. двоен клик) или нова тема подоцна
            g = groups[kp]
            g["followups"] += 1
            if len(g["followup_examples"]) < 5:
                g["followup_examples"].append(nxt["q"])
            pairs.append({"question": prev["q"], "followup": nxt["q"], "gap_s": round(gap), "ts": nxt.get("ts", 0)})

    def row(key: str) -> Dict:
        g = groups[key]
        return {
            "question": texts[key].most_common(1)[0][0],
            "count": g["count"],
            "followups": g["followups"],
            "followup_rate": round(g["followups"] / g["count"], 2) if g["count"] else 0,
            "not_found": g["not_found"],
            "followup_examples": g["followup_examples"],
            "last_ts": g["last_ts"],
        }

    top = sorted(groups, key=lambda k: (-groups[k]["count"], -groups[k]["last_ts"]))[:limit]
    weak = sorted((k for k in groups if groups[k]["followups"]),
                  key=lambda k: (-groups[k]["followups"] / groups[k]["count"], -groups[k]["followups"]))[:limit]
    total = len(records)
    with_followup = sum(g["followups"] for g in groups.values())
    return {
        "total_questions": total,
        "unique_questions": len(groups),
        "sessions": len(by_session),
        "followups": with_followup,
        "followup_rate": round(with_followup / total, 2) if total else 0,
        "not_found": sum(g["not_found"] for g in groups.values()),
        "followup_window_s": FOLLOWUP_WINDOW_S,
        "top_questions": [row(k) for k in top],
        "weak_answers": [row(k) for k in weak],
        "recent_followups": sorted(pairs, key=lambda p: -p["ts"])[:limit],
    }


def reset() -> None:
    with _lock:
        if ANALYTICS_FILE.exists():
            ANALYTICS_FILE.unlink()
