import re
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple


def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    remove_words = {
        "limited", "ltd", "ltd.", "private", "pvt", "india", "ind",
        "company", "co", "inc", "corp", "corporation",
        "industries", "industry", "enterprises", "enterprise"
    }

    tokens = []
    for token in text.split():
        if token in remove_words:
            continue
        if len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        tokens.append(token)

    return " ".join(tokens).strip()


def compact_text(text: str, max_len: int = 1100) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


def map_dataset(dataset: str) -> List[str]:
    value = (dataset or "both").strip().lower()
    if value in ["master", "master_rag"]:
        return ["master_rag"]
    if value in ["corporate", "corporate_announcements", "new", "new_rag"]:
        return ["corporate_announcements"]
    return ["master_rag", "corporate_announcements"]


def extract_category(content: str) -> str:
    if not content:
        return ""
    match = re.search(r"CATEGORY:\s*([^\n\r]+)", content, re.IGNORECASE)
    if match:
        return match.group(1).strip()[:120]
    return ""


def extract_document(content: str) -> str:
    if not content:
        return ""
    match = re.search(r"DOCUMENT:\s*([^\n\r]+)", content, re.IGNORECASE)
    if match:
        return match.group(1).strip()[:180]
    return ""


def has_number(text: str) -> bool:
    return bool(text and re.search(r"\b\d[\d,\.]*\b", text))


def extract_period_score(text: str) -> int:
    if not text:
        return 0

    t = text.upper()
    score = 0

    qfy_matches = re.findall(r"Q([1-4])\s*[-/]?\s*FY\s*[-]?\s*(\d{2})", t)
    for q, fy in qfy_matches:
        score = max(score, int(fy) * 10 + int(q))

    fy_matches = re.findall(r"FY\s*[-]?\s*(\d{2})", t)
    for fy in fy_matches:
        score = max(score, int(fy) * 10)

    return score


def clean_date_text(date_text: str) -> str:
    if not date_text:
        return ""
    date_text = re.sub(r"\s+", " ", date_text).strip()
    date_text = re.sub(r"(\d{1,2})(st|nd|rd|th)([A-Za-z])", r"\1\2 \3", date_text)
    date_text = re.sub(r"([A-Za-z])(\d{4})", r"\1, \2", date_text)
    return date_text


def extract_as_on_date(text: str) -> str:
    if not text:
        return ""

    patterns = [
        r"Order\s+Book\s+as\s+on\s+([0-9]{1,2}(?:st|nd|rd|th)?\s*[A-Za-z]+\s*,?\s*\d{4})",
        r"As\s+on\s+([0-9]{1,2}(?:st|nd|rd|th)?\s*[A-Za-z]+\s*,?\s*\d{4})",
        r"as\s+of\s+([0-9]{1,2}(?:st|nd|rd|th)?\s*[A-Za-z]+\s*,?\s*\d{4})",
        r"as\s+on\s+([A-Za-z]+\s+[0-9]{1,2},?\s+\d{4})",
        r"as\s+of\s+([A-Za-z]+\s+[0-9]{1,2},?\s+\d{4})",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return clean_date_text(match.group(1))
    return ""


def parse_date_score(date_text: str) -> int:
    if not date_text:
        return 0

    clean = date_text.lower()
    clean = re.sub(r"(st|nd|rd|th)", "", clean)
    clean = clean.replace(",", " ")
    clean = re.sub(r"\s+", " ", clean).strip()

    formats = ["%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"]
    for fmt in formats:
        try:
            dt = datetime.strptime(clean.title(), fmt)
            return int(dt.strftime("%Y%m%d"))
        except Exception:
            pass
    return 0


def normalize_date_key(date_text: str) -> str:
    score = parse_date_score(date_text)
    if score:
        return str(score)
    return re.sub(r"[^a-z0-9]", "", (date_text or "").lower())

def extract_latest_explicit_date_score(text: str) -> int:
    """
    Extract latest actual calendar date from messy RAG text.
    Useful for shareholding tables/charts where dates appear as
    March 2026, 31st March 2026, September 30, 2023, etc.
    Returns YYYYMMDD as int.
    """
    if not text:
        return 0

    clean = re.sub(r"\s+", " ", str(text))
    # Normalize OCR cases like "31 st MARCH, 2026" -> "31st MARCH, 2026".
    clean = re.sub(r"\b(\d{1,2})\s+(st|nd|rd|th)\b", r"\1\2", clean, flags=re.IGNORECASE)
    candidates: List[int] = []

    patterns = [
        r"\b([0-9]{1,2}(?:st|nd|rd|th)?\s+(?:Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December),?\s+20[0-9]{2})\b",
        r"\b((?:Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December)\s+[0-9]{1,2}(?:st|nd|rd|th)?,?\s+20[0-9]{2})\b",
        r"\b((?:Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December)\s+20[0-9]{2})\b",
    ]

    for pattern in patterns:
        for match in re.findall(pattern, clean, flags=re.IGNORECASE):
            value = match
            value = re.sub(r"(st|nd|rd|th)", "", value, flags=re.IGNORECASE)
            value = value.replace("Sept", "Sep")
            value = re.sub(r"\s+", " ", value.replace(",", " ")).strip()

            for fmt in ["%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y", "%B %Y", "%b %Y"]:
                try:
                    dt = datetime.strptime(value.title(), fmt)
                    # Month-year values should behave like month-end for recency ranking.
                    if fmt in ["%B %Y", "%b %Y"]:
                        if dt.month == 12:
                            dt = dt.replace(day=31)
                        else:
                            next_month = dt.replace(month=dt.month + 1, day=1)
                            dt = next_month.replace(day=1)
                            from datetime import timedelta
                            dt = dt - timedelta(days=1)
                    candidates.append(int(dt.strftime("%Y%m%d")))
                    break
                except Exception:
                    continue

    # Short sell-side / factsheet table dates: Mar'26, Mar-26, Mar 26, Dec'25, Sep-25, etc.
    short_month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    for month_txt, yy in re.findall(
        r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[\s'’\-]*(\d{2})\b",
        clean,
        flags=re.IGNORECASE,
    ):
        try:
            month = short_month_map[month_txt.lower()]
            year = 2000 + int(yy)
            if month == 12:
                day = 31
            else:
                from datetime import timedelta
                day = (datetime(year, month + 1, 1) - timedelta(days=1)).day
            candidates.append(int(f"{year:04d}{month:02d}{day:02d}"))
        except Exception:
            pass

    # Indian FY quarter approximation: Q1-FY26 -> Jun-2025, Q2-FY26 -> Sep-2025,
    # Q3-FY26 -> Dec-2025, Q4-FY26 -> Mar-2026.
    for q, _, fy in re.findall(r"\bQ([1-4])\s*[-/]?\s*FY\s*[-/]?\s*(20)?(\d{2})\b", clean, flags=re.IGNORECASE):
        try:
            q_int = int(q)
            fy_year = 2000 + int(fy)
            q_end = {
                1: (fy_year - 1, 6, 30),
                2: (fy_year - 1, 9, 30),
                3: (fy_year - 1, 12, 31),
                4: (fy_year, 3, 31),
            }[q_int]
            candidates.append(int(f"{q_end[0]:04d}{q_end[1]:02d}{q_end[2]:02d}"))
        except Exception:
            pass

    # Full-year FY approximation: FY26 -> 31-Mar-2026.
    for fy in re.findall(r"\bFY\s*[-/]?\s*(?:20)?(\d{2})\b", clean, flags=re.IGNORECASE):
        try:
            year = 2000 + int(fy)
            candidates.append(int(f"{year:04d}0331"))
        except Exception:
            pass

    return max(candidates) if candidates else 0


def is_trend_requested(question: str) -> bool:
    q = (question or "").lower()
    trend_words = [
        "trend", "history", "historical", "over time", "changed", "change",
        "movement", "increase", "decrease", "decline", "improve", "worsen",
        "compare", "comparison", "versus", "vs", "yoy", "qoq", "previous",
        "last few", "past", "from", "to"
    ]
    return any(word in q for word in trend_words)
