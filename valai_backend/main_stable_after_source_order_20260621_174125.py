import os
import re
import time
import json
import uuid
import traceback
from datetime import datetime
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional, Tuple

import psycopg2
from psycopg2.pool import ThreadedConnectionPool
from psycopg2.extras import RealDictCursor, Json
from pgvector.psycopg2 import register_vector

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from google import genai


# ============================================================
# 1. CONFIGURATION
# ============================================================

from valai_backend.config import (
    APP_NAME,
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
    DB_HOST,
    DB_PORT,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
    EMBEDDING_MODEL_NAME,
    MAX_CONTEXT_CHARS,
    CALC_CONTEXT_CHARS,
    KEYWORD_LIMIT,
    COMPANY_VECTOR_LIMIT,
    GLOBAL_VECTOR_LIMIT,
    FINAL_CHUNK_LIMIT,
    IVFFLAT_PROBES,
    DEBUG_MODE,
)

# ============================================================
# 2. APP INITIALIZATION
# ============================================================

app = FastAPI(title=APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://valoremadvisors.com",
        "https://www.valoremadvisors.com",
        "http://localhost",
        "http://127.0.0.1",
    ],
    allow_origin_regex=r"https?://(.*\.)?valoremadvisors\.com",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

print("Loading embedding model on CPU...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")

print("Initializing Gemini client...")
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

from valai_backend.database import (
    get_db_conn,
    release_db_conn,
    ensure_feedback_table,
)

COMPANY_CACHE: List[Dict[str, str]] = []


# ============================================================
# 3. REQUEST / RESPONSE MODELS
# ============================================================

from valai_backend.schemas import (
    ChatRequest,
    FeedbackRequest,
    FeedbackResponse,
    SourceItem,
    ChatResponse,
)

# ============================================================
# 4. BASIC HELPERS
# ============================================================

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


# ============================================================
# 5. INTENT + PERIOD DETECTION
# ============================================================

from valai_backend.services.intent_detector import (
    INTENT_KEYWORDS,
    detect_query_intent,
    detect_period_preference,
    detect_specific_metric,
)

from valai_backend.services.answer_guard import (
    answer_satisfies_question,
    fallback_answer_for_unsatisfied_question,
    should_force_clean_segment_fallback,
    should_force_segment_fallback_before_llm,
)

from valai_backend.services.answer_quality import (
    should_force_direct_metric_fallback_before_llm,
    fallback_answer_for_direct_metric,
)

# ============================================================
# 6. COMPANY CACHE / MATCHING
# ============================================================

def load_company_cache():
    global COMPANY_CACHE
    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT DISTINCT company_name
                FROM corporate_announcements
                WHERE company_name IS NOT NULL
                  AND LENGTH(TRIM(company_name)) > 1
                ORDER BY company_name;
            """)
            rows = cur.fetchall()

        COMPANY_CACHE = [
            {
                "company_name": row["company_name"],
                "normalized": normalize_text(row["company_name"]),
                "compact": normalize_text(row["company_name"]).replace(" ", "")
            }
            for row in rows
        ]
        print(f"Loaded {len(COMPANY_CACHE)} companies into cache.")
    except Exception as e:
        print(f"Company cache load failed: {str(e)}")
        COMPANY_CACHE = []
    finally:
        release_db_conn(conn)


@app.on_event("startup")
def startup_event():
    load_company_cache()
    ensure_feedback_table()


def find_best_company_match(question: str) -> Tuple[Optional[str], float]:
    global COMPANY_CACHE
    if not COMPANY_CACHE:
        load_company_cache()
    if not COMPANY_CACHE:
        return None, 0.0

    q_norm = normalize_text(question)
    q_compact = q_norm.replace(" ", "")
    best_company = None
    best_score = 0.0

    for item in COMPANY_CACHE:
        cname = item["company_name"]
        c_norm = item["normalized"]
        c_compact = item["compact"]
        if not c_norm:
            continue

        if c_norm in q_norm:
            score = 1.0
        elif c_compact and c_compact in q_compact:
            score = 0.98
        elif q_compact and q_compact in c_compact and len(q_compact) >= 5:
            score = 0.90
        else:
            q_tokens = set(q_norm.split())
            c_tokens = set(c_norm.split())
            overlap = len(q_tokens & c_tokens) / max(len(c_tokens), 1)
            similarity = SequenceMatcher(None, q_norm, c_norm).ratio()
            score = max(overlap, similarity * 0.75)

        if score > best_score:
            best_score = score
            best_company = cname

    if best_score >= 0.45:
        return best_company, best_score
    return None, best_score


def meaningful_company_tokens(text: str) -> List[str]:
    """Return tokens that are safe for company matching."""
    normalized = normalize_text(text)
    stop_words = {
        "the", "and", "of", "for", "in", "to", "ask", "anything", "about",
        "finance", "financial", "services", "service", "engineering", "engineer",
        "industries", "industry", "limited", "ltd", "company", "co"
    }

    tokens = []
    for token in normalized.split():
        if len(token) < 3:
            continue
        if token in stop_words:
            continue
        tokens.append(token)

    return tokens


def resolve_company_hint(company_hint: Optional[str]) -> Tuple[Optional[str], float, str]:
    """
    Strictly resolve a frontend-provided company name to an exact DB company_name.

    Important guard:
    - When frontend sends company_name, never fuzzy-fallback to another company.
    - Example: "Manba Finance" must NOT match "Man Industries" just because "man" is a substring.
    - If no safe match exists, return None and let caller return a no-data answer.
    """
    global COMPANY_CACHE

    hint = (company_hint or "").strip()
    if not hint:
        return None, 0.0, "none"

    if not COMPANY_CACHE:
        load_company_cache()

    hint_norm = normalize_text(hint)
    hint_compact = hint_norm.replace(" ", "")
    hint_tokens = set(meaningful_company_tokens(hint))

    if not hint_norm or not COMPANY_CACHE:
        return None, 0.0, "frontend_company_hint_unmatched"

    # 1) Exact normalized / compact match. Safe for names like "DCW" and full names.
    for item in COMPANY_CACHE:
        c_norm = item.get("normalized") or ""
        c_compact = item.get("compact") or ""

        if hint_norm == c_norm or hint_compact == c_compact:
            return item["company_name"], 1.0, "frontend_company_hint_exact"

    # 2) Safe containment only when the DB company has enough meaningful identity.
    # Avoid matching one-token DB names like "man" inside "manba finance".
    safe_candidates = []

    for item in COMPANY_CACHE:
        c_name = item.get("company_name") or ""
        c_norm = item.get("normalized") or ""
        c_compact = item.get("compact") or ""
        c_tokens = set(meaningful_company_tokens(c_name))

        if not c_norm:
            continue

        # Do not allow short one-token aliases to hijack a longer hinted company.
        if len(c_tokens) < 1:
            continue

        score = 0.0
        reason = ""

        # Hint contains full DB normalized name, but only if DB identity is not tiny.
        if len(c_norm) >= 5 and c_norm in hint_norm:
            score = 0.94
            reason = "db_name_inside_hint"

        # DB name contains full hint. Useful when hint omits "Limited".
        elif len(hint_norm) >= 5 and hint_norm in c_norm:
            score = 0.93
            reason = "hint_inside_db_name"

        # Token coverage. Requires all meaningful hint tokens to be present.
        elif hint_tokens and hint_tokens.issubset(c_tokens):
            score = 0.92
            reason = "hint_tokens_inside_db_tokens"

        # Compact containment for longer names only.
        elif len(hint_compact) >= 6 and len(c_compact) >= 6 and (hint_compact in c_compact or c_compact in hint_compact):
            score = 0.90
            reason = "safe_compact_contains"

        if score:
            safe_candidates.append((item["company_name"], score, reason, len(c_tokens), len(c_norm)))

    if safe_candidates:
        # Prefer highest score, then more specific company name.
        safe_candidates.sort(key=lambda x: (x[1], x[3], x[4]), reverse=True)
        company, score, reason, _, _ = safe_candidates[0]
        return company, score, f"frontend_company_hint_{reason}"

    # 3) No safe match. Do not fallback to fuzzy matching.
    return None, 0.0, "frontend_company_hint_unmatched"



def resolve_company_aliases(company_name: Optional[str], company_hint: Optional[str] = None) -> List[str]:
    """
    Return all DB company_name variants that normalize to the same identity.
    This fixes cases where old rows are stored as "Amara Raja Energy & Mobility"
    but latest rows are stored as "Amara Raja Energy & Mobility Limited".
    Retrieval must use all aliases; otherwise latest data can be missed.
    """
    global COMPANY_CACHE

    if not COMPANY_CACHE:
        load_company_cache()

    seeds = [company_name, company_hint]
    norms = {normalize_text(x) for x in seeds if x and normalize_text(x)}
    compacts = {n.replace(" ", "") for n in norms if n}

    aliases = []
    seen = set()

    for item in COMPANY_CACHE:
        cname = item.get("company_name") or ""
        c_norm = item.get("normalized") or normalize_text(cname)
        c_compact = item.get("compact") or c_norm.replace(" ", "")

        safe_match = False
        if c_norm in norms or c_compact in compacts:
            safe_match = True
        elif any(n and (n in c_norm or c_norm in n) and min(len(n), len(c_norm)) >= 6 for n in norms):
            safe_match = True
        elif any(c and (c in c_compact or c_compact in c) and min(len(c), len(c_compact)) >= 8 for c in compacts):
            safe_match = True

        if safe_match and cname not in seen:
            aliases.append(cname)
            seen.add(cname)

    if company_name and company_name not in seen:
        aliases.insert(0, company_name)

    aliases = sorted(aliases, key=lambda x: (0 if x == company_name else 1, len(x), x))
    return aliases[:12]


def recency_boost_from_text(text: str) -> float:
    """Generic latest-data boost used for all intents."""
    if not text:
        return 0.0

    score = 0.0
    latest_date = extract_latest_explicit_date_score(text)
    if latest_date:
        year = latest_date // 10000
        month = (latest_date // 100) % 100
        score += max(0, year - 2020) * 85
        score += month * 6
        if year <= 2023:
            score -= 120
        elif year == 2024:
            score -= 40

    period_score = extract_period_score(text)
    if period_score:
        fy = period_score // 10
        q = period_score % 10
        score += max(0, fy - 20) * 70
        score += q * 18

    return score

# ============================================================
# 7. CHUNK SCORING
# ============================================================

def compute_chunk_score(chunk: Dict[str, Any], intent_meta: Dict[str, Any], detected_company: Optional[str]) -> float:
    content = chunk.get("content") or ""
    company_name = chunk.get("company_name") or ""
    dataset = chunk.get("dataset") or ""
    method = chunk.get("retrieval_method") or ""
    distance = chunk.get("distance")

    category = extract_category(content)
    document = extract_document(content)
    text = f"{company_name} {document} {category} {content}".lower()

    score = 0.0

    if detected_company and company_name.lower() == detected_company.lower():
        score += 35
    elif detected_company and detected_company.lower() in text:
        score += 20

    if method == "full_year_financial_search":
        score += 95
    elif method == "exact_metric_company_search":
        score += 60
    elif method == "keyword_company_search":
        score += 45
    elif method == "company_vector_search":
        score += 25
    elif method == "global_vector_search":
        score += 8

    for phrase in intent_meta.get("exact_phrases", []):
        if phrase.lower() in text:
            score += 40
    for phrase in intent_meta.get("soft_phrases", []):
        if phrase.lower() in text:
            score += 12

    # Generic latest-data ranking across all intents.
    recency_text = f"{chunk.get('published_date') or ''} {document} {category} {content[:3500]}"
    score += recency_boost_from_text(recency_text)

    primary_intent = intent_meta["primary_intent"]
    period_pref = intent_meta.get("period_preference", {})
    prefer_full_year = period_pref.get("prefer_full_year", False)
    requested_fy = period_pref.get("requested_fy")

    if prefer_full_year:
        if requested_fy:
            fy_patterns = [
                f"fy{requested_fy}", f"fy {requested_fy}", f"fy-{requested_fy}",
                f"fy20{requested_fy}", f"fy 20{requested_fy}", f"fy-20{requested_fy}",
                f"q4-fy{requested_fy}", f"q4 fy{requested_fy}", f"q4/fy{requested_fy}",
                f"q4-fy20{requested_fy}", f"q4 fy20{requested_fy}", f"q4/fy20{requested_fy}",
            ]
            if any(p in text for p in fy_patterns):
                score += 140
        else:
            if re.search(r"\bfy\s*-?\s*26\b|\bfy26\b|\bfy\s*2026\b|\bfy-2026\b", text, re.IGNORECASE):
                score += 80

        if "income statement" in text:
            score += 120
        if "balance sheet" in text and primary_intent in ["debt", "cash_flow"]:
            score += 70
        if "cash flow" in text and primary_intent == "cash_flow":
            score += 90
        if "particulars fy25 fy26" in text or "fy25 fy26 fy27e" in text:
            score += 90
        if "consolidated – inr mn" in text or "consolidated - inr mn" in text or "consolidated inr mn" in text:
            score += 65
        if "full year" in text or "annual report" in text:
            score += 70

        # Strong penalty for interim-only sources when user asked generic/full-year metric.
        if "9m-fy" in text or "9m fy" in text or "9m/" in text:
            score -= 105
        if "h1-fy" in text or "h1 fy" in text or "h1/" in text:
            score -= 85
        if re.search(r"\bq[1-3]\s*[-/]?\s*fy", text, re.IGNORECASE):
            score -= 75

    if primary_intent == "order_book":
        if "order book as on" in text:
            score += 170
        elif "consolidated order book" in text:
            score += 160
        elif "order book across business verticals" in text:
            score += 150
        elif "healthy order book" in text:
            score += 120
        elif "order book" in text:
            score += 100
        elif "order backlog" in text or "backlog" in text:
            score += 75
        if ("order worth" in text or "order received" in text or "order secured" in text or "secured an order" in text) and "order book" not in text and "backlog" not in text:
            score -= 40

    if primary_intent == "revenue":
        if "income statement" in text and "revenue" in text:
            score += 160
        elif "revenue" in text:
            score += 90
        if "sales" in text or "total income" in text:
            score += 65
        if "consolidated revenue across business verticals" in text:
            score += 45
        # For revenue queries, mixed order-book chart chunks should not dominate full-year financial tables.
        if "order book as on" in text:
            score -= 55
        if "consolidated order book" in text:
            score -= 45

    if primary_intent == "segment_contribution":
        if "revenue contribution" in text or "volume contribution" in text:
            score += 240

        if "sales mix" in text or "revenue mix" in text or "volume mix" in text:
            score += 220

        if "product mix" in text or "segment contribution" in text:
            score += 190

        if "share of revenue" in text or "share of volume" in text:
            score += 180

        if "contribution to revenue" in text or "contribution to volume" in text:
            score += 180

        if "agri paper" in text or "agro paper" in text or "agro based paper" in text:
            score += 170

        if "revenue" in text and "volume" in text:
            score += 140

        if ("raw material" in text or "agro-residue" in text or "agro residue" in text) and "revenue" not in text and "volume" not in text:
            score -= 140

    if primary_intent == "growth_drivers":
        # Strongly prioritize strategy/outlook slides over generic financial tables.
        if "business strategies" in text or "business strategy" in text:
            score += 220
        if "growth drivers" in text or "growth outlook" in text or "future growth" in text:
            score += 180
        if "operational highlights" in text:
            score += 120
        if "increasing penetration" in text or "existing markets" in text:
            score += 120
        if "new markets" in text or "diversifying into new markets" in text or "geographic expansion" in text or "network expansion" in text:
            score += 115
        if "technology and digitization" in text or "technology & digitization" in text or "digitization" in text or "paperless onboarding" in text or "digilocker" in text or "straight through processing" in text or " stp " in text:
            score += 110
        if "ev2ws" in text or "ev3ws" in text or "ev2w" in text or "ev3w" in text or "2ws" in text or "3ws" in text:
            score += 100
        if "brand recall" in text or "new customers" in text or "attract new customers" in text:
            score += 95
        if "disbursement" in text or "aum" in text:
            score += 70
        if "dealer" in text or "dealers" in text or "schemes" in text or "professionals" in text:
            score += 55
        # Financial statement tables can provide supporting metrics, but should not dominate strategy chunks.
        if "income statement" in text:
            score -= 35
        if "balance sheet" in text:
            score -= 25

    if primary_intent == "shareholding":
        latest_date_score = extract_latest_explicit_date_score(
            f"{chunk.get('published_date') or ''} {document} {category} {content}"
        )
        if latest_date_score:
            latest_year = latest_date_score // 10000
            latest_month = (latest_date_score // 100) % 100
            # Strong recency weighting for shareholding: latest capital-market slides must beat old filings.
            score += max(0, latest_year - 2020) * 110
            score += latest_month * 6
            if latest_year <= 2023:
                score -= 180

        if any(p in text for p in ["31st march 2026", "31 march 2026", "march 2026", "q4-fy26", "q4 fy26", "fy26"]):
            score += 260

        if any(p in text for p in ["september 2023", "sep 2023", "30 september 2023", "september 30 2023"]):
            score -= 260

        if "shareholding pattern" in text or "share holding pattern" in text:
            score += 180

        if "capital market data" in text:
            score += 120

        if "promoter" in text and ("public" in text or "dii" in text or "diis" in text or "fii" in text or "fiis" in text):
            score += 120

        if "promoter" in text:
            score += 80

        if "fii" in text or "fiis" in text or "dii" in text or "diis" in text:
            score += 65

        if "pledge" in text or "pledged" in text:
            score += 60

    if primary_intent == "profitability":
        if "income statement" in text:
            score += 120
        if "ebitda" in text or "pat" in text or "net profit" in text:
            score += 90
        if "margin" in text:
            score += 50

    if primary_intent in ["debt", "cash_flow", "capex", "valuation", "shareholding"]:
        score += 70

    if has_number(content):
        score += 12
    if dataset == "master_rag":
        score += 8

    category_l = category.lower()
    if "earnings presentation" in category_l:
        score += 18
    elif "investor presentation" in category_l:
        score += 16
    elif "factsheet" in category_l:
        score += 13
    elif "research report" in category_l:
        score += 22 if prefer_full_year else 12
    elif "transcripts" in category_l or "concall" in category_l:
        score += 10
    elif "corporate announcement" in category_l:
        score += 7

    # For reported metrics, prefer company-issued material over third-party research
    # when both contain the same latest period. Research reports are still useful
    # but should not beat company presentations/factsheets/corporate-announcement chunks.
    reported_metric_intents = {
        "shareholding", "revenue", "profitability", "debt",
        "cash_flow", "capex", "order_book"
    }
    if primary_intent in reported_metric_intents:
        if (
            "earnings presentation" in category_l
            or "investor presentation" in category_l
            or "factsheet" in category_l
            or "corporate announcement" in category_l
            or dataset == "corporate_announcements"
        ):
            score += 55
        if "research report" in category_l:
            score -= 18

    score += min(extract_period_score(text), 300) / 20.0

    if distance is not None:
        try:
            score += max(0.0, 25.0 - float(distance) * 25.0)
        except Exception:
            pass

    return round(score, 4)


def sort_and_dedupe_chunks(chunks: List[Dict[str, Any]], intent_meta: Dict[str, Any], detected_company: Optional[str]) -> List[Dict[str, Any]]:
    seen = set()
    unique = []
    for chunk in chunks:
        chunk_id = chunk.get("id")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk["category"] = extract_category(chunk.get("content") or "")
        chunk["document"] = extract_document(chunk.get("content") or "")
        chunk["period_score"] = extract_period_score(chunk.get("content") or "")
        chunk["latest_date_score"] = extract_latest_explicit_date_score(
            f"{chunk.get('published_date') or ''} {chunk.get('document') or ''} {chunk.get('category') or ''} {chunk.get('content') or ''}"
        )
        chunk["final_score"] = compute_chunk_score(chunk, intent_meta, detected_company)
        unique.append(chunk)
    unique.sort(key=lambda x: x.get("final_score", 0), reverse=True)
    return unique


# ============================================================
# 8. RETRIEVAL
# ============================================================

def full_year_financial_search(cur, dataset_filter: List[str], company_names: Optional[List[str]], intent_meta: Dict[str, Any], limit: int = 12) -> List[Dict[str, Any]]:
    if not company_names:
        return []

    primary_intent = intent_meta.get("primary_intent")
    period_pref = intent_meta.get("period_preference", {})
    if not period_pref.get("prefer_full_year"):
        return []

    metric_phrases = {
        "revenue": ["revenue", "sales", "total income", "income from operations"],
        "profitability": ["ebitda", "pat", "net profit", "profit after tax", "pbt", "margin"],
        "debt": ["debt", "borrowings", "balance sheet", "liabilities"],
        "cash_flow": ["cash flow", "cash flows from operations", "free cash flow", "cfo", "fcf"],
        "capex": ["capex", "capital expenditure", "fixed assets", "capital work in progress"],
        "valuation": ["valuation", "target price", "ev/ebitda", "pe", "p/e", "enterprise value"],
    }.get(primary_intent, ["revenue", "ebitda", "pat", "debt", "cash flow"])

    params: List[Any] = [dataset_filter, company_names]

    metric_clause = []
    for phrase in metric_phrases:
        metric_clause.append("content ILIKE %s")
        params.append(f"%{phrase}%")

    requested_fy = period_pref.get("requested_fy")
    fy_clause = ""
    if requested_fy:
        fy_patterns = [
            f"%FY{requested_fy}%", f"%FY {requested_fy}%", f"%FY-{requested_fy}%",
            f"%FY20{requested_fy}%", f"%FY 20{requested_fy}%", f"%FY-20{requested_fy}%",
            f"%Q4-FY{requested_fy}%", f"%Q4/FY{requested_fy}%", f"%Q4 FY{requested_fy}%",
            f"%Q4-FY20{requested_fy}%", f"%Q4/FY20{requested_fy}%", f"%Q4 FY20{requested_fy}%",
        ]
        fy_sub = []
        for pattern in fy_patterns:
            fy_sub.append("content ILIKE %s")
            params.append(pattern)
        fy_clause = " AND (" + " OR ".join(fy_sub) + ")"

    params.append(limit)

    sql = f"""
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            NULL::float AS distance,
            'full_year_financial_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND company_name = ANY(%s)
          AND ({' OR '.join(metric_clause)})
          AND (
                content ILIKE '%%income statement%%'
             OR content ILIKE '%%balance sheet%%'
             OR content ILIKE '%%cash flow%%'
             OR content ILIKE '%%particulars FY25 FY26%%'
             OR content ILIKE '%%FY25 FY26 FY27E%%'
             OR content ILIKE '%%Q4-FY26/FY26%%'
             OR content ILIKE '%%Q4 FY26%%'
             OR content ILIKE '%%FY26%%'
             OR content ILIKE '%%full year%%'
             OR content ILIKE '%%annual report%%'
          )
          {fy_clause}
        ORDER BY
            CASE
                WHEN content ILIKE '%%Q4-FY26/FY26%%' THEN 1
                WHEN content ILIKE '%%Q4-FY26%%' THEN 2
                WHEN content ILIKE '%%income statement%%' THEN 3
                WHEN content ILIKE '%%particulars FY25 FY26%%' THEN 4
                WHEN content ILIKE '%%FY25 FY26 FY27E%%' THEN 5
                WHEN content ILIKE '%%FY26%%' THEN 6
                WHEN content ILIKE '%%annual report%%' THEN 7
                ELSE 20
            END ASC,
            CASE WHEN dataset = 'master_rag' THEN 1 ELSE 2 END ASC,
            id DESC
        LIMIT %s;
    """

    cur.execute(sql, params)
    return cur.fetchall()


def exact_metric_company_search(cur, dataset_filter: List[str], company_names: Optional[List[str]], intent_meta: Dict[str, Any], limit: int = KEYWORD_LIMIT) -> List[Dict[str, Any]]:
    if not company_names:
        return []
    phrases = intent_meta.get("exact_phrases", [])
    if not phrases:
        return []

    phrase_clauses = []
    params: List[Any] = [dataset_filter, company_names]
    for phrase in phrases:
        phrase_clauses.append("content ILIKE %s")
        params.append(f"%{phrase}%")
    phrase_sql = "(" + " OR ".join(phrase_clauses) + ")"
    params.append(limit)

    sql = f"""
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            NULL::float AS distance,
            'exact_metric_company_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND company_name = ANY(%s)
          AND {phrase_sql}
        ORDER BY
            CASE
                WHEN content ILIKE '%%31st March 2026%%' OR content ILIKE '%%31 st MARCH, 2026%%' OR content ILIKE '%%March 2026%%' OR content ILIKE '%%Mar-26%%' OR content ILIKE '%%Mar''26%%' OR content ILIKE '%%Q4FY26%%' OR content ILIKE '%%Q4-FY26%%' OR content ILIKE '%%Q4/FY26%%' THEN 1
                WHEN content ILIKE '%%Dec-25%%' OR content ILIKE '%%Dec''25%%' OR content ILIKE '%%December 2025%%' OR content ILIKE '%%Q3FY26%%' OR content ILIKE '%%Q3-FY26%%' OR content ILIKE '%%Q3/FY26%%' THEN 2
                WHEN content ILIKE '%%Sep-25%%' OR content ILIKE '%%Sep''25%%' OR content ILIKE '%%September 2025%%' OR content ILIKE '%%Q2FY26%%' OR content ILIKE '%%Q2-FY26%%' OR content ILIKE '%%Q2/FY26%%' THEN 3
                WHEN content ILIKE '%%Jun-25%%' OR content ILIKE '%%Jun''25%%' OR content ILIKE '%%June 2025%%' OR content ILIKE '%%Q1FY26%%' OR content ILIKE '%%Q1-FY26%%' OR content ILIKE '%%Q1/FY26%%' THEN 4
                WHEN content ILIKE '%%FY26%%' OR content ILIKE '%%FY 26%%' OR content ILIKE '%%FY-26%%' THEN 5
                WHEN content ILIKE '%%FY25%%' OR content ILIKE '%%FY 25%%' OR content ILIKE '%%FY-25%%' OR content ILIKE '%%March 2025%%' OR content ILIKE '%%Mar-25%%' OR content ILIKE '%%Mar''25%%' THEN 6
                WHEN content ILIKE '%%FY24%%' OR content ILIKE '%%FY 24%%' OR content ILIKE '%%FY-24%%' THEN 20
                WHEN content ILIKE '%%FY23%%' OR content ILIKE '%%FY 23%%' OR content ILIKE '%%FY-23%%' THEN 30
                ELSE 10
            END ASC,
            CASE
                WHEN content ILIKE '%%shareholding pattern%%' THEN 1
                WHEN content ILIKE '%%share holding pattern%%' THEN 2
                WHEN content ILIKE '%%capital market data%%' THEN 3
                WHEN content ILIKE '%%promoter%%' AND (content ILIKE '%%public%%' OR content ILIKE '%%dii%%' OR content ILIKE '%%diis%%') THEN 4
                WHEN content ILIKE '%%business strategies%%' THEN 5
                WHEN content ILIKE '%%growth drivers%%' THEN 6
                WHEN content ILIKE '%%operational highlights%%' THEN 7
                WHEN content ILIKE '%%increasing penetration%%' THEN 4
                WHEN content ILIKE '%%technology and digitization%%' THEN 5
                WHEN content ILIKE '%%technology & digitization%%' THEN 6
                WHEN content ILIKE '%%new markets%%' THEN 7
                WHEN content ILIKE '%%brand recall%%' THEN 8
                WHEN content ILIKE '%%income statement%%' THEN 9
                WHEN content ILIKE '%%Q4-FY26/FY26%%' THEN 10
                WHEN content ILIKE '%%order book as on%%' THEN 11
                WHEN content ILIKE '%%consolidated order book%%' THEN 12
                WHEN content ILIKE '%%order book across business verticals%%' THEN 13
                WHEN content ILIKE '%%healthy order book%%' THEN 14
                WHEN content ILIKE '%%consolidated revenue%%' THEN 15
                WHEN content ILIKE '%%revenue across business verticals%%' THEN 16
                WHEN content ILIKE '%%order book position%%' THEN 17
                WHEN content ILIKE '%%order book stood%%' THEN 18
                WHEN content ILIKE '%%order book stands%%' THEN 19
                WHEN content ILIKE '%%order book of%%' THEN 20
                WHEN content ILIKE '%%order book%%' THEN 21
                WHEN content ILIKE '%%revenue%%' THEN 22
                WHEN content ILIKE '%%ebitda%%' THEN 23
                WHEN content ILIKE '%%pat%%' THEN 24
                WHEN content ILIKE '%%net profit%%' THEN 25
                WHEN content ILIKE '%%net debt%%' THEN 26
                WHEN content ILIKE '%%capex%%' THEN 27
                ELSE 40
            END ASC,
            CASE WHEN dataset = 'master_rag' THEN 1 ELSE 2 END ASC,
            id DESC
        LIMIT %s;
    """
    cur.execute(sql, params)
    return cur.fetchall()


def keyword_company_search(cur, dataset_filter: List[str], company_names: Optional[List[str]], intent_meta: Dict[str, Any], limit: int = KEYWORD_LIMIT) -> List[Dict[str, Any]]:
    if not company_names:
        return []

    phrases = list(dict.fromkeys(intent_meta.get("exact_phrases", []) + intent_meta.get("soft_phrases", [])))
    if not phrases:
        phrases = ["revenue", "sales", "ebitda", "pat", "profit", "debt", "capex", "business strategies", "growth drivers"]

    keyword_clauses = []
    params: List[Any] = [dataset_filter, company_names]
    for phrase in phrases:
        keyword_clauses.append("content ILIKE %s")
        params.append(f"%{phrase}%")
    keyword_sql = " OR ".join(keyword_clauses)
    params.append(limit)

    sql = f"""
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            NULL::float AS distance,
            'keyword_company_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND company_name = ANY(%s)
          AND ({keyword_sql})
        ORDER BY CASE WHEN dataset = 'master_rag' THEN 1 ELSE 2 END ASC, id DESC
        LIMIT %s;
    """
    cur.execute(sql, params)
    return cur.fetchall()


def company_vector_search(cur, question_vector: List[float], dataset_filter: List[str], company_names: Optional[List[str]], limit: int = COMPANY_VECTOR_LIMIT) -> List[Dict[str, Any]]:
    if not company_names or limit <= 0:
        return []

    sql = """
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            embedding <=> %s::vector AS distance,
            'company_vector_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND embedding IS NOT NULL
          AND company_name = ANY(%s)
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    params = [question_vector, dataset_filter, company_names, question_vector, limit]
    cur.execute(sql, params)
    return cur.fetchall()


def global_vector_search(cur, question_vector: List[float], dataset_filter: List[str], limit: int = GLOBAL_VECTOR_LIMIT) -> List[Dict[str, Any]]:
    if limit <= 0:
        return []

    sql = """
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            embedding <=> %s::vector AS distance,
            'global_vector_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    params = [question_vector, dataset_filter, question_vector, limit]
    cur.execute(sql, params)
    return cur.fetchall()


def retrieve_chunks(question: str, dataset: str, company_hint: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    dataset_filter = map_dataset(dataset)

    forced_company, forced_score, company_source = resolve_company_hint(company_hint)

    # Strong guard: if frontend provided company_name but it could not be safely
    # resolved to a DB company, do not fall back to another company from the question.
    if company_hint and not forced_company:
        intent_meta = detect_query_intent(question)
        period_pref = detect_period_preference(question, intent_meta["primary_intent"])
        intent_meta["period_preference"] = period_pref
        trend_requested = is_trend_requested(question)
        intent_meta["trend_requested"] = trend_requested

        meta = {
            "dataset_received": dataset,
            "dataset_filter_used": dataset_filter,
            "detected_company": None,
            "company_match_score": 0.0,
            "company_source": company_source,
            "frontend_company_hint": company_hint,
            "company_guard_blocked_fallback": True,
            "primary_intent": intent_meta["primary_intent"],
            "matched_intents": intent_meta["matched_intents"],
            "period_preference": period_pref,
            "trend_requested": trend_requested,
            "exact_phrases_used": intent_meta["exact_phrases"],
            "soft_phrases_used": intent_meta["soft_phrases"],
            "full_year_chunks": 0,
            "exact_chunks": 0,
            "keyword_chunks": 0,
            "company_vector_chunks": 0,
            "global_vector_chunks": 0,
            "final_chunks": 0,
        }
        return [], meta

    if forced_company:
        company_name, company_score = forced_company, forced_score
    else:
        company_name, company_score = find_best_company_match(question)
        company_source = "question_text"

    company_aliases = resolve_company_aliases(company_name, company_hint)

    intent_meta = detect_query_intent(question)
    period_pref = detect_period_preference(question, intent_meta["primary_intent"])
    intent_meta["period_preference"] = period_pref
    trend_requested = is_trend_requested(question)
    intent_meta["trend_requested"] = trend_requested

    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            full_year_chunks = full_year_financial_search(
                cur=cur,
                dataset_filter=dataset_filter,
                company_names=company_aliases,
                intent_meta=intent_meta,
                limit=12,
            )

            exact_limit = KEYWORD_LIMIT
            if intent_meta.get("primary_intent") == "shareholding":
                # Shareholding charts may have multiple historical rows; fetch more and rank by latest actual date.
                exact_limit = max(KEYWORD_LIMIT, 50)
            elif period_pref.get("explicit_fy") or period_pref.get("prefer_full_year"):
                exact_limit = max(KEYWORD_LIMIT, 30)

            exact_chunks = exact_metric_company_search(
                cur=cur,
                dataset_filter=dataset_filter,
                company_names=company_aliases,
                intent_meta=intent_meta,
                limit=exact_limit,
            )

            # Skip expensive retrieval if exact/full-year retrieval is strong.
            if len(full_year_chunks) + len(exact_chunks) >= 5:
                keyword_chunks = []
                company_vector_chunks = []
                global_vector_chunks = []
            else:
                keyword_chunks = keyword_company_search(
                    cur=cur,
                    dataset_filter=dataset_filter,
                    company_names=company_aliases,
                    intent_meta=intent_meta,
                    limit=KEYWORD_LIMIT,
                )

                question_vector = embedding_model.encode(
                    question,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                ).tolist()

                try:
                    cur.execute(f"SET ivfflat.probes = {int(IVFFLAT_PROBES)};")
                except Exception as e:
                    print(f"Could not set ivfflat.probes: {str(e)}")

                company_vector_chunks = company_vector_search(
                    cur=cur,
                    question_vector=question_vector,
                    dataset_filter=dataset_filter,
                    company_names=company_aliases,
                    limit=COMPANY_VECTOR_LIMIT,
                )

                if company_name:
                    global_vector_chunks = []
                else:
                    global_vector_chunks = global_vector_search(
                        cur=cur,
                        question_vector=question_vector,
                        dataset_filter=dataset_filter,
                        limit=GLOBAL_VECTOR_LIMIT,
                    )

        combined = full_year_chunks + exact_chunks + keyword_chunks + company_vector_chunks + global_vector_chunks
        ranked = sort_and_dedupe_chunks(chunks=combined, intent_meta=intent_meta, detected_company=company_name)
        final_chunks = ranked[:FINAL_CHUNK_LIMIT]

        meta = {
            "dataset_received": dataset,
            "dataset_filter_used": dataset_filter,
            "detected_company": company_name,
            "company_match_score": round(company_score, 3),
            "company_source": company_source,
            "frontend_company_hint": company_hint,
            "company_aliases_used": company_aliases,
            "primary_intent": intent_meta["primary_intent"],
            "matched_intents": intent_meta["matched_intents"],
            "period_preference": period_pref,
            "trend_requested": trend_requested,
            "exact_phrases_used": intent_meta["exact_phrases"],
            "soft_phrases_used": intent_meta["soft_phrases"],
            "full_year_chunks": len(full_year_chunks),
            "exact_chunks": len(exact_chunks),
            "keyword_chunks": len(keyword_chunks),
            "company_vector_chunks": len(company_vector_chunks),
            "global_vector_chunks": len(global_vector_chunks),
            "final_chunks": len(final_chunks),
        }

        return final_chunks, meta

    finally:
        release_db_conn(conn)


# ============================================================
# 9. SIMPLE FAST EXTRACTION HELPERS
# ============================================================

def unit_to_mn_cr(value: float, unit: str) -> Tuple[Optional[float], Optional[float]]:
    unit = (unit or "").lower()
    if unit in ["mn", "million", "millions"]:
        return value, value / 10
    if unit in ["cr", "crore", "crores"]:
        return value * 10, value
    if unit in ["bn", "billion", "billions"]:
        return value * 1000, value * 100
    return None, None


def extract_amount_in_window(window: str) -> Optional[Dict[str, Any]]:
    if not window:
        return None

    patterns = [
        r"(?:~|approximately|around)?\s*(?:INR|Rs\.?|₹)\s*([\d,]+(?:\.\d+)?)\s*(Mn|Million|Millions|Cr|Crore|Crores|Bn|Billion|Billions)",
        r"(?:~|approximately|around)?\s*([\d,]+(?:\.\d+)?)\s*(Mn|Million|Millions|Cr|Crore|Crores|Bn|Billion|Billions)",
    ]

    for pattern in patterns:
        match = re.search(pattern, window, re.IGNORECASE)
        if not match:
            continue
        try:
            value = float(match.group(1).replace(",", ""))
        except Exception:
            continue
        unit = match.group(2)
        mn_value, cr_value = unit_to_mn_cr(value, unit)
        if mn_value is None and cr_value is None:
            continue
        return {"mn": mn_value, "cr": cr_value, "unit": unit, "raw_value": match.group(0).strip()}
    return None


def extract_percentage_in_window(window: str) -> Optional[Dict[str, Any]]:
    if not window:
        return None
    match = re.search(r"(-?\d{1,3}(?:\.\d+)?)\s*%", window)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except Exception:
        return None
    return {"percentage": value, "raw_value": match.group(0).strip()}


def get_metric_window(text: str, phrases: List[str], before: int = 140, after: int = 650) -> Optional[str]:
    if not text:
        return None
    clean = re.sub(r"\s+", " ", text)
    lower = clean.lower()
    positions = []
    for phrase in phrases:
        idx = lower.find(phrase.lower())
        if idx >= 0:
            positions.append(idx)
    if not positions:
        return None
    pos = min(positions)
    start = max(0, pos - before)
    end = min(len(clean), pos + after)
    return clean[start:end]


def extract_order_book_amount_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Only direct/simple order-book values. Complex chart/table calculations go to Gemini."""
    if not text:
        return None
    window = get_metric_window(
        text,
        ["healthy order book", "order book position", "order book stood", "order book stands", "order book", "order backlog", "backlog"],
        before=140,
        after=700,
    )
    if not window:
        return None
    return extract_amount_in_window(window)


def extract_generic_metric_from_text(text: str, metric_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    metric_key = metric_meta.get("metric_key")
    phrases = metric_meta.get("phrases", [])
    percentage = metric_meta.get("percentage", False)

    if metric_key == "order_book":
        return extract_order_book_amount_from_text(text)

    window = get_metric_window(text, phrases, before=140, after=650)
    if not window:
        return None

    if percentage:
        pct = extract_percentage_in_window(window)
        if pct:
            return pct

    amount = extract_amount_in_window(window)
    if amount:
        return amount

    if metric_meta.get("ratio"):
        match = re.search(r"(-?\d{1,3}(?:\.\d+)?)\s*x", window, re.IGNORECASE)
        if match:
            return {"ratio": float(match.group(1)), "raw_value": match.group(0).strip()}

    return None


# ============================================================
# 10. ROUTE COMPLEX CALCULATIONS TO GEMINI
# ============================================================

def should_use_gemini_calculation(question: str, chunks: List[Dict[str, Any]], retrieval_meta: Dict[str, Any]) -> bool:
    q = question.lower()
    intent = retrieval_meta.get("primary_intent", "")
    period_pref = retrieval_meta.get("period_preference", {})

    calculation_sensitive_intents = {"order_book", "revenue", "profitability", "debt", "cash_flow", "capex", "valuation", "shareholding"}
    if intent not in calculation_sensitive_intents:
        return False

    # Shareholding is usually stored in charts/tables; avoid fragile regex extraction.
    if intent == "shareholding":
        return True

    explicit_calculation_words = [
        "calculate", "calculated", "sum", "total", "add", "breakup", "break-up", "split",
        "segment", "segments", "business verticals", "verticals", "pie chart", "chart", "table"
    ]
    if any(word in q for word in explicit_calculation_words):
        return True

    # If generic/full-year financial metric and source has FY table, let Gemini read the table.
    if period_pref.get("prefer_full_year") and intent in {"revenue", "profitability", "debt", "cash_flow", "capex", "valuation"}:
        for chunk in chunks[:8]:
            text = re.sub(r"\s+", " ", chunk.get("content") or "").lower()
            if (
                "income statement" in text
                or "balance sheet" in text
                or "cash flow" in text
                or "particulars fy25 fy26" in text
                or "fy25 fy26 fy27e" in text
            ):
                return True

    complex_source_phrases = [
        "order book as on", "consolidated order book across business verticals",
        "order book across business verticals", "consolidated revenue across business verticals",
        "revenue across business verticals", "business verticals", "segment revenue",
        "revenue mix", "order book mix", "breakup", "split"
    ]

    for chunk in chunks[:8]:
        text = re.sub(r"\s+", " ", chunk.get("content") or "").lower()
        has_complex_phrase = any(phrase in text for phrase in complex_source_phrases)
        percentages = re.findall(r"\b\d{1,3}(?:\.\d+)?\s*%", text)
        large_numbers = re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{4,7}\b", text)
        if has_complex_phrase and len(large_numbers) >= 3 and len(percentages) >= 3:
            return True

    return False


# ============================================================
# 11. FAST DIRECT ANSWER LAYER
# ============================================================

def build_metric_record(chunk: Dict[str, Any], amount: Dict[str, Any], metric_meta: Dict[str, Any]) -> Dict[str, Any]:
    content = chunk.get("content") or ""
    as_on = extract_as_on_date(content)
    if not as_on:
        doc = chunk.get("document") or ""
        as_on = doc if doc else "the reported period"

    date_score = parse_date_score(as_on)
    category = chunk.get("category") or ""
    category_l = category.lower()

    source_quality = 0
    if "earnings presentation" in category_l:
        source_quality = 6
    elif "investor presentation" in category_l:
        source_quality = 5
    elif "factsheet" in category_l:
        source_quality = 4
    elif "research report" in category_l:
        source_quality = 4
    elif "transcripts" in category_l or "concall" in category_l:
        source_quality = 3

    note = ""
    content_l = content.lower()
    if metric_meta.get("metric_key") == "order_book":
        if "not including client forecasts" in content_l or "signed lois" in content_l:
            note = " This excludes client forecasts of the EMS division and signed LOIs for Transportation products."

    return {
        "source_id": chunk.get("id"),
        "company": chunk.get("company_name"),
        "document": chunk.get("document"),
        "category": category,
        "dataset": chunk.get("dataset"),
        "as_on": as_on,
        "date_score": date_score,
        "source_quality": source_quality,
        "metric_key": metric_meta.get("metric_key"),
        "metric_label": metric_meta.get("metric_label"),
        "mn": amount.get("mn"),
        "cr": amount.get("cr"),
        "percentage": amount.get("percentage"),
        "ratio": amount.get("ratio"),
        "raw_value": amount.get("raw_value"),
        "note": note,
        "score": chunk.get("final_score", 0),
        "period_score": chunk.get("period_score", 0),
    }


def dedupe_metric_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped = []
    seen = set()
    for item in records:
        date_key = normalize_date_key(item.get("as_on", ""))
        value_key = (item.get("metric_key"), date_key)
        if value_key in seen:
            continue
        seen.add(value_key)
        deduped.append(item)
    return deduped


def format_metric_value(item: Dict[str, Any]) -> str:
    if item.get("mn") is not None and item.get("cr") is not None:
        return f"~INR {item['mn']:,.0f} Mn (~INR {item['cr']:,.1f} Cr)"
    if item.get("cr") is not None:
        return f"~INR {item['cr']:,.1f} Cr"
    if item.get("percentage") is not None:
        return f"{item['percentage']:,.2f}%"
    if item.get("ratio") is not None:
        return f"{item['ratio']:,.2f}x"
    return item.get("raw_value") or "the reported value"


def try_fast_metric_answer(question: str, chunks: List[Dict[str, Any]], retrieval_meta: Dict[str, Any]) -> Optional[str]:
    intent = retrieval_meta.get("primary_intent")
    company = retrieval_meta.get("detected_company") or "the company"
    period_pref = retrieval_meta.get("period_preference", {})

    if intent not in ["order_book", "revenue", "profitability", "debt", "cash_flow", "capex", "valuation", "shareholding"]:
        return None

    # Shareholding values are usually in charts/tables and label-value pairing matters.
    # Always route shareholding questions to Gemini instead of regex extraction.
    if intent == "shareholding":
        return None

    # Full-year financial tables should go to Gemini, because rows like
    # "Revenue 7,427 9,627 11,360" do not contain units beside each value.
    if period_pref.get("prefer_full_year") and intent in {"revenue", "profitability", "debt", "cash_flow", "capex", "valuation"}:
        for chunk in chunks[:8]:
            text = (chunk.get("content") or "").lower()
            if "income statement" in text or "balance sheet" in text or "cash flow" in text or "fy25 fy26" in text:
                return None

    metric_meta = detect_specific_metric(question, intent)
    extracted = []
    for chunk in chunks:
        content = chunk.get("content") or ""
        amount = extract_generic_metric_from_text(content, metric_meta)
        if not amount:
            continue
        extracted.append(build_metric_record(chunk, amount, metric_meta))

    if not extracted:
        return None

    extracted.sort(
        key=lambda x: (x.get("date_score", 0), x.get("period_score", 0), x.get("source_quality", 0), x.get("score", 0)),
        reverse=True,
    )
    extracted = dedupe_metric_records(extracted)
    if not extracted:
        return None

    latest = extracted[0]
    trend = extracted[1:4]
    metric_label = latest.get("metric_label") or "metric"
    value_text = format_metric_value(latest)

    answer = (
        f"Based on the latest available retrieved source, **{company}** reported "
        f"**{metric_label}** of **{value_text}** as of **{latest['as_on']}**."
        f"{latest['note']}\n\n"
    )

    if trend:
        answer += f"**Recent {metric_label} trend:**\n"
        for item in trend:
            answer += f"- **{item['as_on']}**: {format_metric_value(item)}\n"
        answer += "\n"

    return clean_final_answer(answer)



# ============================================================
# 12. SOURCE URL / EVIDENCE HELPERS
# ============================================================

def normalize_source_key(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def file_extension_from_url(url: str) -> str:
    if not url:
        return ""
    clean = url.split("?")[0].split("#")[0]
    if "." not in clean:
        return ""
    return clean.rsplit(".", 1)[-1].lower()[:12]


def extract_source_period_from_text(text: str) -> str:
    if not text:
        return ""

    patterns = [
        r"AS\s+ON\s+([0-9]{1,2}\s*(?:st|nd|rd|th)?\s*[A-Za-z]+,?\s*\d{4})",
        r"As\s+ON\s+([0-9]{1,2}\s*(?:st|nd|rd|th)?\s*[A-Za-z]+,?\s*\d{4})",
        r"as\s+on\s+([0-9]{1,2}\s*(?:st|nd|rd|th)?\s*[A-Za-z]+,?\s*\d{4})",
        r"as\s+of\s+([0-9]{1,2}\s*(?:st|nd|rd|th)?\s*[A-Za-z]+,?\s*\d{4})",
        r"\b(Mar|Jun|Sep|Dec|March|June|September|December)[\s'\-]*(\d{2})\b",
        r"\b(Q[1-4]\s*[-/]?\s*FY\s*[-]?\s*\d{2})\b",
        r"\b(Q[1-4]FY\d{2})\b",
        r"\b(FY\s*[-]?\s*\d{2})\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        if len(match.groups()) >= 2 and match.group(2):
            return f"{match.group(1).title()}-{match.group(2)}"
        return clean_date_text(match.group(1))

    return ""


def source_match_score(chunk: Dict[str, Any], source_row: Dict[str, Any]) -> float:
    chunk_company = normalize_source_key(chunk.get("company_name") or "")
    chunk_doc = normalize_source_key(chunk.get("document") or extract_document(chunk.get("content") or ""))
    chunk_cat = normalize_source_key(chunk.get("category") or extract_category(chunk.get("content") or ""))
    chunk_text = normalize_source_key((chunk.get("content") or "")[:1400])

    src_company = source_row.get("company_norm") or normalize_source_key(source_row.get("company_name") or "")
    src_doc = source_row.get("document_norm") or normalize_source_key(source_row.get("document_title") or "")
    src_cat = source_row.get("category_norm") or normalize_source_key(source_row.get("category") or "")

    score = 0.0

    if chunk_company and src_company and (chunk_company == src_company or chunk_company in src_company or src_company in chunk_company):
        score += 100
    else:
        return 0.0

    if chunk_cat and src_cat:
        if chunk_cat == src_cat:
            score += 70
        elif chunk_cat in src_cat or src_cat in chunk_cat:
            score += 45

    if chunk_doc and src_doc:
        if chunk_doc == src_doc:
            score += 110
        elif chunk_doc in src_doc or src_doc in chunk_doc:
            score += 85
        else:
            chunk_tokens = set(chunk_doc.split())
            src_tokens = set(src_doc.split())
            overlap = len(chunk_tokens & src_tokens) / max(len(chunk_tokens | src_tokens), 1)
            score += overlap * 60

    # If document title appears in the chunk text, this is a strong match.
    if src_doc and len(src_doc) >= 4 and src_doc in chunk_text:
        score += 70

    # Prefer the same reported period.
    chunk_period = normalize_source_key(extract_source_period_from_text((chunk.get("document") or "") + " " + (chunk.get("content") or "")))
    src_period = normalize_source_key(source_row.get("document_title") or "")
    if chunk_period and src_period and (chunk_period in src_period or src_period in chunk_period):
        score += 80

    # Prefer company-issued files for reported company metrics.
    category = (source_row.get("category") or "").lower()
    if "earnings presentation" in category or "earning presentation" in category:
        score += 25
    elif "investor presentation" in category:
        score += 22
    elif "factsheet" in category:
        score += 20
    elif "annual report" in category:
        score += 15
    elif "research report" in category:
        score += 8

    return round(score, 4)


def fetch_source_file_candidates(company_names: List[str]) -> List[Dict[str, Any]]:
    clean_companies = [c for c in dict.fromkeys(company_names) if c]
    if not clean_companies:
        return []

    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT
                    id,
                    company_name,
                    company_norm,
                    category,
                    category_norm,
                    document_title,
                    document_norm,
                    file_url,
                    upload_date,
                    file_ext
                FROM rag_source_files
                WHERE company_norm = ANY(%s)
                   OR company_name = ANY(%s)
                ORDER BY id DESC;
            """, ([normalize_source_key(c) for c in clean_companies], clean_companies))
            return cur.fetchall()
    except Exception as e:
        # Source URLs are confidence metadata. If source table is not imported yet,
        # the chat answer should still work.
        print(f"Source file lookup skipped/failed: {str(e)}")
        return []
    finally:
        release_db_conn(conn)




def source_quality_rank(source: Dict[str, Any]) -> int:
    category = normalize_text(str(source.get("category") or ""))
    title = normalize_text(str(source.get("title") or source.get("document") or ""))
    dataset = normalize_text(str(source.get("dataset") or ""))

    # Evidence card display priority:
    # Company-issued documents first, third-party research last.
    if "earnings presentation" in category or "earning presentation" in category:
        return 0

    if "investor presentation" in category:
        return 1

    if "factsheet" in category or "fact sheet" in category:
        return 2

    if "annual report" in category:
        return 3

    if "transcripts" in category or "transcript" in category or "concall" in category or "conference call" in category:
        return 4

    if "corporate" in dataset or "corporate announcement" in category:
        return 5

    if "summary sheet" in category:
        return 6

    if "research report" in category or "result update" in title or "initiation" in title:
        return 9

    return 7

def source_period_rank(source: Dict[str, Any]) -> int:
    combined = " ".join([
        str(source.get("period") or ""),
        str(source.get("document") or ""),
        str(source.get("title") or ""),
        str(source.get("snippet") or "")[:250],
    ])

    try:
        return extract_latest_explicit_date_score(combined) or extract_period_score(combined) or 0
    except Exception:
        return 0


def sort_response_sources_by_quality(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        sources,
        key=lambda s: (
            source_quality_rank(s),
            -source_period_rank(s),
            str(s.get("title") or s.get("document") or ""),
        )
    )


def build_response_sources(chunks: List[Dict[str, Any]], retrieval_meta: Dict[str, Any], limit: int = 4) -> List[Dict[str, Any]]:
    if not chunks:
        return []

    company_names = []
    company_names.extend(retrieval_meta.get("company_aliases_used") or [])
    for chunk in chunks[:limit * 3]:
        if chunk.get("company_name"):
            company_names.append(chunk.get("company_name"))

    source_candidates = fetch_source_file_candidates(company_names)

    sources = []
    seen_keys = set()

    for chunk in chunks[:limit * 3]:
        content = chunk.get("content") or ""
        document = chunk.get("document") or extract_document(content) or "Source"
        category = chunk.get("category") or extract_category(content) or ""
        period = extract_source_period_from_text(content) or extract_source_period_from_text(document) or document

        best_source = None
        best_score = 0.0
        for row in source_candidates:
            score = source_match_score(chunk, row)
            if score > best_score:
                best_score = score
                best_source = row

        # Keep low-confidence URL matches out to avoid wrong PDFs.
        url = None
        title = document
        file_ext = ""
        if best_source and best_score >= 150:
            url = best_source.get("file_url")
            title = best_source.get("document_title") or document
            file_ext = best_source.get("file_ext") or file_extension_from_url(url or "")

        unique_key = url or f"chunk:{chunk.get('id')}"
        if unique_key in seen_keys:
            continue
        seen_keys.add(unique_key)

        sources.append({
            "id": int(chunk.get("id")),
            "company": chunk.get("company_name"),
            "document": document,
            "category": category,
            "dataset": chunk.get("dataset"),
            "period": period,
            "url": url,
            "title": title,
            "snippet": compact_text(content, max_len=320),
            "file_ext": file_ext,
        })

        # Do not break early here. Collect enough source candidates first,
        # then apply final source ordering and limit at the end.
        if len(sources) >= max(limit * 4, 16):
            break

    def _display_priority(src: Dict[str, Any]) -> int:
        cat = normalize_text(str(src.get("category") or ""))
        ttl = normalize_text(str(src.get("title") or src.get("document") or ""))
        ds = normalize_text(str(src.get("dataset") or ""))

        if "earnings presentation" in cat or "earning presentation" in cat:
            return 0
        if "investor presentation" in cat:
            return 1
        if "factsheet" in cat or "fact sheet" in cat:
            return 2
        if "annual report" in cat:
            return 3
        if "transcripts" in cat or "transcript" in cat or "concall" in cat:
            return 4
        if "corporate" in ds or "corporate announcement" in cat:
            return 5
        if "summary sheet" in cat:
            return 6
        if "research report" in cat or "result update" in ttl:
            return 9
        return 7

    sources = sorted(
        sources,
        key=lambda src: (
            _display_priority(src),
            -source_period_rank(src),
            str(src.get("title") or src.get("document") or "")
        )
    )
    return sources

# ============================================================
# 12. CONTEXT / GEMINI ANSWER
# ============================================================

def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    current_len = 0
    for i, chunk in enumerate(chunks, 1):
        text = compact_text(chunk.get("content", ""), max_len=1100)
        block = f"""
--- SOURCE {i} ---
SOURCE_ID: {chunk.get('id')}
COMPANY: {chunk.get('company_name')}
DATE: {chunk.get('published_date')}
DOCUMENT: {chunk.get('document')}
CATEGORY: {chunk.get('category')}
DATASET: {chunk.get('dataset')}
RETRIEVAL_METHOD: {chunk.get('retrieval_method')}
FINAL_RETRIEVAL_SCORE: {chunk.get('final_score')}
VECTOR_DISTANCE: {chunk.get('distance')}

CONTENT:
{text}
""".strip()
        if current_len + len(block) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(block)
        current_len += len(block)
    return "\n\n".join(context_parts)


def build_calculation_context_block(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    current_len = 0
    for i, chunk in enumerate(chunks[:8], 1):
        text = compact_text(chunk.get("content", ""), max_len=2600)
        block = f"""
--- SOURCE {i} ---
SOURCE_ID: {chunk.get('id')}
COMPANY: {chunk.get('company_name')}
DATE: {chunk.get('published_date')}
DOCUMENT: {chunk.get('document')}
CATEGORY: {chunk.get('category')}
DATASET: {chunk.get('dataset')}
RETRIEVAL_METHOD: {chunk.get('retrieval_method')}
FINAL_RETRIEVAL_SCORE: {chunk.get('final_score')}

CONTENT:
{text}
""".strip()
        if current_len + len(block) > CALC_CONTEXT_CHARS:
            break
        context_parts.append(block)
        current_len += len(block)
    return "\n\n".join(context_parts)


def clean_final_answer(answer: str) -> str:
    """Clean Gemini/fast-layer answers before sending them to the frontend."""
    if not answer:
        return "I do not have that data available in the current archives."

    answer = str(answer).strip()

    # Remove source-ID sections from user-facing output.
    answer = re.sub(
        r"\n?\s*\**Sources\s+used:\**\s*[#0-9,\s]+\.?\s*$",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    # Remove occasional source references Gemini may add in variations.
    answer = re.sub(
        r"\n?\s*\**Source\s*IDs?:\**\s*[#0-9,\s]+\.?\s*$",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    # Remove duplicate blank lines.
    answer = re.sub(r"\n{3,}", "\n\n", answer)

    return answer.strip() or "I do not have that data available in the current archives."

def enforce_latest_only_response(answer: str, retrieval_meta: Dict[str, Any]) -> str:
    """
    Final guardrail for direct metric questions.
    Gemini sometimes adds trend commentary from older rows even when not asked.
    Strip it for direct shareholding/metric questions when trend_requested is false.
    """
    answer = clean_final_answer(answer)
    if retrieval_meta.get("trend_requested"):
        return answer

    intent = retrieval_meta.get("primary_intent")
    if intent == "shareholding":
        # Remove Read-through / trend commentary when user asked for latest/direct holding only.
        answer = re.split(
            r"\n\s*(?:\*\*)?Read[- ]through(?:\*\*)?\s*\n",
            answer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        answer = re.split(
            r"\n\s*#{1,6}\s*Read[- ]through\s*\n",
            answer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()

    return clean_final_answer(answer)


def get_answer_style_instructions(retrieval_meta: Dict[str, Any]) -> str:
    intent = retrieval_meta.get("primary_intent", "general")

    base_style = """
Answer style rules:
1. Write like a senior capital-market analyst.
2. Be concise, structured, and decision-useful.
3. Do not include source IDs or a "Sources used" section.
4. Do not start with phrases like "Based on the retrieved sources" unless needed for clarity.
5. Use bold section labels like **Quick view**, **Key points**, **What to track**. Do not use markdown heading syntax such as ###.
6. Prefer exact numbers, periods and metrics where available.
7. Keep each bullet sharp: one idea per bullet.
8. Avoid generic statements unless supported by retrieved context.
9. If data is unavailable, say it clearly and do not fill gaps with assumptions.
10. Do not answer for any company other than retrieval_meta.detected_company.
11. Keep the answer compact unless the user asks for detail.
12. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap, give the latest available period first.
13. Do not mention older periods unless the user asks for trend, history, change, movement, increase/decrease, comparison, YoY or QoQ.
14. If older values are present in the source table, use them only to verify the latest value, not in the final answer.
"""

    if intent == "segment_contribution":
        return base_style + """
For segment / product contribution questions, use this structure:

**Quick view**
Directly state the requested contribution to revenue and volume.

**Contribution table**
| Metric | Contribution |
|---|---:|
| Revenue contribution | value if available |
| Volume contribution | value if available |

**Read-through**
Add 1-2 short bullets only if the contribution numbers are available.

Important:
- If the user asks "how much", "contribution", "revenue", or "volume", the answer must include the requested numeric value.
- If the exact revenue and volume contribution is not available, clearly say:
  "I found related information, but not the exact revenue and volume contribution in the current archives."
- Do not answer with raw-material mix, strategy, or general business commentary unless it directly answers the contribution question.
- Do not substitute raw-material contribution for revenue or volume contribution.
- Use bold section labels. Do not use markdown heading syntax like ###.
"""

    if intent == "growth_drivers":
        return base_style + """
For growth-driver questions, use this exact structure:

**Quick view**
One sentence summarizing the company’s growth setup.

**Key growth drivers**
- **Driver 1:** Short explanation with evidence/metric if available.
- **Driver 2:** Short explanation with evidence/metric if available.
- **Driver 3:** Short explanation with evidence/metric if available.
Add up to 5 drivers only if clearly supported by the retrieved sources.

**What to track**
- 3 to 5 monitorable indicators such as disbursement growth, AUM growth, geography expansion, product mix, asset quality, margins, cost of funds, order book, capacity utilization or execution.

**Key risk**
One short risk/caveat linked to the growth story, only if available in the retrieved sources.
"""

    if intent == "revenue":
        return base_style + """
For revenue questions, use this structure:

**Quick view**
State the latest relevant revenue figure with period and unit.

**Revenue trend**
- Latest full-year figure.
- Latest interim/quarterly figure only if useful.
- YoY/QoQ movement if available.

**Read-through**
Explain what drove the revenue movement in 2 to 3 bullets.

If the user did not ask for quarter/9M/H1, prefer the latest full-year FY figure over interim numbers.
"""

    if intent == "profitability":
        return base_style + """
For profitability questions, use this structure:

**Quick view**
State the latest EBITDA / PAT / margin figure with period.

**Profitability drivers**
- Revenue growth / operating leverage.
- Gross margin / EBITDA margin movement.
- Finance cost / depreciation / one-off items if relevant.

**What to track**
- EBITDA margin.
- PAT margin.
- Cost structure.
- One-off items.
"""

    if intent == "order_book":
        return base_style + """
For order-book questions, use this structure:

**Quick view**
State the latest order book with date and unit.

**Breakdown**
- Segment/customer/geography split if available.
- Include calculated total only when mathematically clear.

**Read-through**
Explain execution visibility and demand momentum in 2 to 3 bullets.

For chart/table calculations, validate that segment values match percentages before giving a calculated total.
"""

    if intent == "cash_flow":
        return base_style + """
For cash-flow questions, use this structure:

**Quick view**
State operating cash flow / free cash flow position.

**Cash-flow drivers**
- Working capital movement.
- Capex.
- Debt / interest / collections.
- Profitability conversion.

**What to track**
- CFO.
- FCF.
- Receivables / inventory / borrowings.
"""

    if intent == "debt":
        return base_style + """
For debt questions, use this structure:

**Quick view**
State latest debt / net debt / leverage figure.

**Debt profile**
- Borrowings / net debt.
- Debt-equity / leverage.
- Finance cost / repayment if available.

**What to track**
- Debt reduction.
- Cost of funds.
- Interest coverage.
- Working capital needs.
"""

    if intent == "valuation":
        return base_style + """
For valuation questions, use this structure:

**Quick view**
State valuation view only from retrieved sources.

**Valuation snapshot**
- Market cap / P/E / EV-EBITDA / target price if available.
- Compare with growth and margin outlook if available.

**Key caveat**
Mention whether the data is company-reported or analyst estimate.
"""

    if intent == "shareholding":
        return base_style + """
For shareholding questions, use this structure:

**Quick view**
State only the latest requested shareholding figure with date/period.

**Shareholding pattern**
- **Promoter:** latest percentage if available.
- **FII / NRI:** latest percentage if available.
- **DII:** latest percentage if available.
- **Public:** latest percentage if available.
- **Pledge:** mention only if available.

Important latest-data rules:
- Use the most recent shareholding date/period in retrieved context.
- Prefer March 2026 / FY26 / Q4-FY26 over 2025, 2024 or 2023 values.
- If retrieval_meta.trend_requested is false, DO NOT add **Read-through**, trend, history, or older-period commentary.
- If retrieval_meta.trend_requested is true, then add **Read-through** with historical movement.
- If the user asks promoter shareholding, return the latest promoter percentage in the Quick view.
- Do not mention older periods unless the user specifically asks for trend or comparison.
- Do not pick random nearby percentages.
- If a chart has labels like Promoter, FII, NRI, DII, DIIs, Public, preserve exact label-value pairing.
- If the chart says Promoter 46.88%, FII/NRI 2.37%, DII 21.51%, Public 29.24%, do not change or infer different values.
- Use bold section labels. Do not use markdown heading syntax like ###.
"""

    return base_style + """
For general questions, use this structure:

**Quick view**
One direct answer sentence.

**Key points**
- 3 to 5 concise bullets supported by retrieved context.

**What to track**
Add this section only if it is useful and supported by the context.
"""


def call_gemini_with_fallback(prompt: str, label: str = "Gemini") -> str:
    models_to_try = [GEMINI_MODEL, GEMINI_FALLBACK_MODEL]
    last_error = None
    for model_name in models_to_try:
        try:
            response = gemini_client.models.generate_content(model=model_name, contents=prompt)
            return clean_final_answer(response.text or "I do not have that data available in the current archives.")
        except Exception as e:
            last_error = e
            print(f"{label} model failed: {model_name} | Error: {str(e)}")
    raise last_error


def generate_calculation_answer(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> str:
    if should_force_segment_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_unsatisfied_question(question, retrieval_meta)

    if should_force_direct_metric_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_direct_metric(question, retrieval_meta)
    style_instructions = get_answer_style_instructions(retrieval_meta)

    prompt = f"""
You are Val.Ai, an expert capital-market and investor-relations intelligence assistant.

You must answer using ONLY the retrieved sources below.

This is a calculation-sensitive query.

Core rules:
Question fulfillment rule:
Before finalizing, check whether the answer directly answers the user's exact question.
If the user asks for a number, percentage, contribution, date, revenue, volume, margin, debt, shareholding, order book, capacity or guidance, the answer must provide that exact requested metric.
If the retrieved sources only contain related but different information, clearly say the exact metric is not available.
Do not answer adjacent topics.

1. Identify the latest relevant source by date/period.
2. For generic revenue, EBITDA, PAT, profit, debt or cash-flow questions without a specific quarter/9M/H1 request, prefer the latest full-year FY figure over interim Q3/9M/H1 figures.
3. Use interim Q3/9M/H1 data only if the user explicitly asks for Q3, 9M, H1, quarter, latest quarter, or interim performance.
4. If the user asks for FY26 or a full-year figure, prioritize rows/tables with FY26, Q4-FY26/FY26, Income Statement, Balance Sheet or Cash Flow Statement.
5. If a table says "Income Statement (Consolidated – INR Mn)" and has columns like FY25 FY26 FY27E, read the FY26 value from the row matching the requested metric.
6. If the latest source has a chart/table with segment-wise values, calculate the total only when safe.
7. Do not pair numbers with percentages only by text proximity.
8. If a pie chart has values and percentages, check whether each value / total approximately matches the percentage.
9. If there are multiple charts on one slide, do not mix values from different charts, and do not mix labels from one chart with values from another chart.
10. Preserve exact label-value pairing from the source. Do not infer or reorder labels unless you keep the pair intact.
11. Clearly say when a figure is calculated from segment values.
12. Convert INR Mn to INR Cr. Example: INR 17,001 Mn = INR 1,700.1 Cr.
13. Prefer company-issued Earnings Presentation / Investor Presentation for reported financial metrics. Use third-party Research Reports mainly for estimates, valuation or analyst view.
14. Do not hallucinate. If calculation is not safely possible, say so.
15. Do not include source IDs or a "Sources used" section.
16. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap:
    - Give the latest available period first.
    - Do not mention older periods unless the user asks for trend, history, change, movement, increase/decrease, comparison, YoY or QoQ.
    - If older values are present in the source table, use them only to verify the latest value, not in the final answer.
17. Use bold section labels like **Quick view**. Do not use markdown heading syntax such as ###.
18. Do not answer for any company other than retrieval_meta.detected_company.

{style_instructions}

Retrieval metadata:
{retrieval_meta}

User question:
{question}

Retrieved sources:
{context_block}

Now answer clearly.
"""
    answer = call_gemini_with_fallback(prompt, label="Gemini calculation")
    return enforce_latest_only_response(answer, retrieval_meta)


def generate_answer(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> str:
    if should_force_segment_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_unsatisfied_question(question, retrieval_meta)

    if should_force_direct_metric_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_direct_metric(question, retrieval_meta)
    style_instructions = get_answer_style_instructions(retrieval_meta)

    prompt = f"""
You are Val.Ai, an expert capital-market and investor-relations intelligence assistant for Valorem Advisors.

You must answer using ONLY the retrieved Valorem database sources below.

Core rules:
Question fulfillment rule:
Before finalizing, check whether the answer directly answers the user's exact question.
If the user asks for a number, percentage, contribution, date, revenue, volume, margin, debt, shareholding, order book, capacity or guidance, the answer must provide that exact requested metric.
If the retrieved sources only contain related but different information, clearly say the exact metric is not available.
Do not answer adjacent topics.

1. Give a direct capital-market style answer.
2. Prefer exact company-specific evidence over generic evidence.
3. Prefer company-issued Earnings Presentation / Investor Presentation for reported financial metrics. Use third-party Research Reports mainly for estimates, valuation or analyst view.
4. For generic revenue, EBITDA, PAT, profit, debt or cash-flow questions without a specific quarter/9M/H1 request, prefer the latest full-year FY figure over interim Q3/9M/H1 figures.
5. Use interim Q3/9M/H1 data only if the user explicitly asks for Q3, 9M, H1, quarter, latest quarter, or interim performance.
6. If the user asks for FY26 or a full-year figure, prioritize rows/tables with FY26, Q4-FY26/FY26, Income Statement, Balance Sheet or Cash Flow Statement.
7. If a table says "Income Statement (Consolidated – INR Mn)" and has columns like FY25 FY26 FY27E, read the FY26 value from the row matching the requested metric.
8. If a value can be calculated from clearly provided segment values, calculate it and say that it is calculated.
9. Mention period/date/document wherever available.
10. Convert simple Indian financial units when obvious:
    - INR 15,380 Mn = INR 1,538 Cr
    - INR 1,000 Mn = INR 100 Cr
11. Do not hallucinate.
12. Do not use outside knowledge.
13. If the answer is genuinely not available in the retrieved sources, say: "I do not have that data available in the current archives."
14. Do not include source IDs or a "Sources used" section.
15. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap:
    - Give the latest available period first.
    - If retrieval_meta.trend_requested is false, do not mention older periods, trends, historical movements, YoY/QoQ or comparisons.
    - If older values are present in the source table, use them only to verify the latest value, not in the final answer.
16. For shareholding specifically, prefer March 2026 / FY26 / Q4-FY26 data over 2025, 2024 or 2023 values when available.
17. Use bold section labels like **Quick view**. Do not use markdown heading syntax such as ###.
17. Do not answer for any company other than retrieval_meta.detected_company. If retrieved context is not for that company, say data is unavailable.

{style_instructions}

Retrieval metadata:
{retrieval_meta}

User question:
{question}

Retrieved Valorem intelligence sources:
{context_block}

Now answer clearly.
"""
    answer = call_gemini_with_fallback(prompt, label="Gemini")
    return enforce_latest_only_response(answer, retrieval_meta)


# ============================================================
# 13. DEBUG LOGGING
# ============================================================

def print_debug(question: str, retrieval_meta: Dict[str, Any], chunks: List[Dict[str, Any]]):
    if not DEBUG_MODE:
        return
    print("\n================ VALAI ADVANCED RAG DEBUG ================")
    print("QUESTION:", question)
    print("DATASET RECEIVED:", retrieval_meta["dataset_received"])
    print("DATASET FILTER USED:", retrieval_meta["dataset_filter_used"])
    print("DETECTED COMPANY:", retrieval_meta["detected_company"])
    print("COMPANY MATCH SCORE:", retrieval_meta["company_match_score"])
    print("PRIMARY INTENT:", retrieval_meta["primary_intent"])
    print("PERIOD PREF:", retrieval_meta.get("period_preference"))
    print("FULL YEAR CHUNKS:", retrieval_meta.get("full_year_chunks"))
    print("EXACT CHUNKS:", retrieval_meta["exact_chunks"])
    print("KEYWORD CHUNKS:", retrieval_meta["keyword_chunks"])
    print("COMPANY VECTOR CHUNKS:", retrieval_meta["company_vector_chunks"])
    print("GLOBAL VECTOR CHUNKS:", retrieval_meta["global_vector_chunks"])
    print("FINAL CHUNKS:", retrieval_meta["final_chunks"])

    for i, chunk in enumerate(chunks[:8], 1):
        print(f"\n--- DEBUG CHUNK {i} ---")
        print("ID:", chunk.get("id"))
        print("SCORE:", chunk.get("final_score"))
        print("COMPANY:", chunk.get("company_name"))
        print("DOCUMENT:", chunk.get("document"))
        print("CATEGORY:", chunk.get("category"))
        print("DATE:", chunk.get("published_date"))
        print("DATASET:", chunk.get("dataset"))
        print("METHOD:", chunk.get("retrieval_method"))
        print("LATEST DATE SCORE:", chunk.get("latest_date_score"))
        print("DISTANCE:", chunk.get("distance"))
        print("CONTENT:", compact_text(chunk.get("content", ""), 700))
    print("==========================================================\n")




def final_sort_sources_for_response(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Final display order for evidence cards.
    Keep this intentionally simple and deterministic.
    """
    sources = sources or []

    def cat(src: Dict[str, Any]) -> str:
        return normalize_text(str(src.get("category") or ""))

    def title(src: Dict[str, Any]) -> str:
        return normalize_text(str(src.get("title") or src.get("document") or ""))

    def is_earnings(src: Dict[str, Any]) -> bool:
        return "earnings presentation" in cat(src) or "earning presentation" in cat(src)

    def is_investor(src: Dict[str, Any]) -> bool:
        return "investor presentation" in cat(src)

    def is_factsheet(src: Dict[str, Any]) -> bool:
        c = cat(src)
        return "factsheet" in c or "fact sheet" in c

    def is_annual(src: Dict[str, Any]) -> bool:
        return "annual report" in cat(src)

    def is_transcript(src: Dict[str, Any]) -> bool:
        c = cat(src)
        return "transcript" in c or "concall" in c or "conference call" in c

    def is_research(src: Dict[str, Any]) -> bool:
        c = cat(src)
        t = title(src)
        return "research report" in c or "result update" in t or "initiation" in t

    def newest_key(src: Dict[str, Any]) -> int:
        try:
            combined = " ".join([
                str(src.get("period") or ""),
                str(src.get("document") or ""),
                str(src.get("title") or ""),
                str(src.get("snippet") or "")[:250],
            ])
            return source_period_rank({
                "period": src.get("period"),
                "document": src.get("document"),
                "title": src.get("title"),
                "snippet": combined,
            })
        except Exception:
            return 0

    def sort_bucket(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sorted(
            items,
            key=lambda s: (
                -newest_key(s),
                str(s.get("title") or s.get("document") or ""),
                int(s.get("id") or 0),
            )
        )

    earnings = sort_bucket([s for s in sources if is_earnings(s)])
    investor = sort_bucket([s for s in sources if is_investor(s)])
    factsheet = sort_bucket([s for s in sources if is_factsheet(s)])
    annual = sort_bucket([s for s in sources if is_annual(s)])
    transcript = sort_bucket([s for s in sources if is_transcript(s)])
    other = sort_bucket([
        s for s in sources
        if not (
            is_earnings(s)
            or is_investor(s)
            or is_factsheet(s)
            or is_annual(s)
            or is_transcript(s)
            or is_research(s)
        )
    ])
    research = sort_bucket([s for s in sources if is_research(s)])

    ordered = earnings + investor + factsheet + annual + transcript + other + research
    return ordered[:4]


def make_response_id() -> str:
    return f"valai_{uuid.uuid4().hex}"


def normalize_feedback_rating(rating: str) -> str:
    value = (rating or "").strip().lower()
    rating_map = {
        "up": "up",
        "good": "up",
        "positive": "up",
        "thumbs_up": "up",
        "like": "up",
        "down": "down",
        "bad": "down",
        "negative": "down",
        "thumbs_down": "down",
        "dislike": "down",
    }
    if value not in rating_map:
        raise HTTPException(status_code=400, detail="rating must be up or down")
    return rating_map[value]


# ============================================================
# 14. API ENDPOINTS
# ============================================================

@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    start_time = time.time()
    response_id = make_response_id()
    question = request.question.strip()
    dataset = request.dataset.strip() if request.dataset else "both"
    company_hint = request.company_name.strip() if request.company_name else None

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        chunks, retrieval_meta = retrieve_chunks(question, dataset, company_hint=company_hint)
        print_debug(question, retrieval_meta, chunks)

        if not chunks:
            if retrieval_meta.get("company_guard_blocked_fallback"):
                hinted_company = retrieval_meta.get("frontend_company_hint") or "this company"
                return ChatResponse(
                    answer=(
                        f"**Quick view**\n"
                        f"I do not have enough company-specific archived material for **{hinted_company}** "
                        "in the current RAG database to answer this reliably.\n\n"
                        "**Note**\n"
                        "I will not use another company's data as a substitute."
                    )
                )

            return ChatResponse(answer="I do not have that data available in the current archives.", sources=[], response_id=response_id)

        if should_use_gemini_calculation(question, chunks, retrieval_meta):
            context_block = build_calculation_context_block(chunks)
            answer = generate_calculation_answer(question, context_block, retrieval_meta)
            elapsed = round(time.time() - start_time, 2)
            print(f"Request completed in {elapsed}s using GEMINI_CALCULATION")
            return ChatResponse(answer=answer, sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)), response_id=response_id)

        fast_answer = try_fast_metric_answer(question, chunks, retrieval_meta)
        if fast_answer:
            elapsed = round(time.time() - start_time, 2)
            print(f"Request completed in {elapsed}s using FAST_METRIC_ANSWER")
            return ChatResponse(answer=fast_answer, sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)), response_id=response_id)

        context_block = build_context_block(chunks)
        answer = generate_answer(question, context_block, retrieval_meta)
        elapsed = round(time.time() - start_time, 2)
        print(f"Request completed in {elapsed}s using GEMINI")
        return ChatResponse(answer=answer, sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)), response_id=response_id)

    except Exception as e:
        print("========== API FULL ERROR ==========")
        print(traceback.format_exc())
        print("====================================")
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error: {str(e)}" if DEBUG_MODE else "Internal Server Error while generating response."
        )


@app.post("/api/feedback", response_model=FeedbackResponse)
def feedback_endpoint(request: FeedbackRequest, http_request: Request):
    rating = normalize_feedback_rating(request.rating)

    response_id = (request.response_id or "").strip()
    question = (request.question or "").strip()
    answer = (request.answer or "").strip()

    if not response_id:
        raise HTTPException(status_code=400, detail="response_id is required")
    if not question:
        raise HTTPException(status_code=400, detail="question is required")
    if not answer:
        raise HTTPException(status_code=400, detail="answer is required")

    conn = None
    try:
        conn = get_db_conn()
        user_agent = http_request.headers.get("user-agent", "")
        ip_address = ""
        forwarded_for = http_request.headers.get("x-forwarded-for")
        if forwarded_for:
            ip_address = forwarded_for.split(",")[0].strip()
        elif http_request.client:
            ip_address = http_request.client.host

        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO valai_chat_feedback (
                    response_id,
                    company_name,
                    question,
                    answer,
                    rating,
                    reason,
                    comment,
                    corrected_answer,
                    sources_json,
                    page_url,
                    user_agent,
                    ip_address
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    response_id,
                    (request.company_name or "").strip() or None,
                    question,
                    answer,
                    rating,
                    (request.reason or "").strip() or None,
                    (request.comment or "").strip() or None,
                    (request.corrected_answer or "").strip() or None,
                    Json(request.sources or []),
                    (request.page_url or "").strip() or None,
                    user_agent,
                    ip_address,
                ),
            )
            row = cur.fetchone()
            feedback_id = row[0] if row else None

        return FeedbackResponse(status="saved", feedback_id=feedback_id)

    except HTTPException:
        raise
    except Exception as e:
        print("========== FEEDBACK API ERROR ==========")
        print(traceback.format_exc())
        print("========================================")
        raise HTTPException(
            status_code=500,
            detail=f"Feedback save failed: {str(e)}" if DEBUG_MODE else "Feedback save failed."
        )
    finally:
        release_db_conn(conn)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "app": APP_NAME,
        "model": GEMINI_MODEL,
        "fallback_model": GEMINI_FALLBACK_MODEL,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "companies_cached": len(COMPANY_CACHE),
        "limits": {
            "MAX_CONTEXT_CHARS": MAX_CONTEXT_CHARS,
            "CALC_CONTEXT_CHARS": CALC_CONTEXT_CHARS,
            "KEYWORD_LIMIT": KEYWORD_LIMIT,
            "COMPANY_VECTOR_LIMIT": COMPANY_VECTOR_LIMIT,
            "GLOBAL_VECTOR_LIMIT": GLOBAL_VECTOR_LIMIT,
            "FINAL_CHUNK_LIMIT": FINAL_CHUNK_LIMIT,
            "IVFFLAT_PROBES": IVFFLAT_PROBES,
        }
    }


@app.get("/debug/company")
def debug_company_search(q: str):
    company_name, score = find_best_company_match(q)
    strict_company, strict_score, strict_source = resolve_company_hint(q)
    return {
        "query": q,
        "detected_company": company_name,
        "score": score,
        "strict_hint_company": strict_company,
        "strict_hint_score": strict_score,
        "strict_hint_source": strict_source,
        "note": "Use strict_hint_company for frontend company_name matching. detected_company is loose question-text matching."
    }


@app.get("/debug/datasets")
def debug_datasets():
    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT dataset, COUNT(*) AS count
                FROM corporate_announcements
                GROUP BY dataset
                ORDER BY COUNT(*) DESC;
            """)
            rows = cur.fetchall()
        return {"datasets": rows}
    finally:
        release_db_conn(conn)


@app.get("/debug/retrieve")
def debug_retrieve(q: str, dataset: str = "both", company_name: Optional[str] = None):
    chunks, retrieval_meta = retrieve_chunks(q, dataset, company_hint=company_name)
    return {
        "query": q,
        "metadata": retrieval_meta,
        "chunks": [
            {
                "id": c.get("id"),
                "score": c.get("final_score"),
                "company": c.get("company_name"),
                "document": c.get("document"),
                "category": c.get("category"),
                "dataset": c.get("dataset"),
                "method": c.get("retrieval_method"),
                "distance": c.get("distance"),
                "sample": compact_text(c.get("content", ""), 700),
            }
            for c in chunks[:15]
        ],
    }



@app.get("/api/source/{source_id}")
def api_source_preview(source_id: int):
    """Safe source preview endpoint for frontend fallback when original file URL is unavailable."""
    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, company_name, published_date, dataset, content
                FROM corporate_announcements
                WHERE id = %s;
            """, (source_id,))
            row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Source not found")

        content = row.get("content") or ""
        return {
            "id": row.get("id"),
            "company": row.get("company_name"),
            "published_date": row.get("published_date"),
            "document": extract_document(content),
            "category": extract_category(content),
            "dataset": row.get("dataset"),
            "period": extract_source_period_from_text(content),
            "content": compact_text(content, max_len=2200),
        }
    finally:
        release_db_conn(conn)


@app.get("/debug/source/{source_id}")
def debug_source(source_id: int):
    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, company_name, published_date, dataset, content
                FROM corporate_announcements
                WHERE id = %s;
            """, (source_id,))
            row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Source not found.")
        row["document"] = extract_document(row.get("content") or "")
        row["category"] = extract_category(row.get("content") or "")
        return row
    finally:
        release_db_conn(conn)


@app.post("/debug/reload-companies")
def debug_reload_companies():
    load_company_cache()
    return {"status": "reloaded", "companies_cached": len(COMPANY_CACHE)}