import re
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional, Tuple

from psycopg2.extras import RealDictCursor

from valai_backend.database import get_db_conn, release_db_conn
from valai_backend.services.text_utils import (
    normalize_text,
    extract_latest_explicit_date_score,
    extract_period_score,
)


COMPANY_CACHE: List[Dict[str, str]] = []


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


def get_company_cache_count() -> int:
    return len(COMPANY_CACHE)
