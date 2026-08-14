import re
from typing import List, Dict, Any, Optional

from psycopg2.extras import RealDictCursor

from valai_backend.database import get_db_conn, release_db_conn
from valai_backend.services.text_utils import (
    normalize_text,
    compact_text,
    extract_document,
    extract_category,
    extract_as_on_date,
    extract_period_score,
    extract_latest_explicit_date_score,
    clean_date_text,
)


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
