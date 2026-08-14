from typing import Optional

from fastapi import APIRouter, HTTPException
from psycopg2.extras import RealDictCursor

from valai_backend.database import get_db_conn, release_db_conn
from valai_backend.services.text_utils import (
    map_dataset,
    compact_text,
    extract_category,
    extract_document,
    extract_as_on_date,
)
from valai_backend.services.intent_detector import (
    detect_query_intent,
    detect_period_preference,
    detect_specific_metric,
)
from valai_backend.services.company_matcher import (
    find_best_company_match,
    resolve_company_hint,
    load_company_cache,
    get_company_cache_count,
)
from valai_backend.services.retrieval import retrieve_chunks
from valai_backend.services.source_mapper import (
    build_response_sources,
    file_extension_from_url,
)


router = APIRouter()


@router.get("/debug/company")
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


@router.get("/debug/datasets")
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


@router.get("/debug/retrieve")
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



@router.get("/api/source/{source_id}")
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


@router.get("/debug/source/{source_id}")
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


@router.post("/debug/reload-companies")
def debug_reload_companies():
    load_company_cache()
    return {"status": "reloaded", "companies_cached": get_company_cache_count()}
