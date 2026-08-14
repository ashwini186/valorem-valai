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

from valai_backend.model_clients import embedding_model, gemini_client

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

from valai_backend.services.text_utils import (
    normalize_text,
    compact_text,
    map_dataset,
    extract_category,
    extract_document,
    has_number,
    extract_period_score,
    clean_date_text,
    extract_as_on_date,
    parse_date_score,
    normalize_date_key,
    extract_latest_explicit_date_score,
    is_trend_requested,
)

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

from valai_backend.services.company_matcher import (
    load_company_cache,
    get_company_cache_count,
    find_best_company_match,
    meaningful_company_tokens,
    resolve_company_hint,
    resolve_company_aliases,
    recency_boost_from_text,
)


@app.on_event("startup")
def startup_event():
    load_company_cache()
    ensure_feedback_table()


# ============================================================
# 7. CHUNK SCORING
# ============================================================

from valai_backend.services.ranking import (
    compute_chunk_score,
    sort_and_dedupe_chunks,
)


# ============================================================
# 8. RETRIEVAL
# ============================================================

from valai_backend.services.retrieval import (
    full_year_financial_search,
    exact_metric_company_search,
    keyword_company_search,
    company_vector_search,
    global_vector_search,
    retrieve_chunks,
)


# ============================================================
# 9. SIMPLE FAST EXTRACTION HELPERS
# ============================================================

from valai_backend.services.metrics import (
    unit_to_mn_cr,
    extract_amount_in_window,
    extract_percentage_in_window,
    get_metric_window,
    extract_order_book_amount_from_text,
    extract_generic_metric_from_text,
    should_use_gemini_calculation,
    build_metric_record,
    dedupe_metric_records,
    format_metric_value,
    try_fast_metric_answer,
)


# ============================================================
# 12. SOURCE URL / EVIDENCE HELPERS
# ============================================================

from valai_backend.services.source_mapper import (
    normalize_source_key,
    file_extension_from_url,
    extract_source_period_from_text,
    source_match_score,
    fetch_source_file_candidates,
    source_quality_rank,
    source_period_rank,
    sort_response_sources_by_quality,
    build_response_sources,
)

# ============================================================
# 12. CONTEXT / GEMINI ANSWER
# ============================================================

from valai_backend.services.answer_generator import (
    build_context_block,
    build_calculation_context_block,
    clean_final_answer,
    enforce_latest_only_response,
    get_answer_style_instructions,
    call_gemini_with_fallback,
    generate_calculation_answer,
    generate_answer,
)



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
        "companies_cached": get_company_cache_count(),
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
    return {"status": "reloaded", "companies_cached": get_company_cache_count()}