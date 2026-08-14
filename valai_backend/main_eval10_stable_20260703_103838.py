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


from valai_backend.routes.health import router as health_router

app.include_router(health_router)


from valai_backend.routes.debug import router as debug_router

app.include_router(debug_router)


from valai_backend.routes.feedback import router as feedback_router

app.include_router(feedback_router)


from valai_backend.routes.chat import router as chat_router

app.include_router(chat_router)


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

