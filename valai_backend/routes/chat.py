import json
import traceback
import time
import uuid
from typing import List, Dict, Any

from fastapi import APIRouter, HTTPException

from valai_backend.config import DEBUG_MODE
from valai_backend.schemas import ChatRequest, ChatResponse
from valai_backend.services.text_utils import (
    normalize_text,
    compact_text,
    extract_category,
    extract_document,
)
from valai_backend.services.retrieval import retrieve_chunks
from valai_backend.services.metrics import (
    should_use_gemini_calculation,
    try_fast_metric_answer,
)
from valai_backend.services.segmental_breakup import try_fast_segmental_breakup_answer
from valai_backend.services.financial_basis import try_fast_consolidated_revenue_answer
from valai_backend.services.financial_margins import try_fast_ebitda_margin_answer
from valai_backend.services.generic_financials import try_fast_generic_revenue_answer, try_fast_generic_balance_sheet_answer
from valai_backend.services.answer_generator import (
    build_context_block,
    build_calculation_context_block,
    generate_calculation_answer,
    generate_answer,
    clean_final_answer,
    enforce_latest_only_response,
)
from valai_backend.services.source_mapper import (
    build_response_sources,
    source_period_rank,
)


router = APIRouter()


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

from valai_backend.services.segmental_breakup import try_fast_segmental_breakup_answer

@router.post("/api/chat", response_model=ChatResponse)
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
        retrieval_meta = retrieval_meta or {}
        try:
            if company_hint:
                retrieval_meta.setdefault("frontend_company_hint", company_hint)
                retrieval_meta.setdefault("strict_hint_company", company_hint)
        except Exception:
            pass


        consolidated_revenue_answer = try_fast_consolidated_revenue_answer(question, retrieval_meta)
        if consolidated_revenue_answer:
            return ChatResponse(
                answer=consolidated_revenue_answer,
                sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)),
                response_id=response_id,
            )


        ebitda_margin_answer = try_fast_ebitda_margin_answer(question, retrieval_meta)
        if ebitda_margin_answer:
            return ChatResponse(
                answer=ebitda_margin_answer,
                sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)),
                response_id=response_id,
            )

        segmental_answer = try_fast_segmental_breakup_answer(question, retrieval_meta)
        if segmental_answer:
            _response_id = response_id if "response_id" in locals() else make_response_id()
            return ChatResponse(
                answer=segmental_answer,
                sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)),
                response_id=_response_id,
            )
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

        generic_revenue_answer = try_fast_generic_revenue_answer(question, retrieval_meta)
        if generic_revenue_answer:
            return ChatResponse(
                answer=generic_revenue_answer,
                sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)),
                response_id=response_id,
            )

        generic_balance_answer = try_fast_generic_balance_sheet_answer(question, retrieval_meta)
        if generic_balance_answer:
            return ChatResponse(
                answer=generic_balance_answer,
                sources=final_sort_sources_for_response(build_response_sources(chunks, retrieval_meta)),
                response_id=response_id,
            )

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


