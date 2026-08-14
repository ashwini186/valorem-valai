from fastapi import APIRouter

from valai_backend.config import (
    APP_NAME,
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
)
from valai_backend.services.company_matcher import get_company_cache_count


router = APIRouter()


@router.get("/health")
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

