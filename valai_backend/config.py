import os


APP_NAME = "ValAi Advanced Capital Market RAG API"

DB_NAME = os.getenv("DB_NAME", "valai_rag")
DB_USER = os.getenv("DB_USER", "valai_user")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")

MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "9000"))
CALC_CONTEXT_CHARS = int(os.getenv("CALC_CONTEXT_CHARS", "18000"))
KEYWORD_LIMIT = int(os.getenv("KEYWORD_LIMIT", "12"))
COMPANY_VECTOR_LIMIT = int(os.getenv("COMPANY_VECTOR_LIMIT", "8"))
GLOBAL_VECTOR_LIMIT = int(os.getenv("GLOBAL_VECTOR_LIMIT", "0"))
FINAL_CHUNK_LIMIT = int(os.getenv("FINAL_CHUNK_LIMIT", "12"))
IVFFLAT_PROBES = int(os.getenv("IVFFLAT_PROBES", "10"))

DEBUG_MODE = os.getenv("DEBUG_MODE", "1") == "1"

if not DB_PASSWORD:
    raise RuntimeError("Missing DB_PASSWORD environment variable.")

if not GEMINI_API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable.")
