from pgvector.psycopg2 import register_vector
from psycopg2.pool import ThreadedConnectionPool

from valai_backend.config import (
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
    DB_HOST,
    DB_PORT,
)


print("Creating PostgreSQL connection pool...")
db_pool = ThreadedConnectionPool(
    minconn=1,
    maxconn=8,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
)


def get_db_conn():
    conn = db_pool.getconn()
    conn.autocommit = True
    register_vector(conn)
    return conn


def release_db_conn(conn):
    if conn:
        db_pool.putconn(conn)


def ensure_feedback_table():
    """Create a durable feedback table for future Val.Ai evaluation/fine-tuning datasets."""
    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS valai_chat_feedback (
                    id BIGSERIAL PRIMARY KEY,
                    response_id TEXT NOT NULL,
                    company_name TEXT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    rating VARCHAR(20) NOT NULL,
                    reason TEXT,
                    comment TEXT,
                    corrected_answer TEXT,
                    sources_json JSONB DEFAULT '[]'::jsonb,
                    page_url TEXT,
                    user_agent TEXT,
                    ip_address TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_valai_chat_feedback_response_id
                ON valai_chat_feedback(response_id);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_valai_chat_feedback_company_created
                ON valai_chat_feedback(company_name, created_at DESC);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_valai_chat_feedback_rating_created
                ON valai_chat_feedback(rating, created_at DESC);
            """)
        print("Feedback table ready: valai_chat_feedback")
    except Exception as e:
        print(f"Feedback table setup failed: {str(e)}")
    finally:
        release_db_conn(conn)
