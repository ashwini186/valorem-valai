import traceback

from fastapi import APIRouter, HTTPException, Request
from psycopg2.extras import Json

from valai_backend.config import DEBUG_MODE
from valai_backend.database import get_db_conn, release_db_conn
from valai_backend.schemas import FeedbackRequest, FeedbackResponse


router = APIRouter()


def normalize_feedback_rating(rating: str) -> str:
    rating_l = (rating or "").strip().lower()

    if rating_l in {"up", "thumbs_up", "good", "positive", "like"}:
        return "up"

    if rating_l in {"down", "thumbs_down", "bad", "negative", "dislike"}:
        return "down"

    if rating_l in {"neutral", "na", "n/a"}:
        return "neutral"

    return rating_l or "neutral"


@router.post("/api/feedback", response_model=FeedbackResponse)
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



