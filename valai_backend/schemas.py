from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str
    dataset: str = "both"
    company_name: Optional[str] = None


class FeedbackRequest(BaseModel):
    response_id: str
    question: str
    answer: str
    rating: str
    company_name: Optional[str] = None
    reason: Optional[str] = None
    comment: Optional[str] = None
    corrected_answer: Optional[str] = None
    page_url: Optional[str] = None
    sources: List[Dict[str, Any]] = []


class FeedbackResponse(BaseModel):
    status: str
    feedback_id: Optional[int] = None


class SourceItem(BaseModel):
    id: int
    company: Optional[str] = None
    document: Optional[str] = None
    category: Optional[str] = None
    dataset: Optional[str] = None
    period: Optional[str] = None
    url: Optional[str] = None
    title: Optional[str] = None
    snippet: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem] = []
    response_id: Optional[str] = None
