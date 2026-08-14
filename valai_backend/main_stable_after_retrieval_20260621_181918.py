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

def unit_to_mn_cr(value: float, unit: str) -> Tuple[Optional[float], Optional[float]]:
    unit = (unit or "").lower()
    if unit in ["mn", "million", "millions"]:
        return value, value / 10
    if unit in ["cr", "crore", "crores"]:
        return value * 10, value
    if unit in ["bn", "billion", "billions"]:
        return value * 1000, value * 100
    return None, None


def extract_amount_in_window(window: str) -> Optional[Dict[str, Any]]:
    if not window:
        return None

    patterns = [
        r"(?:~|approximately|around)?\s*(?:INR|Rs\.?|₹)\s*([\d,]+(?:\.\d+)?)\s*(Mn|Million|Millions|Cr|Crore|Crores|Bn|Billion|Billions)",
        r"(?:~|approximately|around)?\s*([\d,]+(?:\.\d+)?)\s*(Mn|Million|Millions|Cr|Crore|Crores|Bn|Billion|Billions)",
    ]

    for pattern in patterns:
        match = re.search(pattern, window, re.IGNORECASE)
        if not match:
            continue
        try:
            value = float(match.group(1).replace(",", ""))
        except Exception:
            continue
        unit = match.group(2)
        mn_value, cr_value = unit_to_mn_cr(value, unit)
        if mn_value is None and cr_value is None:
            continue
        return {"mn": mn_value, "cr": cr_value, "unit": unit, "raw_value": match.group(0).strip()}
    return None


def extract_percentage_in_window(window: str) -> Optional[Dict[str, Any]]:
    if not window:
        return None
    match = re.search(r"(-?\d{1,3}(?:\.\d+)?)\s*%", window)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except Exception:
        return None
    return {"percentage": value, "raw_value": match.group(0).strip()}


def get_metric_window(text: str, phrases: List[str], before: int = 140, after: int = 650) -> Optional[str]:
    if not text:
        return None
    clean = re.sub(r"\s+", " ", text)
    lower = clean.lower()
    positions = []
    for phrase in phrases:
        idx = lower.find(phrase.lower())
        if idx >= 0:
            positions.append(idx)
    if not positions:
        return None
    pos = min(positions)
    start = max(0, pos - before)
    end = min(len(clean), pos + after)
    return clean[start:end]


def extract_order_book_amount_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Only direct/simple order-book values. Complex chart/table calculations go to Gemini."""
    if not text:
        return None
    window = get_metric_window(
        text,
        ["healthy order book", "order book position", "order book stood", "order book stands", "order book", "order backlog", "backlog"],
        before=140,
        after=700,
    )
    if not window:
        return None
    return extract_amount_in_window(window)


def extract_generic_metric_from_text(text: str, metric_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    metric_key = metric_meta.get("metric_key")
    phrases = metric_meta.get("phrases", [])
    percentage = metric_meta.get("percentage", False)

    if metric_key == "order_book":
        return extract_order_book_amount_from_text(text)

    window = get_metric_window(text, phrases, before=140, after=650)
    if not window:
        return None

    if percentage:
        pct = extract_percentage_in_window(window)
        if pct:
            return pct

    amount = extract_amount_in_window(window)
    if amount:
        return amount

    if metric_meta.get("ratio"):
        match = re.search(r"(-?\d{1,3}(?:\.\d+)?)\s*x", window, re.IGNORECASE)
        if match:
            return {"ratio": float(match.group(1)), "raw_value": match.group(0).strip()}

    return None


# ============================================================
# 10. ROUTE COMPLEX CALCULATIONS TO GEMINI
# ============================================================

def should_use_gemini_calculation(question: str, chunks: List[Dict[str, Any]], retrieval_meta: Dict[str, Any]) -> bool:
    q = question.lower()
    intent = retrieval_meta.get("primary_intent", "")
    period_pref = retrieval_meta.get("period_preference", {})

    calculation_sensitive_intents = {"order_book", "revenue", "profitability", "debt", "cash_flow", "capex", "valuation", "shareholding"}
    if intent not in calculation_sensitive_intents:
        return False

    # Shareholding is usually stored in charts/tables; avoid fragile regex extraction.
    if intent == "shareholding":
        return True

    explicit_calculation_words = [
        "calculate", "calculated", "sum", "total", "add", "breakup", "break-up", "split",
        "segment", "segments", "business verticals", "verticals", "pie chart", "chart", "table"
    ]
    if any(word in q for word in explicit_calculation_words):
        return True

    # If generic/full-year financial metric and source has FY table, let Gemini read the table.
    if period_pref.get("prefer_full_year") and intent in {"revenue", "profitability", "debt", "cash_flow", "capex", "valuation"}:
        for chunk in chunks[:8]:
            text = re.sub(r"\s+", " ", chunk.get("content") or "").lower()
            if (
                "income statement" in text
                or "balance sheet" in text
                or "cash flow" in text
                or "particulars fy25 fy26" in text
                or "fy25 fy26 fy27e" in text
            ):
                return True

    complex_source_phrases = [
        "order book as on", "consolidated order book across business verticals",
        "order book across business verticals", "consolidated revenue across business verticals",
        "revenue across business verticals", "business verticals", "segment revenue",
        "revenue mix", "order book mix", "breakup", "split"
    ]

    for chunk in chunks[:8]:
        text = re.sub(r"\s+", " ", chunk.get("content") or "").lower()
        has_complex_phrase = any(phrase in text for phrase in complex_source_phrases)
        percentages = re.findall(r"\b\d{1,3}(?:\.\d+)?\s*%", text)
        large_numbers = re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{4,7}\b", text)
        if has_complex_phrase and len(large_numbers) >= 3 and len(percentages) >= 3:
            return True

    return False


# ============================================================
# 11. FAST DIRECT ANSWER LAYER
# ============================================================

def build_metric_record(chunk: Dict[str, Any], amount: Dict[str, Any], metric_meta: Dict[str, Any]) -> Dict[str, Any]:
    content = chunk.get("content") or ""
    as_on = extract_as_on_date(content)
    if not as_on:
        doc = chunk.get("document") or ""
        as_on = doc if doc else "the reported period"

    date_score = parse_date_score(as_on)
    category = chunk.get("category") or ""
    category_l = category.lower()

    source_quality = 0
    if "earnings presentation" in category_l:
        source_quality = 6
    elif "investor presentation" in category_l:
        source_quality = 5
    elif "factsheet" in category_l:
        source_quality = 4
    elif "research report" in category_l:
        source_quality = 4
    elif "transcripts" in category_l or "concall" in category_l:
        source_quality = 3

    note = ""
    content_l = content.lower()
    if metric_meta.get("metric_key") == "order_book":
        if "not including client forecasts" in content_l or "signed lois" in content_l:
            note = " This excludes client forecasts of the EMS division and signed LOIs for Transportation products."

    return {
        "source_id": chunk.get("id"),
        "company": chunk.get("company_name"),
        "document": chunk.get("document"),
        "category": category,
        "dataset": chunk.get("dataset"),
        "as_on": as_on,
        "date_score": date_score,
        "source_quality": source_quality,
        "metric_key": metric_meta.get("metric_key"),
        "metric_label": metric_meta.get("metric_label"),
        "mn": amount.get("mn"),
        "cr": amount.get("cr"),
        "percentage": amount.get("percentage"),
        "ratio": amount.get("ratio"),
        "raw_value": amount.get("raw_value"),
        "note": note,
        "score": chunk.get("final_score", 0),
        "period_score": chunk.get("period_score", 0),
    }


def dedupe_metric_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped = []
    seen = set()
    for item in records:
        date_key = normalize_date_key(item.get("as_on", ""))
        value_key = (item.get("metric_key"), date_key)
        if value_key in seen:
            continue
        seen.add(value_key)
        deduped.append(item)
    return deduped


def format_metric_value(item: Dict[str, Any]) -> str:
    if item.get("mn") is not None and item.get("cr") is not None:
        return f"~INR {item['mn']:,.0f} Mn (~INR {item['cr']:,.1f} Cr)"
    if item.get("cr") is not None:
        return f"~INR {item['cr']:,.1f} Cr"
    if item.get("percentage") is not None:
        return f"{item['percentage']:,.2f}%"
    if item.get("ratio") is not None:
        return f"{item['ratio']:,.2f}x"
    return item.get("raw_value") or "the reported value"


def try_fast_metric_answer(question: str, chunks: List[Dict[str, Any]], retrieval_meta: Dict[str, Any]) -> Optional[str]:
    intent = retrieval_meta.get("primary_intent")
    company = retrieval_meta.get("detected_company") or "the company"
    period_pref = retrieval_meta.get("period_preference", {})

    if intent not in ["order_book", "revenue", "profitability", "debt", "cash_flow", "capex", "valuation", "shareholding"]:
        return None

    # Shareholding values are usually in charts/tables and label-value pairing matters.
    # Always route shareholding questions to Gemini instead of regex extraction.
    if intent == "shareholding":
        return None

    # Full-year financial tables should go to Gemini, because rows like
    # "Revenue 7,427 9,627 11,360" do not contain units beside each value.
    if period_pref.get("prefer_full_year") and intent in {"revenue", "profitability", "debt", "cash_flow", "capex", "valuation"}:
        for chunk in chunks[:8]:
            text = (chunk.get("content") or "").lower()
            if "income statement" in text or "balance sheet" in text or "cash flow" in text or "fy25 fy26" in text:
                return None

    metric_meta = detect_specific_metric(question, intent)
    extracted = []
    for chunk in chunks:
        content = chunk.get("content") or ""
        amount = extract_generic_metric_from_text(content, metric_meta)
        if not amount:
            continue
        extracted.append(build_metric_record(chunk, amount, metric_meta))

    if not extracted:
        return None

    extracted.sort(
        key=lambda x: (x.get("date_score", 0), x.get("period_score", 0), x.get("source_quality", 0), x.get("score", 0)),
        reverse=True,
    )
    extracted = dedupe_metric_records(extracted)
    if not extracted:
        return None

    latest = extracted[0]
    trend = extracted[1:4]
    metric_label = latest.get("metric_label") or "metric"
    value_text = format_metric_value(latest)

    answer = (
        f"Based on the latest available retrieved source, **{company}** reported "
        f"**{metric_label}** of **{value_text}** as of **{latest['as_on']}**."
        f"{latest['note']}\n\n"
    )

    if trend:
        answer += f"**Recent {metric_label} trend:**\n"
        for item in trend:
            answer += f"- **{item['as_on']}**: {format_metric_value(item)}\n"
        answer += "\n"

    return clean_final_answer(answer)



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

def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    current_len = 0
    for i, chunk in enumerate(chunks, 1):
        text = compact_text(chunk.get("content", ""), max_len=1100)
        block = f"""
--- SOURCE {i} ---
SOURCE_ID: {chunk.get('id')}
COMPANY: {chunk.get('company_name')}
DATE: {chunk.get('published_date')}
DOCUMENT: {chunk.get('document')}
CATEGORY: {chunk.get('category')}
DATASET: {chunk.get('dataset')}
RETRIEVAL_METHOD: {chunk.get('retrieval_method')}
FINAL_RETRIEVAL_SCORE: {chunk.get('final_score')}
VECTOR_DISTANCE: {chunk.get('distance')}

CONTENT:
{text}
""".strip()
        if current_len + len(block) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(block)
        current_len += len(block)
    return "\n\n".join(context_parts)


def build_calculation_context_block(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    current_len = 0
    for i, chunk in enumerate(chunks[:8], 1):
        text = compact_text(chunk.get("content", ""), max_len=2600)
        block = f"""
--- SOURCE {i} ---
SOURCE_ID: {chunk.get('id')}
COMPANY: {chunk.get('company_name')}
DATE: {chunk.get('published_date')}
DOCUMENT: {chunk.get('document')}
CATEGORY: {chunk.get('category')}
DATASET: {chunk.get('dataset')}
RETRIEVAL_METHOD: {chunk.get('retrieval_method')}
FINAL_RETRIEVAL_SCORE: {chunk.get('final_score')}

CONTENT:
{text}
""".strip()
        if current_len + len(block) > CALC_CONTEXT_CHARS:
            break
        context_parts.append(block)
        current_len += len(block)
    return "\n\n".join(context_parts)


def clean_final_answer(answer: str) -> str:
    """Clean Gemini/fast-layer answers before sending them to the frontend."""
    if not answer:
        return "I do not have that data available in the current archives."

    answer = str(answer).strip()

    # Remove source-ID sections from user-facing output.
    answer = re.sub(
        r"\n?\s*\**Sources\s+used:\**\s*[#0-9,\s]+\.?\s*$",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    # Remove occasional source references Gemini may add in variations.
    answer = re.sub(
        r"\n?\s*\**Source\s*IDs?:\**\s*[#0-9,\s]+\.?\s*$",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    # Remove duplicate blank lines.
    answer = re.sub(r"\n{3,}", "\n\n", answer)

    return answer.strip() or "I do not have that data available in the current archives."

def enforce_latest_only_response(answer: str, retrieval_meta: Dict[str, Any]) -> str:
    """
    Final guardrail for direct metric questions.
    Gemini sometimes adds trend commentary from older rows even when not asked.
    Strip it for direct shareholding/metric questions when trend_requested is false.
    """
    answer = clean_final_answer(answer)
    if retrieval_meta.get("trend_requested"):
        return answer

    intent = retrieval_meta.get("primary_intent")
    if intent == "shareholding":
        # Remove Read-through / trend commentary when user asked for latest/direct holding only.
        answer = re.split(
            r"\n\s*(?:\*\*)?Read[- ]through(?:\*\*)?\s*\n",
            answer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        answer = re.split(
            r"\n\s*#{1,6}\s*Read[- ]through\s*\n",
            answer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()

    return clean_final_answer(answer)


def get_answer_style_instructions(retrieval_meta: Dict[str, Any]) -> str:
    intent = retrieval_meta.get("primary_intent", "general")

    base_style = """
Answer style rules:
1. Write like a senior capital-market analyst.
2. Be concise, structured, and decision-useful.
3. Do not include source IDs or a "Sources used" section.
4. Do not start with phrases like "Based on the retrieved sources" unless needed for clarity.
5. Use bold section labels like **Quick view**, **Key points**, **What to track**. Do not use markdown heading syntax such as ###.
6. Prefer exact numbers, periods and metrics where available.
7. Keep each bullet sharp: one idea per bullet.
8. Avoid generic statements unless supported by retrieved context.
9. If data is unavailable, say it clearly and do not fill gaps with assumptions.
10. Do not answer for any company other than retrieval_meta.detected_company.
11. Keep the answer compact unless the user asks for detail.
12. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap, give the latest available period first.
13. Do not mention older periods unless the user asks for trend, history, change, movement, increase/decrease, comparison, YoY or QoQ.
14. If older values are present in the source table, use them only to verify the latest value, not in the final answer.
"""

    if intent == "segment_contribution":
        return base_style + """
For segment / product contribution questions, use this structure:

**Quick view**
Directly state the requested contribution to revenue and volume.

**Contribution table**
| Metric | Contribution |
|---|---:|
| Revenue contribution | value if available |
| Volume contribution | value if available |

**Read-through**
Add 1-2 short bullets only if the contribution numbers are available.

Important:
- If the user asks "how much", "contribution", "revenue", or "volume", the answer must include the requested numeric value.
- If the exact revenue and volume contribution is not available, clearly say:
  "I found related information, but not the exact revenue and volume contribution in the current archives."
- Do not answer with raw-material mix, strategy, or general business commentary unless it directly answers the contribution question.
- Do not substitute raw-material contribution for revenue or volume contribution.
- Use bold section labels. Do not use markdown heading syntax like ###.
"""

    if intent == "growth_drivers":
        return base_style + """
For growth-driver questions, use this exact structure:

**Quick view**
One sentence summarizing the company’s growth setup.

**Key growth drivers**
- **Driver 1:** Short explanation with evidence/metric if available.
- **Driver 2:** Short explanation with evidence/metric if available.
- **Driver 3:** Short explanation with evidence/metric if available.
Add up to 5 drivers only if clearly supported by the retrieved sources.

**What to track**
- 3 to 5 monitorable indicators such as disbursement growth, AUM growth, geography expansion, product mix, asset quality, margins, cost of funds, order book, capacity utilization or execution.

**Key risk**
One short risk/caveat linked to the growth story, only if available in the retrieved sources.
"""

    if intent == "revenue":
        return base_style + """
For revenue questions, use this structure:

**Quick view**
State the latest relevant revenue figure with period and unit.

**Revenue trend**
- Latest full-year figure.
- Latest interim/quarterly figure only if useful.
- YoY/QoQ movement if available.

**Read-through**
Explain what drove the revenue movement in 2 to 3 bullets.

If the user did not ask for quarter/9M/H1, prefer the latest full-year FY figure over interim numbers.
"""

    if intent == "profitability":
        return base_style + """
For profitability questions, use this structure:

**Quick view**
State the latest EBITDA / PAT / margin figure with period.

**Profitability drivers**
- Revenue growth / operating leverage.
- Gross margin / EBITDA margin movement.
- Finance cost / depreciation / one-off items if relevant.

**What to track**
- EBITDA margin.
- PAT margin.
- Cost structure.
- One-off items.
"""

    if intent == "order_book":
        return base_style + """
For order-book questions, use this structure:

**Quick view**
State the latest order book with date and unit.

**Breakdown**
- Segment/customer/geography split if available.
- Include calculated total only when mathematically clear.

**Read-through**
Explain execution visibility and demand momentum in 2 to 3 bullets.

For chart/table calculations, validate that segment values match percentages before giving a calculated total.
"""

    if intent == "cash_flow":
        return base_style + """
For cash-flow questions, use this structure:

**Quick view**
State operating cash flow / free cash flow position.

**Cash-flow drivers**
- Working capital movement.
- Capex.
- Debt / interest / collections.
- Profitability conversion.

**What to track**
- CFO.
- FCF.
- Receivables / inventory / borrowings.
"""

    if intent == "debt":
        return base_style + """
For debt questions, use this structure:

**Quick view**
State latest debt / net debt / leverage figure.

**Debt profile**
- Borrowings / net debt.
- Debt-equity / leverage.
- Finance cost / repayment if available.

**What to track**
- Debt reduction.
- Cost of funds.
- Interest coverage.
- Working capital needs.
"""

    if intent == "valuation":
        return base_style + """
For valuation questions, use this structure:

**Quick view**
State valuation view only from retrieved sources.

**Valuation snapshot**
- Market cap / P/E / EV-EBITDA / target price if available.
- Compare with growth and margin outlook if available.

**Key caveat**
Mention whether the data is company-reported or analyst estimate.
"""

    if intent == "shareholding":
        return base_style + """
For shareholding questions, use this structure:

**Quick view**
State only the latest requested shareholding figure with date/period.

**Shareholding pattern**
- **Promoter:** latest percentage if available.
- **FII / NRI:** latest percentage if available.
- **DII:** latest percentage if available.
- **Public:** latest percentage if available.
- **Pledge:** mention only if available.

Important latest-data rules:
- Use the most recent shareholding date/period in retrieved context.
- Prefer March 2026 / FY26 / Q4-FY26 over 2025, 2024 or 2023 values.
- If retrieval_meta.trend_requested is false, DO NOT add **Read-through**, trend, history, or older-period commentary.
- If retrieval_meta.trend_requested is true, then add **Read-through** with historical movement.
- If the user asks promoter shareholding, return the latest promoter percentage in the Quick view.
- Do not mention older periods unless the user specifically asks for trend or comparison.
- Do not pick random nearby percentages.
- If a chart has labels like Promoter, FII, NRI, DII, DIIs, Public, preserve exact label-value pairing.
- If the chart says Promoter 46.88%, FII/NRI 2.37%, DII 21.51%, Public 29.24%, do not change or infer different values.
- Use bold section labels. Do not use markdown heading syntax like ###.
"""

    return base_style + """
For general questions, use this structure:

**Quick view**
One direct answer sentence.

**Key points**
- 3 to 5 concise bullets supported by retrieved context.

**What to track**
Add this section only if it is useful and supported by the context.
"""


def call_gemini_with_fallback(prompt: str, label: str = "Gemini") -> str:
    models_to_try = [GEMINI_MODEL, GEMINI_FALLBACK_MODEL]
    last_error = None
    for model_name in models_to_try:
        try:
            response = gemini_client.models.generate_content(model=model_name, contents=prompt)
            return clean_final_answer(response.text or "I do not have that data available in the current archives.")
        except Exception as e:
            last_error = e
            print(f"{label} model failed: {model_name} | Error: {str(e)}")
    raise last_error


def generate_calculation_answer(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> str:
    if should_force_segment_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_unsatisfied_question(question, retrieval_meta)

    if should_force_direct_metric_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_direct_metric(question, retrieval_meta)
    style_instructions = get_answer_style_instructions(retrieval_meta)

    prompt = f"""
You are Val.Ai, an expert capital-market and investor-relations intelligence assistant.

You must answer using ONLY the retrieved sources below.

This is a calculation-sensitive query.

Core rules:
Question fulfillment rule:
Before finalizing, check whether the answer directly answers the user's exact question.
If the user asks for a number, percentage, contribution, date, revenue, volume, margin, debt, shareholding, order book, capacity or guidance, the answer must provide that exact requested metric.
If the retrieved sources only contain related but different information, clearly say the exact metric is not available.
Do not answer adjacent topics.

1. Identify the latest relevant source by date/period.
2. For generic revenue, EBITDA, PAT, profit, debt or cash-flow questions without a specific quarter/9M/H1 request, prefer the latest full-year FY figure over interim Q3/9M/H1 figures.
3. Use interim Q3/9M/H1 data only if the user explicitly asks for Q3, 9M, H1, quarter, latest quarter, or interim performance.
4. If the user asks for FY26 or a full-year figure, prioritize rows/tables with FY26, Q4-FY26/FY26, Income Statement, Balance Sheet or Cash Flow Statement.
5. If a table says "Income Statement (Consolidated – INR Mn)" and has columns like FY25 FY26 FY27E, read the FY26 value from the row matching the requested metric.
6. If the latest source has a chart/table with segment-wise values, calculate the total only when safe.
7. Do not pair numbers with percentages only by text proximity.
8. If a pie chart has values and percentages, check whether each value / total approximately matches the percentage.
9. If there are multiple charts on one slide, do not mix values from different charts, and do not mix labels from one chart with values from another chart.
10. Preserve exact label-value pairing from the source. Do not infer or reorder labels unless you keep the pair intact.
11. Clearly say when a figure is calculated from segment values.
12. Convert INR Mn to INR Cr. Example: INR 17,001 Mn = INR 1,700.1 Cr.
13. Prefer company-issued Earnings Presentation / Investor Presentation for reported financial metrics. Use third-party Research Reports mainly for estimates, valuation or analyst view.
14. Do not hallucinate. If calculation is not safely possible, say so.
15. Do not include source IDs or a "Sources used" section.
16. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap:
    - Give the latest available period first.
    - Do not mention older periods unless the user asks for trend, history, change, movement, increase/decrease, comparison, YoY or QoQ.
    - If older values are present in the source table, use them only to verify the latest value, not in the final answer.
17. Use bold section labels like **Quick view**. Do not use markdown heading syntax such as ###.
18. Do not answer for any company other than retrieval_meta.detected_company.

{style_instructions}

Retrieval metadata:
{retrieval_meta}

User question:
{question}

Retrieved sources:
{context_block}

Now answer clearly.
"""
    answer = call_gemini_with_fallback(prompt, label="Gemini calculation")
    return enforce_latest_only_response(answer, retrieval_meta)


def generate_answer(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> str:
    if should_force_segment_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_unsatisfied_question(question, retrieval_meta)

    if should_force_direct_metric_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_direct_metric(question, retrieval_meta)
    style_instructions = get_answer_style_instructions(retrieval_meta)

    prompt = f"""
You are Val.Ai, an expert capital-market and investor-relations intelligence assistant for Valorem Advisors.

You must answer using ONLY the retrieved Valorem database sources below.

Core rules:
Question fulfillment rule:
Before finalizing, check whether the answer directly answers the user's exact question.
If the user asks for a number, percentage, contribution, date, revenue, volume, margin, debt, shareholding, order book, capacity or guidance, the answer must provide that exact requested metric.
If the retrieved sources only contain related but different information, clearly say the exact metric is not available.
Do not answer adjacent topics.

1. Give a direct capital-market style answer.
2. Prefer exact company-specific evidence over generic evidence.
3. Prefer company-issued Earnings Presentation / Investor Presentation for reported financial metrics. Use third-party Research Reports mainly for estimates, valuation or analyst view.
4. For generic revenue, EBITDA, PAT, profit, debt or cash-flow questions without a specific quarter/9M/H1 request, prefer the latest full-year FY figure over interim Q3/9M/H1 figures.
5. Use interim Q3/9M/H1 data only if the user explicitly asks for Q3, 9M, H1, quarter, latest quarter, or interim performance.
6. If the user asks for FY26 or a full-year figure, prioritize rows/tables with FY26, Q4-FY26/FY26, Income Statement, Balance Sheet or Cash Flow Statement.
7. If a table says "Income Statement (Consolidated – INR Mn)" and has columns like FY25 FY26 FY27E, read the FY26 value from the row matching the requested metric.
8. If a value can be calculated from clearly provided segment values, calculate it and say that it is calculated.
9. Mention period/date/document wherever available.
10. Convert simple Indian financial units when obvious:
    - INR 15,380 Mn = INR 1,538 Cr
    - INR 1,000 Mn = INR 100 Cr
11. Do not hallucinate.
12. Do not use outside knowledge.
13. If the answer is genuinely not available in the retrieved sources, say: "I do not have that data available in the current archives."
14. Do not include source IDs or a "Sources used" section.
15. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap:
    - Give the latest available period first.
    - If retrieval_meta.trend_requested is false, do not mention older periods, trends, historical movements, YoY/QoQ or comparisons.
    - If older values are present in the source table, use them only to verify the latest value, not in the final answer.
16. For shareholding specifically, prefer March 2026 / FY26 / Q4-FY26 data over 2025, 2024 or 2023 values when available.
17. Use bold section labels like **Quick view**. Do not use markdown heading syntax such as ###.
17. Do not answer for any company other than retrieval_meta.detected_company. If retrieved context is not for that company, say data is unavailable.

{style_instructions}

Retrieval metadata:
{retrieval_meta}

User question:
{question}

Retrieved Valorem intelligence sources:
{context_block}

Now answer clearly.
"""
    answer = call_gemini_with_fallback(prompt, label="Gemini")
    return enforce_latest_only_response(answer, retrieval_meta)


# ============================================================
# 13. DEBUG LOGGING
# ============================================================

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