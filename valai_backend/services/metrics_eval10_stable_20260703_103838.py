import re
from valai_backend.services.intent_detector import detect_specific_metric
from typing import List, Dict, Any, Optional, Tuple
from valai_backend.services.text_utils import (
    normalize_text,
    extract_category,
    extract_document,
    extract_as_on_date,
    extract_period_score,
    parse_date_score,
    normalize_date_key,
)
from valai_backend.services.answer_generator import clean_final_answer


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
