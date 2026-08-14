import re
from typing import Dict, Any, List


def _norm(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9%.\s₹/-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _has_number(text: str) -> bool:
    if not text:
        return False

    patterns = [
        r"\d+(?:\.\d+)?\s*%",
        r"\d+(?:\.\d+)?\s*(?:mn|million|cr|crore|crores|rs|inr|₹)",
        r"\d+(?:\.\d+)?\s*(?:tonnes|tons|mt|tpa|tpd|gwh|mwh|mw|kw)",
        r"\d+(?:,\d+)+(?:\.\d+)?",
    ]

    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _direct_metric_question(question: str) -> bool:
    q = _norm(question)

    direct_starters = [
        "what is", "what was", "how much", "how many",
        "give me", "tell me", "show me", "latest",
        "current", "as of", "value of", "amount of",
    ]

    metric_words = [
        "revenue", "sales", "total income", "ebitda", "pat", "profit",
        "margin", "order book", "debt", "borrowings", "capex",
        "capacity", "market cap", "valuation", "promoter", "shareholding",
        "fii", "dii", "public", "cash flow", "working capital",
        "guidance", "target", "realisation", "realization", "volume",
    ]

    has_direct_starter = any(x in q for x in direct_starters)
    has_metric_word = any(x in q for x in metric_words)

    return has_direct_starter and has_metric_word


def _trend_or_broad_question(question: str) -> bool:
    q = _norm(question)

    broad_terms = [
        "growth drivers", "drivers", "strategy", "strategies",
        "overview", "summarize", "summary", "explain",
        "why", "risk", "risks", "opportunities",
    ]

    trend_terms = [
        "trend", "changed", "change", "movement", "over time",
        "history", "yoy", "qoq", "compare", "comparison",
    ]

    return any(x in q for x in broad_terms + trend_terms)


def _requested_metric_terms(question: str, retrieval_meta: Dict[str, Any]) -> List[str]:
    q = _norm(question)
    intent = (retrieval_meta or {}).get("primary_intent", "general")
    metric_meta = (retrieval_meta or {}).get("metric_meta") or {}
    metric_key = metric_meta.get("metric_key") or intent

    terms: List[str] = []

    if "order book" in q or metric_key == "order_book":
        terms += ["order book"]

    if any(x in q for x in ["revenue", "sales", "turnover", "total income"]) or metric_key == "revenue":
        terms += ["revenue", "sales", "turnover", "total income", "income from operations", "net sales"]

    if any(x in q for x in ["ebitda", "operating profit"]):
        terms += ["ebitda", "operating profit"]

    if any(x in q for x in ["pat", "profit after tax", "net profit"]):
        terms += ["pat", "profit after tax", "net profit"]

    if "pbt" in q or "profit before tax" in q:
        terms += ["pbt", "profit before tax"]

    if "margin" in q:
        terms += ["margin", "ebitda margin", "pat margin", "gross margin", "operating margin"]

    if any(x in q for x in ["debt", "borrowings", "net debt"]):
        terms += ["debt", "borrowings", "net debt", "gross debt", "total debt"]

    if "capex" in q or "capital expenditure" in q:
        terms += ["capex", "capital expenditure"]

    if "capacity" in q:
        terms += ["capacity", "tpd", "tpa", "mtpa"]

    if any(x in q for x in ["shareholding", "promoter", "fii", "dii", "public holding"]):
        terms += ["shareholding", "promoter", "fii", "fiis", "dii", "diis", "public"]

    if "market cap" in q or "market capitalization" in q:
        terms += ["market cap", "market capitalization"]

    if "cash flow" in q or "cfo" in q:
        terms += ["cash flow", "cash flow from operations", "cfo", "operating cash flow"]

    if "working capital" in q:
        terms += ["working capital"]

    if "guidance" in q or "target" in q:
        terms += ["guidance", "target", "outlook", "expects", "expected"]

    if "realisation" in q or "realization" in q:
        terms += ["realisation", "realization", "realization per mt", "realisation per mt"]

    if "volume" in q:
        terms += ["volume", "sales volume", "paper sales volume", "mt"]

    return list(dict.fromkeys([t for t in terms if t]))


def context_contains_requested_metric(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> bool:
    ctx = _norm(context_block)
    if not ctx:
        return False

    terms = _requested_metric_terms(question, retrieval_meta)

    if not terms:
        return True

    has_term = any(term in ctx for term in terms)
    has_num = _has_number(ctx)

    return has_term and has_num


def should_force_direct_metric_fallback_before_llm(
    question: str,
    context_block: str,
    retrieval_meta: Dict[str, Any],
) -> bool:
    intent = (retrieval_meta or {}).get("primary_intent", "general")

    # Segment contribution has its own stricter guard.
    if intent == "segment_contribution":
        return False

    if _trend_or_broad_question(question):
        return False

    if not _direct_metric_question(question):
        return False

    return not context_contains_requested_metric(question, context_block, retrieval_meta)


def fallback_answer_for_direct_metric(question: str, retrieval_meta: Dict[str, Any]) -> str:
    metric_meta = (retrieval_meta or {}).get("metric_meta") or {}
    metric_label = metric_meta.get("metric_label") or (retrieval_meta or {}).get("primary_intent", "requested metric")
    metric_label = str(metric_label).replace("_", " ").strip()

    return (
        "**Quick view**\n"
        f"I do not have the exact **{metric_label}** available in the retrieved sources.\n\n"
        "**Requested data**\n"
        "| Metric | Availability |\n"
        "|---|---|\n"
        f"| {metric_label.title()} | Not available in retrieved sources |\n\n"
        "**Note**\n"
        "The retrieved sources may contain related information, but they do not clearly disclose the exact metric asked in the question."
    )
