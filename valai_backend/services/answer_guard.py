import re
from typing import Dict, Any


def _norm(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9%.\s/-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _has_numeric_metric(text: str) -> bool:
    if not text:
        return False

    patterns = [
        r"\d+(?:\.\d+)?\s*%",
        r"\d+(?:\.\d+)?\s*(?:mn|million|cr|crore|crores|tonnes|tons|mt|tpa|tpd|gwh|mwh|mw)",
        r"₹\s*\d+(?:\.\d+)?",
        r"inr\s*\d+(?:\.\d+)?",
    ]

    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def answer_satisfies_question(question: str, answer: str, retrieval_meta: Dict[str, Any]) -> bool:
    intent = (retrieval_meta or {}).get("primary_intent", "general")
    matched_intents = (retrieval_meta or {}).get("matched_intents", []) or []

    # If segment_contribution matched anywhere, treat fulfillment checks as contribution-sensitive.
    # This prevents adjacent-topic answers for questions asking contribution/revenue/volume mix.
    if intent != "segment_contribution" and "segment_contribution" in matched_intents:
        intent = "segment_contribution"

    q = _norm(question)
    a = _norm(answer)

    if not answer or not a:
        return False

    unavailable_signals = [
        "not available",
        "do not have",
        "does not contain",
        "not found",
        "could not find",
        "not disclosed",
        "not provided",
    ]

    says_unavailable = any(x in a for x in unavailable_signals)

    if intent == "segment_contribution":
        asks_revenue = "revenue" in q or "sales" in q
        asks_volume = "volume" in q or "tonnes" in q or "mt" in q
        asks_contribution = (
            "contribution" in q
            or "contribute" in q
            or "share of" in q
            or "mix" in q
            or "how much" in q
        )

        if asks_contribution and not says_unavailable and not _has_numeric_metric(answer):
            return False

        if asks_revenue and "revenue" not in a and "sales" not in a and not says_unavailable:
            return False

        if asks_volume and "volume" not in a and "tonnes" not in a and "mt" not in a and not says_unavailable:
            return False

        # Stop adjacent-topic answers such as raw-material strategy.
        raw_material_only = (
            ("raw material" in a or "agro residue" in a or "agro-residue" in a)
            and "revenue contribution" not in a
            and "volume contribution" not in a
            and not says_unavailable
        )
        if raw_material_only:
            return False

    return True


def fallback_answer_for_unsatisfied_question(question: str, retrieval_meta: Dict[str, Any]) -> str:
    intent = (retrieval_meta or {}).get("primary_intent", "general")
    matched_intents = (retrieval_meta or {}).get("matched_intents", []) or []

    if intent != "segment_contribution" and "segment_contribution" in matched_intents:
        intent = "segment_contribution"

    if intent == "segment_contribution":
        return (
            "**Quick view**\n"
            "I do not have the exact revenue and volume contribution for the requested product/segment in the current archives.\n\n"
            "**Requested data**\n"
            "| Metric | Availability |\n"
            "|---|---|\n"
            "| Revenue contribution | Not available in retrieved sources |\n"
            "| Volume contribution | Not available in retrieved sources |\n\n"
            "**Note**\n"
            "The retrieved sources contain related product, capacity or raw-material context, but they do not disclose the exact revenue and volume contribution asked in the question."
        )

    return (
        "**Quick view**\n"
        "I found related information in the current archives, but it does not directly answer the exact question asked."
    )

def should_force_clean_segment_fallback(question: str, answer: str, retrieval_meta: Dict[str, Any]) -> bool:
    intent = (retrieval_meta or {}).get("primary_intent", "general")
    matched_intents = (retrieval_meta or {}).get("matched_intents", []) or []

    if intent != "segment_contribution" and "segment_contribution" not in matched_intents:
        return False

    q = _norm(question)
    a = _norm(answer)

    asks_revenue = "revenue" in q or "sales" in q
    asks_volume = "volume" in q or "tonnes" in q or "mt" in q

    unavailable_signals = [
        "not available",
        "do not have",
        "does not disclose",
        "does not provide",
        "not disclosed",
        "not provided",
        "not found",
        "could not find",
        "do not have the exact",
        "not the exact",
    ]

    says_unavailable = any(x in a for x in unavailable_signals)

    has_revenue_contribution_value = bool(
        re.search(r"revenue contribution[^\\n\\r]{0,80}\\d+(?:\\.\\d+)?\\s*%", a, re.IGNORECASE)
        or re.search(r"\\d+(?:\\.\\d+)?\\s*%[^\\n\\r]{0,80}revenue contribution", a, re.IGNORECASE)
        or re.search(r"share of revenue[^\\n\\r]{0,80}\\d+(?:\\.\\d+)?\\s*%", a, re.IGNORECASE)
    )

    has_volume_contribution_value = bool(
        re.search(r"volume contribution[^\\n\\r]{0,80}\\d+(?:\\.\\d+)?\\s*%", a, re.IGNORECASE)
        or re.search(r"\\d+(?:\\.\\d+)?\\s*%[^\\n\\r]{0,80}volume contribution", a, re.IGNORECASE)
        or re.search(r"share of volume[^\\n\\r]{0,80}\\d+(?:\\.\\d+)?\\s*%", a, re.IGNORECASE)
    )

    # If user asked both revenue and volume contribution, both exact values are required.
    if asks_revenue and asks_volume:
        if not (has_revenue_contribution_value and has_volume_contribution_value):
            return True

    # If Gemini itself says exact data is unavailable, force the clean fallback.
    if says_unavailable:
        return True

    return False

def should_force_segment_fallback_before_llm(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> bool:
    intent = (retrieval_meta or {}).get("primary_intent", "general")
    matched_intents = (retrieval_meta or {}).get("matched_intents", []) or []

    if intent != "segment_contribution" and "segment_contribution" not in matched_intents:
        return False

    q = _norm(question)
    ctx = _norm(context_block)

    asks_contribution = (
        "contribution" in q
        or "contribute" in q
        or "share of" in q
        or "sales mix" in q
        or "revenue mix" in q
        or "volume mix" in q
        or "product mix" in q
        or "how much" in q
    )

    asks_revenue = "revenue" in q or "sales" in q
    asks_volume = "volume" in q or "tonnes" in q or "mt" in q

    if not (asks_contribution and asks_revenue and asks_volume):
        return False

    exact_revenue_terms = [
        "revenue contribution",
        "contribution to revenue",
        "share of revenue",
        "revenue mix",
        "sales mix",
        "product mix by revenue",
    ]

    exact_volume_terms = [
        "volume contribution",
        "contribution to volume",
        "share of volume",
        "volume mix",
        "product mix by volume",
        "production volume contribution",
    ]

    has_revenue_contribution_context = any(term in ctx for term in exact_revenue_terms)
    has_volume_contribution_context = any(term in ctx for term in exact_volume_terms)

    # If the user asks for both revenue and volume contribution,
    # do not let Gemini answer from adjacent context unless both are present.
    if not (has_revenue_contribution_context and has_volume_contribution_context):
        return True

    return False

