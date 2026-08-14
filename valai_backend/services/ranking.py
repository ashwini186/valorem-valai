import re
from typing import List, Dict, Any, Optional

from valai_backend.services.company_matcher import recency_boost_from_text
from valai_backend.services.text_utils import (
    normalize_text,
    has_number,
    extract_category,
    extract_document,
    extract_period_score,
    extract_latest_explicit_date_score,
)


PLANT_QUERY_TERMS = (
    "plant",
    "plants",
    "manufacturing plant",
    "manufacturing plants",
    "factory",
    "factories",
    "facility",
    "facilities",
    "manufacturing facility",
    "manufacturing facilities",
    "location",
    "locations",
    "located",
    "where located",
    "where are",
    "geographical presence",
    "geographic presence",
    "manufacturing presence",
)

PLANT_ANSWER_TERMS = (
    "manufacturing plants",
    "manufacturing plant",
    "plant locations",
    "plant location",
    "geographical presence",
    "geographic presence",
    "manufacturing facilities",
    "manufacturing facility",
    "facilities across india",
    "manufacturing locations",
    "total capacity",
    "capacity",
    "factory",
    "factories",
    "facility",
    "facilities",
    "kapasan",
    "chittorgarh",
    "sahibabad",
    "gajraula",
    "samlaya",
    "samlya",
    "savli",
    "vadodara",
    "rajasthan",
    "uttar pradesh",
    "gujarat",
    "haryana",
    "maharashtra",
    "tamil nadu",
    "karnataka",
    "andhra pradesh",
    "telangana",
    "madhya pradesh",
)

ALL_LIST_QUERY_TERMS = (
    "all",
    "list",
    "complete",
    "full",
    "every",
    "each",
    "where are",
    "where is",
    "located",
    "locations",
)


def _safe_lower(value: Any) -> str:
    return str(value or "").lower()


def _intent_question_text(intent_meta: Dict[str, Any]) -> str:
    """
    Builds a robust question string from intent metadata.
    Different parts of ValAi may store the original user query under different keys,
    so this checks multiple likely fields and also includes exact/soft phrases.
    """
    parts: List[str] = []

    for key in (
        "question",
        "query",
        "user_query",
        "user_question",
        "original_question",
        "raw_question",
        "rewritten_question",
        "normalized_question",
    ):
        value = intent_meta.get(key)
        if value:
            parts.append(str(value))

    for key in ("exact_phrases", "soft_phrases", "keywords", "query_terms"):
        values = intent_meta.get(key, [])
        if isinstance(values, (list, tuple, set)):
            parts.extend(str(v) for v in values if v)
        elif values:
            parts.append(str(values))

    primary_intent = intent_meta.get("primary_intent")
    if primary_intent:
        parts.append(str(primary_intent))

    return " ".join(parts).lower()


def _is_plant_location_query(intent_meta: Dict[str, Any]) -> bool:
    q = _intent_question_text(intent_meta)
    return any(term in q for term in PLANT_QUERY_TERMS)


def _is_all_list_query(intent_meta: Dict[str, Any]) -> bool:
    q = _intent_question_text(intent_meta)
    return any(term in q for term in ALL_LIST_QUERY_TERMS)


def _count_plant_location_hits(text: str) -> int:
    """
    Counts known plant/location/capacity terms in a chunk.
    This helps ranking prefer complete plant-location slides/tables over one-off
    commentary like 'new facility at Samlya'.
    """
    return sum(1 for term in PLANT_ANSWER_TERMS if term in text)


def _apply_plant_location_score(score: float, text: str, intent_meta: Dict[str, Any]) -> float:
    """
    Generic boost for plant/factory/facility/location questions.

    Goal:
    - Prefer direct plant-location tables and geography/manufacturing slides.
    - Avoid answering from a single expansion/outlook bullet when user asks for
      all plants or where plants are located.
    """
    if not _is_plant_location_query(intent_meta):
        return score

    is_all_list = _is_all_list_query(intent_meta)
    location_hits = _count_plant_location_hits(text)

    # Strong heading/table boosts.
    if "manufacturing plants" in text:
        score += 180
    if "plant locations" in text or "plant location" in text:
        score += 170
    if "geographical presence" in text or "geographic presence" in text:
        score += 125
    if "manufacturing facilities across india" in text or "facilities across india" in text:
        score += 120
    if "manufacturing locations" in text:
        score += 110
    if "total capacity" in text and ("plant" in text or "manufacturing" in text or "facility" in text):
        score += 90

    # Boost chunks containing many location names / states.
    # This is what helps the full plant list beat a single Samlya bullet.
    if location_hits >= 8:
        score += 220
    elif location_hits >= 6:
        score += 170
    elif location_hits >= 4:
        score += 120
    elif location_hits >= 2:
        score += 55

    # Common table pattern: product + city/state locations.
    if (
        ("ssp" in text or "latex" in text or "adhesive" in text or "spva" in text or "wood finishes" in text)
        and (
            "rajasthan" in text
            or "gujarat" in text
            or "uttar pradesh" in text
            or "vadodara" in text
            or "chittorgarh" in text
            or "gajraula" in text
            or "sahibabad" in text
        )
    ):
        score += 130

    # If the user asks for all/list/where located, do not let a single expansion
    # bullet dominate the answer.
    single_facility_commentary = (
        ("commence" in text or "commission" in text or "setting up" in text or "expansion" in text)
        and ("samlya" in text or "samlaya" in text or "vadodara" in text)
        and "manufacturing plants" not in text
        and "plant locations" not in text
        and "geographical presence" not in text
    )
    if is_all_list and single_facility_commentary:
        score -= 95

    # For all/list queries, chunks that mention only one plant/location should not outrank
    # full tables. Keep them as supporting evidence, not primary evidence.
    known_specific_locations = [
        "kapasan",
        "sahibabad",
        "gajraula",
        "samlaya",
        "samlya",
        "vadodara",
        "chittorgarh",
    ]
    specific_count = sum(1 for loc in known_specific_locations if loc in text)
    if is_all_list and specific_count <= 1 and not any(
        heading in text for heading in ("manufacturing plants", "plant locations", "geographical presence")
    ):
        score -= 45

    return score


def compute_chunk_score(chunk: Dict[str, Any], intent_meta: Dict[str, Any], detected_company: Optional[str]) -> float:
    content = chunk.get("content") or ""
    company_name = chunk.get("company_name") or ""
    dataset = chunk.get("dataset") or ""
    method = chunk.get("retrieval_method") or ""
    distance = chunk.get("distance")

    category = extract_category(content)
    document = extract_document(content)
    text = f"{company_name} {document} {category} {content}".lower()

    score = 0.0

    if detected_company and company_name.lower() == detected_company.lower():
        score += 35
    elif detected_company and detected_company.lower() in text:
        score += 20

    if method == "full_year_financial_search":
        score += 95
    elif method == "exact_metric_company_search":
        score += 60
    elif method == "keyword_company_search":
        score += 45
    elif method == "company_vector_search":
        score += 25
    elif method == "global_vector_search":
        score += 8

    for phrase in intent_meta.get("exact_phrases", []):
        if phrase.lower() in text:
            score += 40
    for phrase in intent_meta.get("soft_phrases", []):
        if phrase.lower() in text:
            score += 12

    # Generic latest-data ranking across all intents.
    recency_text = f"{chunk.get('published_date') or ''} {document} {category} {content[:3500]}"
    score += recency_boost_from_text(recency_text)

    primary_intent = intent_meta["primary_intent"]
    period_pref = intent_meta.get("period_preference", {})
    prefer_full_year = period_pref.get("prefer_full_year", False)
    requested_fy = period_pref.get("requested_fy")

    if prefer_full_year:
        if requested_fy:
            fy_patterns = [
                f"fy{requested_fy}", f"fy {requested_fy}", f"fy-{requested_fy}",
                f"fy20{requested_fy}", f"fy 20{requested_fy}", f"fy-20{requested_fy}",
                f"q4-fy{requested_fy}", f"q4 fy{requested_fy}", f"q4/fy{requested_fy}",
                f"q4-fy20{requested_fy}", f"q4 fy20{requested_fy}", f"q4/fy20{requested_fy}",
            ]
            if any(p in text for p in fy_patterns):
                score += 140
        else:
            if re.search(r"\bfy\s*-?\s*26\b|\bfy26\b|\bfy\s*2026\b|\bfy-2026\b", text, re.IGNORECASE):
                score += 80

        if "income statement" in text:
            score += 120
        if "balance sheet" in text and primary_intent in ["debt", "cash_flow"]:
            score += 70
        if "cash flow" in text and primary_intent == "cash_flow":
            score += 90
        if "particulars fy25 fy26" in text or "fy25 fy26 fy27e" in text:
            score += 90
        if "consolidated – inr mn" in text or "consolidated - inr mn" in text or "consolidated inr mn" in text:
            score += 65
        if "full year" in text or "annual report" in text:
            score += 70

        # Strong penalty for interim-only sources when user asked generic/full-year metric.
        if "9m-fy" in text or "9m fy" in text or "9m/" in text:
            score -= 105
        if "h1-fy" in text or "h1 fy" in text or "h1/" in text:
            score -= 85
        if re.search(r"\bq[1-3]\s*[-/]?\s*fy", text, re.IGNORECASE):
            score -= 75

    if primary_intent == "order_book":
        if "order book as on" in text:
            score += 170
        elif "consolidated order book" in text:
            score += 160
        elif "order book across business verticals" in text:
            score += 150
        elif "healthy order book" in text:
            score += 120
        elif "order book" in text:
            score += 100
        elif "order backlog" in text or "backlog" in text:
            score += 75
        if ("order worth" in text or "order received" in text or "order secured" in text or "secured an order" in text) and "order book" not in text and "backlog" not in text:
            score -= 40

    if primary_intent == "revenue":
        if "income statement" in text and "revenue" in text:
            score += 160
        elif "revenue" in text:
            score += 90
        if "sales" in text or "total income" in text:
            score += 65
        if "consolidated revenue across business verticals" in text:
            score += 45
        # For revenue queries, mixed order-book chart chunks should not dominate full-year financial tables.
        if "order book as on" in text:
            score -= 55
        if "consolidated order book" in text:
            score -= 45

    if primary_intent == "segment_contribution":
        if "revenue contribution" in text or "volume contribution" in text:
            score += 240

        if "sales mix" in text or "revenue mix" in text or "volume mix" in text:
            score += 220

        if "product mix" in text or "segment contribution" in text:
            score += 190

        if "share of revenue" in text or "share of volume" in text:
            score += 180

        if "contribution to revenue" in text or "contribution to volume" in text:
            score += 180

        if "agri paper" in text or "agro paper" in text or "agro based paper" in text:
            score += 170

        if "revenue" in text and "volume" in text:
            score += 140

        if ("raw material" in text or "agro-residue" in text or "agro residue" in text) and "revenue" not in text and "volume" not in text:
            score -= 140

    if primary_intent == "growth_drivers":
        # Strongly prioritize strategy/outlook slides over generic financial tables.
        if "business strategies" in text or "business strategy" in text:
            score += 220
        if "growth drivers" in text or "growth outlook" in text or "future growth" in text:
            score += 180
        if "operational highlights" in text:
            score += 120
        if "increasing penetration" in text or "existing markets" in text:
            score += 120
        if "new markets" in text or "diversifying into new markets" in text or "geographic expansion" in text or "network expansion" in text:
            score += 115
        if "technology and digitization" in text or "technology & digitization" in text or "digitization" in text or "paperless onboarding" in text or "digilocker" in text or "straight through processing" in text or " stp " in text:
            score += 110
        if "ev2ws" in text or "ev3ws" in text or "ev2w" in text or "ev3w" in text or "2ws" in text or "3ws" in text:
            score += 100
        if "brand recall" in text or "new customers" in text or "attract new customers" in text:
            score += 95
        if "disbursement" in text or "aum" in text:
            score += 70
        if "dealer" in text or "dealers" in text or "schemes" in text or "professionals" in text:
            score += 55
        # Financial statement tables can provide supporting metrics, but should not dominate strategy chunks.
        if "income statement" in text:
            score -= 35
        if "balance sheet" in text:
            score -= 25

    if primary_intent == "shareholding":
        latest_date_score = extract_latest_explicit_date_score(
            f"{chunk.get('published_date') or ''} {document} {category} {content}"
        )
        if latest_date_score:
            latest_year = latest_date_score // 10000
            latest_month = (latest_date_score // 100) % 100
            # Strong recency weighting for shareholding: latest capital-market slides must beat old filings.
            score += max(0, latest_year - 2020) * 110
            score += latest_month * 6
            if latest_year <= 2023:
                score -= 180

        if any(p in text for p in ["31st march 2026", "31 march 2026", "march 2026", "q4-fy26", "q4 fy26", "fy26"]):
            score += 260

        if any(p in text for p in ["september 2023", "sep 2023", "30 september 2023", "september 30 2023"]):
            score -= 260

        if "shareholding pattern" in text or "share holding pattern" in text:
            score += 180

        if "capital market data" in text:
            score += 120

        if "promoter" in text and ("public" in text or "dii" in text or "diis" in text or "fii" in text or "fiis" in text):
            score += 120

        if "promoter" in text:
            score += 80

        if "fii" in text or "fiis" in text or "dii" in text or "diis" in text:
            score += 65

        if "pledge" in text or "pledged" in text:
            score += 60

    if primary_intent == "profitability":
        if "income statement" in text:
            score += 120
        if "ebitda" in text or "pat" in text or "net profit" in text:
            score += 90
        if "margin" in text:
            score += 50

    if primary_intent in ["debt", "cash_flow", "capex", "valuation", "shareholding"]:
        score += 70

    # Apply plant-location boost late so it can override generic recency/expansion chunks.
    score = _apply_plant_location_score(score, text, intent_meta)

    if has_number(content):
        score += 12
    if dataset == "master_rag":
        score += 8

    category_l = category.lower()
    if "earnings presentation" in category_l:
        score += 18
    elif "investor presentation" in category_l:
        score += 16
    elif "factsheet" in category_l:
        score += 13
    elif "research report" in category_l:
        score += 22 if prefer_full_year else 12
    elif "transcripts" in category_l or "concall" in category_l:
        score += 10
    elif "corporate announcement" in category_l:
        score += 7

    # For reported metrics, prefer company-issued material over third-party research
    # when both contain the same latest period. Research reports are still useful
    # but should not beat company presentations/factsheets/corporate-announcement chunks.
    reported_metric_intents = {
        "shareholding", "revenue", "profitability", "debt",
        "cash_flow", "capex", "order_book"
    }
    if primary_intent in reported_metric_intents:
        if (
            "earnings presentation" in category_l
            or "investor presentation" in category_l
            or "factsheet" in category_l
            or "corporate announcement" in category_l
            or dataset == "corporate_announcements"
        ):
            score += 55
        if "research report" in category_l:
            score -= 18

    score += min(extract_period_score(text), 300) / 20.0

    if distance is not None:
        try:
            score += max(0.0, 25.0 - float(distance) * 25.0)
        except Exception:
            pass

    return round(score, 4)


def sort_and_dedupe_chunks(chunks: List[Dict[str, Any]], intent_meta: Dict[str, Any], detected_company: Optional[str]) -> List[Dict[str, Any]]:
    seen = set()
    unique = []
    for chunk in chunks:
        chunk_id = chunk.get("id")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk["category"] = extract_category(chunk.get("content") or "")
        chunk["document"] = extract_document(chunk.get("content") or "")
        chunk["period_score"] = extract_period_score(chunk.get("content") or "")
        chunk["latest_date_score"] = extract_latest_explicit_date_score(
            f"{chunk.get('published_date') or ''} {chunk.get('document') or ''} {chunk.get('category') or ''} {chunk.get('content') or ''}"
        )
        chunk["final_score"] = compute_chunk_score(chunk, intent_meta, detected_company)
        unique.append(chunk)
    unique.sort(key=lambda x: x.get("final_score", 0), reverse=True)
    return unique
