import re
from typing import Dict, Any


INTENT_KEYWORDS = {
    "order_book": {
        "triggers": ["order book", "orderbook", "order backlog", "backlog", "unexecuted order", "pending order", "order pipeline"],
        "exact_phrases": [
            "consolidated order book", "consolidated order book across business verticals",
            "order book across business verticals", "order book as on", "healthy order book",
            "order book position", "order book stood at", "order book stands at", "order book of",
            "order book", "orderbook", "order backlog", "backlog", "unexecuted order",
            "unexecuted orders", "order inflow"
        ],
        "soft_phrases": ["loi", "letter of intent", "contract value", "order win", "order received", "order secured"],
    },
    "revenue": {
        "triggers": ["revenue", "sales", "turnover", "topline", "top line", "income from operations", "operating income", "total income"],
        "exact_phrases": [
            "income statement", "consolidated revenue", "consolidated revenue across business verticals",
            "revenue across business verticals", "revenue", "sales", "turnover",
            "income from operations", "operating income", "total income", "net sales"
        ],
        "soft_phrases": ["growth", "yoy", "qoq"],
    },
    "profitability": {
        "triggers": ["ebitda", "pat", "net profit", "profit after tax", "pbt", "profit before tax", "margin", "gross margin", "ebitda margin", "operating margin", "profitability"],
        "exact_phrases": ["income statement", "ebitda", "pat", "profit after tax", "reported pat", "adjusted pat", "net profit", "pbt", "profit before tax", "gross margin", "ebitda margin", "operating margin", "pat margin", "margin"],
        "soft_phrases": ["profitability", "operating leverage"],
    },
    "debt": {
        "triggers": ["debt", "borrowings", "net debt", "gross debt", "leverage", "debt equity", "debt to equity"],
        "exact_phrases": ["balance sheet", "net debt", "gross debt", "total debt", "debt", "borrowings", "debt equity", "debt to equity", "leverage"],
        "soft_phrases": ["finance cost", "interest cost"],
    },
    "cash_flow": {
        "triggers": ["cash flow", "cashflow", "operating cash flow", "free cash flow", "cfo", "fcf", "working capital"],
        "exact_phrases": ["cash flow statement", "free cash flow", "operating cash flow", "cash flow from operations", "cash flows from operations", "cash flow", "cashflow", "working capital", "cfo", "fcf"],
        "soft_phrases": ["receivables", "inventory", "payables"],
    },
    "capex": {
        "triggers": ["capex", "capital expenditure", "capacity", "expansion", "plant", "facility", "greenfield", "brownfield"],
        "exact_phrases": ["capex", "capital expenditure", "capacity expansion", "capacity", "expansion", "plant", "facility", "greenfield", "brownfield"],
        "soft_phrases": ["commissioning", "utilisation", "utilization"],
    },
    "valuation": {
        "triggers": ["valuation", "pe", "p/e", "ev ebitda", "ev/ebitda", "market cap", "multiple", "enterprise value", "target price"],
        "exact_phrases": ["market cap", "market capitalization", "enterprise value", "ev/ebitda", "ev ebitda", "valuation", "pe", "p/e", "multiple", "target price"],
        "soft_phrases": ["rating", "buy", "add", "hold", "sell"],
    },
    "shareholding": {
        "triggers": [
            "shareholding", "share holding", "shareholding pattern", "share holding pattern",
            "promoter holding", "promoter shareholding", "promoter share holding",
            "fii", "fiis", "dii", "diis", "public holding", "pledge", "pledged"
        ],
        "exact_phrases": [
            "shareholding pattern", "share holding pattern", "shareholding", "share holding",
            "promoter holding", "promoter shareholding", "promoter share holding",
            "promoter", "fii", "fiis", "dii", "diis", "public holding",
            "public", "pledge", "pledged", "capital market data"
        ],
        "soft_phrases": [
            "shareholders", "institutional holding", "non promoter", "capital market data"
        ],
    },
    "segment_contribution": {
        "triggers": [
            "contribute", "contribution", "revenue contribution",
            "volume contribution", "sales mix", "revenue mix",
            "volume mix", "product mix", "segment contribution",
            "how much", "percentage contribution", "share of revenue",
            "share of volume", "contribution to revenue", "contribution to volume"
        ],
        "exact_phrases": [
            "revenue contribution", "volume contribution",
            "sales mix", "revenue mix", "volume mix", "product mix",
            "segment contribution", "share of revenue", "share of volume",
            "contribution to revenue", "contribution to volume",
            "agri paper", "agro paper", "agro based paper",
            "paper board", "kraft paper", "writing and printing",
            "specialty paper", "maplitho", "creamwove"
        ],
        "soft_phrases": [
            "revenue", "volume", "sales", "tonnes", "mt", "tpa", "tpd",
            "capacity", "utilisation", "utilization", "segment", "product",
            "mix", "paper"
        ],
    },
    "growth_drivers": {
        "triggers": [
            "growth driver", "growth drivers", "key driver", "key drivers", "drivers",
            "business strategy", "business strategies", "growth outlook", "future growth",
            "what will drive", "what drives", "growth levers", "strategy"
        ],
        "exact_phrases": [
            "business strategies", "business strategy", "growth drivers", "growth driver",
            "growth outlook", "future growth", "key drivers", "increasing penetration",
            "existing markets", "new markets", "diversifying into new markets",
            "technology and digitization", "technology & digitization", "digitization",
            "digital", "paperless onboarding", "digilocker", "stp", "straight through processing",
            "ev2ws", "ev3ws", "ev2w", "ev3w", "2ws", "3ws",
            "brand recall", "new customers", "geographic expansion", "network expansion",
            "branch expansion", "disbursement", "aum", "operational highlights"
        ],
        "soft_phrases": [
            "expansion", "penetration", "dealer", "dealers", "scheme", "schemes",
            "professionals", "used 2w", "used two wheeler", "ev financing",
            "marketing", "cinema advertising", "customer", "customers", "loan products"
        ],
    },
    "guidance": {
        "triggers": ["guidance", "outlook", "target", "projection", "estimate", "management expects", "future growth"],
        "exact_phrases": ["guidance", "outlook", "target", "projection", "estimate", "management expects", "growth outlook"],
        "soft_phrases": ["strategy", "drivers", "opportunity"],
    },
}


def detect_query_intent(question: str) -> Dict[str, Any]:
    q = question.lower()
    matched_intents = []

    for intent, cfg in INTENT_KEYWORDS.items():
        for trigger in cfg["triggers"]:
            if trigger in q:
                matched_intents.append(intent)
                break

    if not matched_intents:
        matched_intents = ["general"]

    # Intent priority matters. A question like
    # "How much does Agri Paper contribute to revenue and volume?"
    # may match revenue + valuation + segment_contribution.
    # But the user's actual task is contribution/mix, not generic revenue.
    priority_order = [
        "segment_contribution",
        "shareholding",
        "order_book",
        "growth_drivers",
        "profitability",
        "revenue",
        "debt",
        "cash_flow",
        "capex",
        "valuation",
        "risk",
        "guidance",
        "general",
    ]

    primary_intent = matched_intents[0]
    for preferred in priority_order:
        if preferred in matched_intents:
            primary_intent = preferred
            break

    if primary_intent == "general":
        exact_phrases = [
            "revenue", "sales", "ebitda", "pat", "profit", "order book", "debt",
            "capex", "margin", "guidance", "outlook", "business strategies",
            "growth drivers", "operational highlights"
        ]
        soft_phrases = []
    else:
        exact_phrases = INTENT_KEYWORDS[primary_intent]["exact_phrases"]
        soft_phrases = INTENT_KEYWORDS[primary_intent]["soft_phrases"]

    return {
        "primary_intent": primary_intent,
        "matched_intents": matched_intents,
        "exact_phrases": list(dict.fromkeys(exact_phrases)),
        "soft_phrases": list(dict.fromkeys(soft_phrases)),
    }


def detect_period_preference(question: str, intent: str) -> Dict[str, Any]:
    q = question.lower()

    explicit_quarter = bool(re.search(r"\bq[1-4]\b|\bquarter\b|\bquarterly\b", q))
    explicit_9m = "9m" in q or "nine month" in q or "nine-month" in q
    explicit_h1_h2 = bool(re.search(r"\bh[12]\b|half year|half-year", q))
    explicit_fy = bool(re.search(r"\bfy\s*-?\s*\d{2}\b|\bfy\d{2}\b|full year|annual", q))

    fy_match = re.search(r"\bfy\s*-?\s*(\d{2})\b|\bfy(\d{2})\b", q)
    requested_fy = None
    if fy_match:
        requested_fy = fy_match.group(1) or fy_match.group(2)

    full_year_default_intents = {"revenue", "profitability", "debt", "cash_flow", "capex", "valuation"}
    prefer_full_year = (
        intent in full_year_default_intents
        and not explicit_quarter
        and not explicit_9m
        and not explicit_h1_h2
    )

    return {
        "explicit_quarter": explicit_quarter,
        "explicit_9m": explicit_9m,
        "explicit_h1_h2": explicit_h1_h2,
        "explicit_fy": explicit_fy,
        "requested_fy": requested_fy,
        "prefer_full_year": prefer_full_year,
    }


def detect_specific_metric(question: str, intent: str) -> Dict[str, Any]:
    q = question.lower()

    if intent == "order_book":
        return {"metric_key": "order_book", "metric_label": "order book", "phrases": INTENT_KEYWORDS["order_book"]["exact_phrases"]}
    if intent == "revenue":
        return {"metric_key": "revenue", "metric_label": "revenue", "phrases": ["income statement", "consolidated revenue", "revenue across business verticals", "revenue", "sales", "turnover", "total income", "income from operations"]}
    if intent == "profitability":
        if "ebitda margin" in q:
            return {"metric_key": "ebitda_margin", "metric_label": "EBITDA margin", "phrases": ["ebitda margin"], "percentage": True}
        if "gross margin" in q:
            return {"metric_key": "gross_margin", "metric_label": "gross margin", "phrases": ["gross margin"], "percentage": True}
        if "pat margin" in q:
            return {"metric_key": "pat_margin", "metric_label": "PAT margin", "phrases": ["pat margin"], "percentage": True}
        if "margin" in q:
            return {"metric_key": "margin", "metric_label": "margin", "phrases": ["ebitda margin", "gross margin", "operating margin", "pat margin", "margin"], "percentage": True}
        if "ebitda" in q:
            return {"metric_key": "ebitda", "metric_label": "EBITDA", "phrases": ["income statement", "ebitda"]}
        if "pbt" in q or "profit before tax" in q:
            return {"metric_key": "pbt", "metric_label": "PBT", "phrases": ["income statement", "pbt", "profit before tax"]}
        return {"metric_key": "pat", "metric_label": "PAT / net profit", "phrases": ["income statement", "pat", "profit after tax", "reported pat", "adjusted pat", "net profit"]}
    if intent == "debt":
        if "net debt" in q:
            return {"metric_key": "net_debt", "metric_label": "net debt", "phrases": ["balance sheet", "net debt"]}
        if "debt equity" in q or "debt to equity" in q:
            return {"metric_key": "debt_equity", "metric_label": "debt-to-equity", "phrases": ["debt equity", "debt to equity"], "ratio": True}
        return {"metric_key": "debt", "metric_label": "debt / borrowings", "phrases": ["balance sheet", "net debt", "gross debt", "total debt", "debt", "borrowings"]}
    if intent == "cash_flow":
        if "free cash flow" in q or "fcf" in q:
            return {"metric_key": "fcf", "metric_label": "free cash flow", "phrases": ["cash flow statement", "free cash flow", "fcf"]}
        if "working capital" in q:
            return {"metric_key": "working_capital", "metric_label": "working capital", "phrases": ["working capital"]}
        return {"metric_key": "cash_flow", "metric_label": "cash flow", "phrases": ["cash flow statement", "cash flow from operations", "cash flows from operations", "operating cash flow", "cash flow", "cfo"]}
    if intent == "capex":
        return {"metric_key": "capex", "metric_label": "capex / capacity expansion", "phrases": ["capex", "capital expenditure", "capacity expansion", "capacity", "expansion"]}
    if intent == "valuation":
        if "market cap" in q:
            return {"metric_key": "market_cap", "metric_label": "market capitalization", "phrases": ["market cap", "market capitalization"]}
        if "target price" in q:
            return {"metric_key": "target_price", "metric_label": "target price", "phrases": ["target price"]}
        if "ev/ebitda" in q or "ev ebitda" in q:
            return {"metric_key": "ev_ebitda", "metric_label": "EV/EBITDA", "phrases": ["ev/ebitda", "ev ebitda"], "ratio": True}
        return {"metric_key": "valuation", "metric_label": "valuation", "phrases": ["valuation", "pe", "p/e", "market cap", "enterprise value", "multiple"]}
    if intent == "shareholding":
        return {
            "metric_key": "shareholding",
            "metric_label": "shareholding",
            "phrases": INTENT_KEYWORDS["shareholding"]["exact_phrases"],
            "percentage": True,
        }
    if intent == "segment_contribution":
        return {
            "metric_key": "segment_contribution",
            "metric_label": "segment / product contribution",
            "phrases": INTENT_KEYWORDS["segment_contribution"]["exact_phrases"],
            "percentage": True,
        }
    if intent == "growth_drivers":
        return {
            "metric_key": "growth_drivers",
            "metric_label": "growth drivers",
            "phrases": INTENT_KEYWORDS["growth_drivers"]["exact_phrases"],
        }
    return {"metric_key": intent, "metric_label": intent.replace("_", " "), "phrases": []}



# ============================================================
# Segmental breakup intent wrapper
# Added to catch questions like:
# "segmental breakup", "business mix", "revenue mix", "segment-wise revenue"
# ============================================================

from valai_backend.services.text_utils import normalize_text as _segmental_normalize_text

_SEGMENTAL_BREAKUP_EXACT_PHRASES = [
    "segmental breakup",
    "segment breakup",
    "segment wise breakup",
    "segment-wise breakup",
    "segmental break up",
    "business breakup",
    "business break up",
    "business mix",
    "revenue mix",
    "segment revenue mix",
    "segment revenue",
    "segment wise revenue",
    "segment-wise revenue",
    "segment contribution",
    "business segment contribution",
    "which segment contributes",
    "how much each segment contributes",
    "revenue contribution by segment",
    "segmental revenue contribution",
]

_SEGMENTAL_BREAKUP_SEARCH_PHRASES = [
    "business segments",
    "segment performance",
    "segmental performance",
    "% of revenue",
    "of revenue",
    "revenue contribution",
    "cash logistics",
    "atm cash management",
    "managed services",
    "technology solutions",
    "managed services and technology solutions",
    "technology and payment solutions",
    "revenue",
    "ebit",
    "ebit %",
]


if "_original_detect_query_intent_for_segmental_breakup" not in globals():
    _original_detect_query_intent_for_segmental_breakup = detect_query_intent


def detect_query_intent(question: str):
    meta = _original_detect_query_intent_for_segmental_breakup(question)

    q = _segmental_normalize_text(question or "")

    is_segmental = any(p in q for p in _SEGMENTAL_BREAKUP_EXACT_PHRASES)

    # Also catch shorter user phrasing like "their breakup" when segment/business/revenue context exists.
    if not is_segmental:
        if ("breakup" in q or "break up" in q or "mix" in q) and (
            "segment" in q or "business" in q or "revenue" in q
        ):
            is_segmental = True

    if is_segmental:
        meta["primary_intent"] = "segmental_breakup"

        matched = meta.get("matched_intents") or []
        if "segmental_breakup" not in matched:
            matched.insert(0, "segmental_breakup")
        meta["matched_intents"] = matched

        exact = meta.get("exact_phrases_used") or []
        for phrase in _SEGMENTAL_BREAKUP_EXACT_PHRASES + _SEGMENTAL_BREAKUP_SEARCH_PHRASES:
            if phrase not in exact:
                exact.append(phrase)
        meta["exact_phrases_used"] = exact

        soft = meta.get("soft_phrases_used") or []
        for phrase in _SEGMENTAL_BREAKUP_SEARCH_PHRASES:
            if phrase not in soft:
                soft.append(phrase)
        meta["soft_phrases_used"] = soft

    return meta

