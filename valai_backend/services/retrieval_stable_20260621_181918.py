from typing import List, Dict, Any, Optional, Tuple

from psycopg2.extras import RealDictCursor

from valai_backend.config import (
    KEYWORD_LIMIT,
    COMPANY_VECTOR_LIMIT,
    GLOBAL_VECTOR_LIMIT,
    FINAL_CHUNK_LIMIT,
    IVFFLAT_PROBES,
)
from valai_backend.database import get_db_conn, release_db_conn
from valai_backend.model_clients import embedding_model
from valai_backend.services.text_utils import (
    map_dataset,
    is_trend_requested,
)
from valai_backend.services.intent_detector import (
    detect_query_intent,
    detect_period_preference,
    detect_specific_metric,
)
from valai_backend.services.company_matcher import (
    find_best_company_match,
    resolve_company_hint,
    resolve_company_aliases,
)
from valai_backend.services.ranking import sort_and_dedupe_chunks


def full_year_financial_search(cur, dataset_filter: List[str], company_names: Optional[List[str]], intent_meta: Dict[str, Any], limit: int = 12) -> List[Dict[str, Any]]:
    if not company_names:
        return []

    primary_intent = intent_meta.get("primary_intent")
    period_pref = intent_meta.get("period_preference", {})
    if not period_pref.get("prefer_full_year"):
        return []

    metric_phrases = {
        "revenue": ["revenue", "sales", "total income", "income from operations"],
        "profitability": ["ebitda", "pat", "net profit", "profit after tax", "pbt", "margin"],
        "debt": ["debt", "borrowings", "balance sheet", "liabilities"],
        "cash_flow": ["cash flow", "cash flows from operations", "free cash flow", "cfo", "fcf"],
        "capex": ["capex", "capital expenditure", "fixed assets", "capital work in progress"],
        "valuation": ["valuation", "target price", "ev/ebitda", "pe", "p/e", "enterprise value"],
    }.get(primary_intent, ["revenue", "ebitda", "pat", "debt", "cash flow"])

    params: List[Any] = [dataset_filter, company_names]

    metric_clause = []
    for phrase in metric_phrases:
        metric_clause.append("content ILIKE %s")
        params.append(f"%{phrase}%")

    requested_fy = period_pref.get("requested_fy")
    fy_clause = ""
    if requested_fy:
        fy_patterns = [
            f"%FY{requested_fy}%", f"%FY {requested_fy}%", f"%FY-{requested_fy}%",
            f"%FY20{requested_fy}%", f"%FY 20{requested_fy}%", f"%FY-20{requested_fy}%",
            f"%Q4-FY{requested_fy}%", f"%Q4/FY{requested_fy}%", f"%Q4 FY{requested_fy}%",
            f"%Q4-FY20{requested_fy}%", f"%Q4/FY20{requested_fy}%", f"%Q4 FY20{requested_fy}%",
        ]
        fy_sub = []
        for pattern in fy_patterns:
            fy_sub.append("content ILIKE %s")
            params.append(pattern)
        fy_clause = " AND (" + " OR ".join(fy_sub) + ")"

    params.append(limit)

    sql = f"""
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            NULL::float AS distance,
            'full_year_financial_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND company_name = ANY(%s)
          AND ({' OR '.join(metric_clause)})
          AND (
                content ILIKE '%%income statement%%'
             OR content ILIKE '%%balance sheet%%'
             OR content ILIKE '%%cash flow%%'
             OR content ILIKE '%%particulars FY25 FY26%%'
             OR content ILIKE '%%FY25 FY26 FY27E%%'
             OR content ILIKE '%%Q4-FY26/FY26%%'
             OR content ILIKE '%%Q4 FY26%%'
             OR content ILIKE '%%FY26%%'
             OR content ILIKE '%%full year%%'
             OR content ILIKE '%%annual report%%'
          )
          {fy_clause}
        ORDER BY
            CASE
                WHEN content ILIKE '%%Q4-FY26/FY26%%' THEN 1
                WHEN content ILIKE '%%Q4-FY26%%' THEN 2
                WHEN content ILIKE '%%income statement%%' THEN 3
                WHEN content ILIKE '%%particulars FY25 FY26%%' THEN 4
                WHEN content ILIKE '%%FY25 FY26 FY27E%%' THEN 5
                WHEN content ILIKE '%%FY26%%' THEN 6
                WHEN content ILIKE '%%annual report%%' THEN 7
                ELSE 20
            END ASC,
            CASE WHEN dataset = 'master_rag' THEN 1 ELSE 2 END ASC,
            id DESC
        LIMIT %s;
    """

    cur.execute(sql, params)
    return cur.fetchall()


def exact_metric_company_search(cur, dataset_filter: List[str], company_names: Optional[List[str]], intent_meta: Dict[str, Any], limit: int = KEYWORD_LIMIT) -> List[Dict[str, Any]]:
    if not company_names:
        return []
    phrases = intent_meta.get("exact_phrases", [])
    if not phrases:
        return []

    phrase_clauses = []
    params: List[Any] = [dataset_filter, company_names]
    for phrase in phrases:
        phrase_clauses.append("content ILIKE %s")
        params.append(f"%{phrase}%")
    phrase_sql = "(" + " OR ".join(phrase_clauses) + ")"
    params.append(limit)

    sql = f"""
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            NULL::float AS distance,
            'exact_metric_company_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND company_name = ANY(%s)
          AND {phrase_sql}
        ORDER BY
            CASE
                WHEN content ILIKE '%%31st March 2026%%' OR content ILIKE '%%31 st MARCH, 2026%%' OR content ILIKE '%%March 2026%%' OR content ILIKE '%%Mar-26%%' OR content ILIKE '%%Mar''26%%' OR content ILIKE '%%Q4FY26%%' OR content ILIKE '%%Q4-FY26%%' OR content ILIKE '%%Q4/FY26%%' THEN 1
                WHEN content ILIKE '%%Dec-25%%' OR content ILIKE '%%Dec''25%%' OR content ILIKE '%%December 2025%%' OR content ILIKE '%%Q3FY26%%' OR content ILIKE '%%Q3-FY26%%' OR content ILIKE '%%Q3/FY26%%' THEN 2
                WHEN content ILIKE '%%Sep-25%%' OR content ILIKE '%%Sep''25%%' OR content ILIKE '%%September 2025%%' OR content ILIKE '%%Q2FY26%%' OR content ILIKE '%%Q2-FY26%%' OR content ILIKE '%%Q2/FY26%%' THEN 3
                WHEN content ILIKE '%%Jun-25%%' OR content ILIKE '%%Jun''25%%' OR content ILIKE '%%June 2025%%' OR content ILIKE '%%Q1FY26%%' OR content ILIKE '%%Q1-FY26%%' OR content ILIKE '%%Q1/FY26%%' THEN 4
                WHEN content ILIKE '%%FY26%%' OR content ILIKE '%%FY 26%%' OR content ILIKE '%%FY-26%%' THEN 5
                WHEN content ILIKE '%%FY25%%' OR content ILIKE '%%FY 25%%' OR content ILIKE '%%FY-25%%' OR content ILIKE '%%March 2025%%' OR content ILIKE '%%Mar-25%%' OR content ILIKE '%%Mar''25%%' THEN 6
                WHEN content ILIKE '%%FY24%%' OR content ILIKE '%%FY 24%%' OR content ILIKE '%%FY-24%%' THEN 20
                WHEN content ILIKE '%%FY23%%' OR content ILIKE '%%FY 23%%' OR content ILIKE '%%FY-23%%' THEN 30
                ELSE 10
            END ASC,
            CASE
                WHEN content ILIKE '%%shareholding pattern%%' THEN 1
                WHEN content ILIKE '%%share holding pattern%%' THEN 2
                WHEN content ILIKE '%%capital market data%%' THEN 3
                WHEN content ILIKE '%%promoter%%' AND (content ILIKE '%%public%%' OR content ILIKE '%%dii%%' OR content ILIKE '%%diis%%') THEN 4
                WHEN content ILIKE '%%business strategies%%' THEN 5
                WHEN content ILIKE '%%growth drivers%%' THEN 6
                WHEN content ILIKE '%%operational highlights%%' THEN 7
                WHEN content ILIKE '%%increasing penetration%%' THEN 4
                WHEN content ILIKE '%%technology and digitization%%' THEN 5
                WHEN content ILIKE '%%technology & digitization%%' THEN 6
                WHEN content ILIKE '%%new markets%%' THEN 7
                WHEN content ILIKE '%%brand recall%%' THEN 8
                WHEN content ILIKE '%%income statement%%' THEN 9
                WHEN content ILIKE '%%Q4-FY26/FY26%%' THEN 10
                WHEN content ILIKE '%%order book as on%%' THEN 11
                WHEN content ILIKE '%%consolidated order book%%' THEN 12
                WHEN content ILIKE '%%order book across business verticals%%' THEN 13
                WHEN content ILIKE '%%healthy order book%%' THEN 14
                WHEN content ILIKE '%%consolidated revenue%%' THEN 15
                WHEN content ILIKE '%%revenue across business verticals%%' THEN 16
                WHEN content ILIKE '%%order book position%%' THEN 17
                WHEN content ILIKE '%%order book stood%%' THEN 18
                WHEN content ILIKE '%%order book stands%%' THEN 19
                WHEN content ILIKE '%%order book of%%' THEN 20
                WHEN content ILIKE '%%order book%%' THEN 21
                WHEN content ILIKE '%%revenue%%' THEN 22
                WHEN content ILIKE '%%ebitda%%' THEN 23
                WHEN content ILIKE '%%pat%%' THEN 24
                WHEN content ILIKE '%%net profit%%' THEN 25
                WHEN content ILIKE '%%net debt%%' THEN 26
                WHEN content ILIKE '%%capex%%' THEN 27
                ELSE 40
            END ASC,
            CASE WHEN dataset = 'master_rag' THEN 1 ELSE 2 END ASC,
            id DESC
        LIMIT %s;
    """
    cur.execute(sql, params)
    return cur.fetchall()


def keyword_company_search(cur, dataset_filter: List[str], company_names: Optional[List[str]], intent_meta: Dict[str, Any], limit: int = KEYWORD_LIMIT) -> List[Dict[str, Any]]:
    if not company_names:
        return []

    phrases = list(dict.fromkeys(intent_meta.get("exact_phrases", []) + intent_meta.get("soft_phrases", [])))
    if not phrases:
        phrases = ["revenue", "sales", "ebitda", "pat", "profit", "debt", "capex", "business strategies", "growth drivers"]

    keyword_clauses = []
    params: List[Any] = [dataset_filter, company_names]
    for phrase in phrases:
        keyword_clauses.append("content ILIKE %s")
        params.append(f"%{phrase}%")
    keyword_sql = " OR ".join(keyword_clauses)
    params.append(limit)

    sql = f"""
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            NULL::float AS distance,
            'keyword_company_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND company_name = ANY(%s)
          AND ({keyword_sql})
        ORDER BY CASE WHEN dataset = 'master_rag' THEN 1 ELSE 2 END ASC, id DESC
        LIMIT %s;
    """
    cur.execute(sql, params)
    return cur.fetchall()


def company_vector_search(cur, question_vector: List[float], dataset_filter: List[str], company_names: Optional[List[str]], limit: int = COMPANY_VECTOR_LIMIT) -> List[Dict[str, Any]]:
    if not company_names or limit <= 0:
        return []

    sql = """
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            embedding <=> %s::vector AS distance,
            'company_vector_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND embedding IS NOT NULL
          AND company_name = ANY(%s)
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    params = [question_vector, dataset_filter, company_names, question_vector, limit]
    cur.execute(sql, params)
    return cur.fetchall()


def global_vector_search(cur, question_vector: List[float], dataset_filter: List[str], limit: int = GLOBAL_VECTOR_LIMIT) -> List[Dict[str, Any]]:
    if limit <= 0:
        return []

    sql = """
        SELECT
            id,
            company_name,
            published_date,
            dataset,
            content,
            embedding <=> %s::vector AS distance,
            'global_vector_search' AS retrieval_method
        FROM corporate_announcements
        WHERE dataset = ANY(%s)
          AND embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    params = [question_vector, dataset_filter, question_vector, limit]
    cur.execute(sql, params)
    return cur.fetchall()


def retrieve_chunks(question: str, dataset: str, company_hint: Optional[str] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    dataset_filter = map_dataset(dataset)

    forced_company, forced_score, company_source = resolve_company_hint(company_hint)

    # Strong guard: if frontend provided company_name but it could not be safely
    # resolved to a DB company, do not fall back to another company from the question.
    if company_hint and not forced_company:
        intent_meta = detect_query_intent(question)
        period_pref = detect_period_preference(question, intent_meta["primary_intent"])
        intent_meta["period_preference"] = period_pref
        trend_requested = is_trend_requested(question)
        intent_meta["trend_requested"] = trend_requested

        meta = {
            "dataset_received": dataset,
            "dataset_filter_used": dataset_filter,
            "detected_company": None,
            "company_match_score": 0.0,
            "company_source": company_source,
            "frontend_company_hint": company_hint,
            "company_guard_blocked_fallback": True,
            "primary_intent": intent_meta["primary_intent"],
            "matched_intents": intent_meta["matched_intents"],
            "period_preference": period_pref,
            "trend_requested": trend_requested,
            "exact_phrases_used": intent_meta["exact_phrases"],
            "soft_phrases_used": intent_meta["soft_phrases"],
            "full_year_chunks": 0,
            "exact_chunks": 0,
            "keyword_chunks": 0,
            "company_vector_chunks": 0,
            "global_vector_chunks": 0,
            "final_chunks": 0,
        }
        return [], meta

    if forced_company:
        company_name, company_score = forced_company, forced_score
    else:
        company_name, company_score = find_best_company_match(question)
        company_source = "question_text"

    company_aliases = resolve_company_aliases(company_name, company_hint)

    intent_meta = detect_query_intent(question)
    period_pref = detect_period_preference(question, intent_meta["primary_intent"])
    intent_meta["period_preference"] = period_pref
    trend_requested = is_trend_requested(question)
    intent_meta["trend_requested"] = trend_requested

    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            full_year_chunks = full_year_financial_search(
                cur=cur,
                dataset_filter=dataset_filter,
                company_names=company_aliases,
                intent_meta=intent_meta,
                limit=12,
            )

            exact_limit = KEYWORD_LIMIT
            if intent_meta.get("primary_intent") == "shareholding":
                # Shareholding charts may have multiple historical rows; fetch more and rank by latest actual date.
                exact_limit = max(KEYWORD_LIMIT, 50)
            elif period_pref.get("explicit_fy") or period_pref.get("prefer_full_year"):
                exact_limit = max(KEYWORD_LIMIT, 30)

            exact_chunks = exact_metric_company_search(
                cur=cur,
                dataset_filter=dataset_filter,
                company_names=company_aliases,
                intent_meta=intent_meta,
                limit=exact_limit,
            )

            # Skip expensive retrieval if exact/full-year retrieval is strong.
            if len(full_year_chunks) + len(exact_chunks) >= 5:
                keyword_chunks = []
                company_vector_chunks = []
                global_vector_chunks = []
            else:
                keyword_chunks = keyword_company_search(
                    cur=cur,
                    dataset_filter=dataset_filter,
                    company_names=company_aliases,
                    intent_meta=intent_meta,
                    limit=KEYWORD_LIMIT,
                )

                question_vector = embedding_model.encode(
                    question,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                ).tolist()

                try:
                    cur.execute(f"SET ivfflat.probes = {int(IVFFLAT_PROBES)};")
                except Exception as e:
                    print(f"Could not set ivfflat.probes: {str(e)}")

                company_vector_chunks = company_vector_search(
                    cur=cur,
                    question_vector=question_vector,
                    dataset_filter=dataset_filter,
                    company_names=company_aliases,
                    limit=COMPANY_VECTOR_LIMIT,
                )

                if company_name:
                    global_vector_chunks = []
                else:
                    global_vector_chunks = global_vector_search(
                        cur=cur,
                        question_vector=question_vector,
                        dataset_filter=dataset_filter,
                        limit=GLOBAL_VECTOR_LIMIT,
                    )

        combined = full_year_chunks + exact_chunks + keyword_chunks + company_vector_chunks + global_vector_chunks
        ranked = sort_and_dedupe_chunks(chunks=combined, intent_meta=intent_meta, detected_company=company_name)
        final_chunks = ranked[:FINAL_CHUNK_LIMIT]

        meta = {
            "dataset_received": dataset,
            "dataset_filter_used": dataset_filter,
            "detected_company": company_name,
            "company_match_score": round(company_score, 3),
            "company_source": company_source,
            "frontend_company_hint": company_hint,
            "company_aliases_used": company_aliases,
            "primary_intent": intent_meta["primary_intent"],
            "matched_intents": intent_meta["matched_intents"],
            "period_preference": period_pref,
            "trend_requested": trend_requested,
            "exact_phrases_used": intent_meta["exact_phrases"],
            "soft_phrases_used": intent_meta["soft_phrases"],
            "full_year_chunks": len(full_year_chunks),
            "exact_chunks": len(exact_chunks),
            "keyword_chunks": len(keyword_chunks),
            "company_vector_chunks": len(company_vector_chunks),
            "global_vector_chunks": len(global_vector_chunks),
            "final_chunks": len(final_chunks),
        }

        return final_chunks, meta

    finally:
        release_db_conn(conn)
