import re
from typing import List, Dict, Any, Optional

from psycopg2.extras import RealDictCursor

from valai_backend.database import get_db_conn, release_db_conn
from valai_backend.services.text_utils import normalize_text


def _to_int(value: str) -> Optional[int]:
    try:
        return int(str(value).replace(",", "").strip())
    except Exception:
        return None


def _mn_to_cr(value_mn: int) -> float:
    return round(value_mn / 10.0, 1)


def _fmt_mn(value_mn: int) -> str:
    return f"INR {value_mn:,} Mn"


def _fmt_cr(value_mn: int) -> str:
    return f"INR {_mn_to_cr(value_mn):,.1f} Cr"


def is_revenue_question(question: str) -> bool:
    q = normalize_text(question or "")

    revenue_terms = [
        "revenue",
        "sales",
        "income",
        "operational revenue",
        "revenue from operations",
        "topline",
        "top line",
    ]

    return any(t in q for t in revenue_terms)


def user_explicitly_asked_standalone(question: str) -> bool:
    q = normalize_text(question or "")
    return "standalone" in q or "stand alone" in q


def user_explicitly_asked_consolidated(question: str) -> bool:
    q = normalize_text(question or "")
    return "consolidated" in q or "consol" in q


def wants_quarterly(question: str) -> bool:
    q = normalize_text(question or "")
    return any(t in q for t in ["q4", "quarter", "quarterly", "q3", "q2", "q1"])


def extract_financial_revenue_from_text(text: str, question: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    flat = re.sub(r"\s+", " ", str(text))

    result: Dict[str, Any] = {}

    # Annual FY consolidated card:
    # FY26 FINANCIAL PERFORMANCE - CONSOLIDATED ... REVENUE FROM OPERATIONS INR 1,38,140 Mn
    m = re.search(
        r"FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*CONSOLIDATED.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        value = _to_int(m.group(1))
        if value:
            result["fy26_consolidated_revenue_mn"] = value

    # Annual FY standalone card.
    m = re.search(
        r"FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*STANDALONE.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        value = _to_int(m.group(1))
        if value:
            result["fy26_standalone_revenue_mn"] = value

    # Annual consolidated table:
    # Annual Consolidated Financial Performance ... Operational Revenue 1,38,140 1,28,463
    m = re.search(
        r"Annual\s+Consolidated\s+Financial\s+Performance.*?"
        r"Operational\s+Revenue\s+([0-9,]+)\s+([0-9,]+)",
        flat,
        flags=re.I,
    )
    if m:
        fy26 = _to_int(m.group(1))
        fy25 = _to_int(m.group(2))
        if fy26:
            result["fy26_consolidated_revenue_mn"] = fy26
        if fy25:
            result["fy25_consolidated_revenue_mn"] = fy25

    # Quarterly consolidated card.
    m = re.search(
        r"Q4\s*[-–]?\s*FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*CONSOLIDATED.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        value = _to_int(m.group(1))
        if value:
            result["q4fy26_consolidated_revenue_mn"] = value

    # Quarterly standalone card.
    m = re.search(
        r"Q4\s*[-–]?\s*FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*STANDALONE.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        value = _to_int(m.group(1))
        if value:
            result["q4fy26_standalone_revenue_mn"] = value

    if not result:
        return None

    return result


def fetch_financial_revenue_texts(retrieval_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    company_names = []

    for c in (retrieval_meta or {}).get("company_aliases_used") or []:
        if c and c not in company_names:
            company_names.append(c)

    detected = (retrieval_meta or {}).get("detected_company")
    if detected and detected not in company_names:
        company_names.append(detected)

    frontend = (retrieval_meta or {}).get("frontend_company_hint")
    if frontend and frontend not in company_names:
        company_names.append(frontend)

    if not company_names:
        return []

    dataset_filter = (retrieval_meta or {}).get("dataset_filter_used") or ["master_rag", "corporate_announcements"]

    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            company_clause = " OR ".join(["company_name ILIKE %s" for _ in company_names])
            params = [dataset_filter] + [f"%{c}%" for c in company_names]

            sql = f"""
                SELECT id, company_name, dataset, content
                FROM corporate_announcements
                WHERE dataset = ANY(%s)
                  AND ({company_clause})
                  AND (
                        content ILIKE '%%FY26 FINANCIAL PERFORMANCE%%'
                     OR content ILIKE '%%Annual Consolidated Financial Performance%%'
                     OR content ILIKE '%%Quarterly Consolidated Financial Performance%%'
                     OR content ILIKE '%%CONSOLIDATED INCOME%%'
                     OR content ILIKE '%%REVENUE FROM OPERATIONS%%'
                     OR content ILIKE '%%Operational Revenue%%'
                  )
                ORDER BY
                    CASE
                        WHEN content ILIKE '%%FY26 FINANCIAL PERFORMANCE%%' AND content ILIKE '%%CONSOLIDATED%%' THEN 0
                        WHEN content ILIKE '%%Annual Consolidated Financial Performance%%' THEN 1
                        WHEN content ILIKE '%%CONSOLIDATED INCOME%%' THEN 2
                        ELSE 9
                    END,
                    id DESC
                LIMIT 150
            """

            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"Financial revenue lookup failed: {str(e)}")
        return []
    finally:
        if conn:
            release_db_conn(conn)


def try_fast_consolidated_revenue_answer(question: str, retrieval_meta: Dict[str, Any]) -> Optional[str]:
    if not is_revenue_question(question):
        return None

    # If user asks standalone explicitly, do not override.
    if user_explicitly_asked_standalone(question):
        return None

    rows = fetch_financial_revenue_texts(retrieval_meta)

    best = None
    source_company = (retrieval_meta or {}).get("detected_company") or "The company"

    for row in rows:
        parsed = extract_financial_revenue_from_text(row.get("content") or "", question)
        if parsed:
            best = parsed
            source_company = row.get("company_name") or source_company
            break

    if not best:
        return None

    if wants_quarterly(question) and best.get("q4fy26_consolidated_revenue_mn"):
        cons = best["q4fy26_consolidated_revenue_mn"]
        stand = best.get("q4fy26_standalone_revenue_mn")
        period = "Q4-FY26"
    else:
        cons = best.get("fy26_consolidated_revenue_mn")
        stand = best.get("fy26_standalone_revenue_mn")
        period = "FY26"

    if not cons:
        return None

    table_lines = [
        "| Basis | Period | Revenue | Revenue in Cr |",
        "|---|---:|---:|---:|",
        f"| Consolidated | {period} | {_fmt_mn(cons)} | {_fmt_cr(cons)} |",
    ]

    if stand:
        table_lines.append(f"| Standalone | {period} | {_fmt_mn(stand)} | {_fmt_cr(stand)} |")

    table = "\n".join(table_lines)

    extra = ""
    if best.get("fy25_consolidated_revenue_mn") and period == "FY26":
        fy25 = best["fy25_consolidated_revenue_mn"]
        growth = ((cons / fy25) - 1) * 100 if fy25 else None
        if growth is not None:
            extra = f"\n\n**YoY growth**\nFY26 consolidated revenue grew {growth:.1f}% YoY from {_fmt_mn(fy25)} in FY25."

    return f"""**Quick view**
{source_company}'s {period} consolidated revenue was {_fmt_mn(cons)} ({_fmt_cr(cons)}).

**Revenue**

{table}{extra}

**Basis note**
I have shown consolidated revenue first because it is generally the more important company-level number. Standalone should be used only when specifically requested."""
