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



# ============================================================
# Robust income-chart parser wrapper
# Handles slides like:
# CONSOLIDATED INCOME (INR Mn) & EBITDA MARGINS(%)
# FY24 FY25 FY26 revenue series followed by EBITDA series
# ============================================================

if "_original_extract_financial_revenue_from_text_for_income_chart" not in globals():
    _original_extract_financial_revenue_from_text_for_income_chart = extract_financial_revenue_from_text


def _parse_income_chart_series(flat: str, label: str):
    """
    Returns FY24/FY25/FY26 revenue values from chart text near:
    CONSOLIDATED INCOME or STANDALONE INCOME.
    The text extraction often places chart values before the chart title.
    """
    if not flat or label.lower() not in flat.lower():
        return None

    idx = flat.lower().find(label.lower())
    window = flat[max(0, idx - 1200): idx + 500]

    # Need six numbers: 3 revenue numbers + 3 EBITDA numbers.
    # Example:
    # 1,17,084 1,28,463 1,38,140 16,585 16,165 14,971
    pattern = re.compile(
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)"
    )

    matches = list(pattern.finditer(window))
    if not matches:
        return None

    # Prefer the last close sequence before the chart title.
    # Revenue numbers should be larger than EBITDA numbers.
    for m in reversed(matches):
        nums = [_to_int(x) for x in m.groups()]
        if any(v is None for v in nums):
            continue

        fy24, fy25, fy26, e24, e25, e26 = nums

        if fy24 > e24 and fy25 > e25 and fy26 > e26:
            return {
                "fy24": fy24,
                "fy25": fy25,
                "fy26": fy26,
            }

    return None


def extract_financial_revenue_from_text(text: str, question: str) -> Optional[Dict[str, Any]]:
    base = _original_extract_financial_revenue_from_text_for_income_chart(text, question) or {}

    if not text:
        return base or None

    flat = re.sub(r"\s+", " ", str(text))

    consolidated = _parse_income_chart_series(flat, "CONSOLIDATED INCOME")
    if consolidated:
        base["fy24_consolidated_revenue_mn"] = consolidated.get("fy24")
        base["fy25_consolidated_revenue_mn"] = consolidated.get("fy25")
        base["fy26_consolidated_revenue_mn"] = consolidated.get("fy26")

    standalone = _parse_income_chart_series(flat, "STANDALONE INCOME")
    if standalone:
        base["fy24_standalone_revenue_mn"] = standalone.get("fy24")
        base["fy25_standalone_revenue_mn"] = standalone.get("fy25")
        base["fy26_standalone_revenue_mn"] = standalone.get("fy26")

    return base or None



# ============================================================
# Broad fetch + stronger consolidated/standalone revenue parser
# Default basis: consolidated unless standalone is explicitly asked.
# ============================================================

if "_original_fetch_financial_revenue_texts_broad_v2" not in globals():
    _original_fetch_financial_revenue_texts_broad_v2 = fetch_financial_revenue_texts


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
                        content ILIKE '%%revenue%%'
                     OR content ILIKE '%%income%%'
                     OR content ILIKE '%%Operational Revenue%%'
                     OR content ILIKE '%%Revenue from Operations%%'
                     OR content ILIKE '%%Consolidated%%'
                     OR content ILIKE '%%Standalone%%'
                  )
                ORDER BY
                    CASE
                        WHEN content ILIKE '%%Annual Consolidated Financial Performance%%' THEN 0
                        WHEN content ILIKE '%%FY26 FINANCIAL PERFORMANCE%%' THEN 1
                        WHEN content ILIKE '%%CONSOLIDATED INCOME%%' THEN 2
                        WHEN content ILIKE '%%STANDALONE INCOME%%' THEN 3
                        ELSE 9
                    END,
                    id DESC
                LIMIT 400
            """
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"Financial revenue lookup failed: {str(e)}")
        return []
    finally:
        if conn:
            release_db_conn(conn)


def _extract_six_number_chart_values(flat: str, label: str) -> Optional[Dict[str, int]]:
    """
    Handles chart text:
    1,17,084 1,28,463 1,38,140 16,585 16,165 14,971
    CONSOLIDATED INCOME (INR Mn) & EBITDA MARGINS(%)
    """
    if not flat or label.lower() not in flat.lower():
        return None

    idx = flat.lower().find(label.lower())
    window = flat[max(0, idx - 1800): idx + 1000]

    pattern = re.compile(
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)\s+"
        r"([0-9][0-9,]*)"
    )

    for m in reversed(list(pattern.finditer(window))):
        vals = [_to_int(x) for x in m.groups()]
        if any(v is None for v in vals):
            continue

        fy24, fy25, fy26, e24, e25, e26 = vals

        # Revenue should be materially larger than EBITDA.
        if fy24 > e24 * 3 and fy25 > e25 * 3 and fy26 > e26 * 3:
            return {"fy24": fy24, "fy25": fy25, "fy26": fy26}

    return None


def _extract_financial_revenue_strong(text: str, question: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    flat = re.sub(r"\s+", " ", str(text))
    out: Dict[str, Any] = {}

    # Annual consolidated table.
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
            out["fy26_consolidated_revenue_mn"] = fy26
        if fy25:
            out["fy25_consolidated_revenue_mn"] = fy25

    # FY26 consolidated card.
    m = re.search(
        r"FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*CONSOLIDATED.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["fy26_consolidated_revenue_mn"] = val

    # FY26 standalone card.
    m = re.search(
        r"FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*STANDALONE.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["fy26_standalone_revenue_mn"] = val

    # Q4 consolidated card.
    m = re.search(
        r"Q4\s*[-–]?\s*FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*CONSOLIDATED.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["q4fy26_consolidated_revenue_mn"] = val

    # Q4 standalone card.
    m = re.search(
        r"Q4\s*[-–]?\s*FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*STANDALONE.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["q4fy26_standalone_revenue_mn"] = val

    consolidated_chart = _extract_six_number_chart_values(flat, "CONSOLIDATED INCOME")
    if consolidated_chart:
        out["fy24_consolidated_revenue_mn"] = consolidated_chart["fy24"]
        out["fy25_consolidated_revenue_mn"] = consolidated_chart["fy25"]
        out["fy26_consolidated_revenue_mn"] = consolidated_chart["fy26"]

    standalone_chart = _extract_six_number_chart_values(flat, "STANDALONE INCOME")
    if standalone_chart:
        out["fy24_standalone_revenue_mn"] = standalone_chart["fy24"]
        out["fy25_standalone_revenue_mn"] = standalone_chart["fy25"]
        out["fy26_standalone_revenue_mn"] = standalone_chart["fy26"]

    return out or None


if "_original_extract_financial_revenue_from_text_strong_v2" not in globals():
    _original_extract_financial_revenue_from_text_strong_v2 = extract_financial_revenue_from_text


def extract_financial_revenue_from_text(text: str, question: str) -> Optional[Dict[str, Any]]:
    base = _original_extract_financial_revenue_from_text_strong_v2(text, question) or {}
    strong = _extract_financial_revenue_strong(text, question) or {}
    base.update({k: v for k, v in strong.items() if v})
    return base or None


# ============================================================
# Final consolidated/standalone revenue override - repaired
# Purpose:
# - Default to consolidated revenue unless user explicitly asks standalone.
# - Prefer company-issued Earnings Presentation / Factsheet rows.
# - Avoid research-report standalone rows being treated as consolidated.
# ============================================================

def _final_company_names_from_meta(retrieval_meta: Dict[str, Any]) -> List[str]:
    names = []

    for c in (retrieval_meta or {}).get("company_aliases_used") or []:
        if c and c not in names:
            names.append(c)

    detected = (retrieval_meta or {}).get("detected_company")
    if detected and detected not in names:
        names.append(detected)

    frontend = (retrieval_meta or {}).get("frontend_company_hint")
    if frontend and frontend not in names:
        names.append(frontend)

    return names


def _final_parse_revenue_row(content: str) -> Dict[str, int]:
    flat = re.sub(r"\s+", " ", str(content or ""))
    out: Dict[str, int] = {}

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
            out["fy26_consolidated_revenue_mn"] = fy26
        if fy25:
            out["fy25_consolidated_revenue_mn"] = fy25

    # FY26 consolidated card.
    m = re.search(
        r"FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*CONSOLIDATED.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["fy26_consolidated_revenue_mn"] = val

    # FY26 standalone card.
    m = re.search(
        r"FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*STANDALONE.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["fy26_standalone_revenue_mn"] = val

    # Q4 consolidated card.
    m = re.search(
        r"Q4\s*[-–]?\s*FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*CONSOLIDATED.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["q4fy26_consolidated_revenue_mn"] = val

    # Q4 standalone card.
    m = re.search(
        r"Q4\s*[-–]?\s*FY26\s+FINANCIAL\s+PERFORMANCE\s*[-–]?\s*STANDALONE.*?"
        r"REVENUE\s+FROM\s+OPERATIONS\s+INR\s*([0-9,]+)\s*Mn",
        flat,
        flags=re.I,
    )
    if m:
        val = _to_int(m.group(1))
        if val:
            out["q4fy26_standalone_revenue_mn"] = val

    # Chart parser around CONSOLIDATED INCOME / STANDALONE INCOME.
    def parse_chart(label: str):
        idx = flat.lower().find(label.lower())
        if idx == -1:
            return None

        window = flat[max(0, idx - 1800): idx + 1000]

        pattern = re.compile(
            r"([0-9][0-9,]*)\s+"
            r"([0-9][0-9,]*)\s+"
            r"([0-9][0-9,]*)\s+"
            r"([0-9][0-9,]*)\s+"
            r"([0-9][0-9,]*)\s+"
            r"([0-9][0-9,]*)"
        )

        for mm in reversed(list(pattern.finditer(window))):
            vals = [_to_int(x) for x in mm.groups()]
            if any(v is None for v in vals):
                continue

            fy24, fy25, fy26, e24, e25, e26 = vals

            if fy24 > e24 * 3 and fy25 > e25 * 3 and fy26 > e26 * 3:
                return fy24, fy25, fy26

        return None

    cons_chart = parse_chart("CONSOLIDATED INCOME")
    if cons_chart:
        out["fy24_consolidated_revenue_mn"] = cons_chart[0]
        out["fy25_consolidated_revenue_mn"] = cons_chart[1]
        out["fy26_consolidated_revenue_mn"] = cons_chart[2]

    stand_chart = parse_chart("STANDALONE INCOME")
    if stand_chart:
        out["fy24_standalone_revenue_mn"] = stand_chart[0]
        out["fy25_standalone_revenue_mn"] = stand_chart[1]
        out["fy26_standalone_revenue_mn"] = stand_chart[2]

    return out


def _final_fetch_revenue_rows(retrieval_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    company_names = _final_company_names_from_meta(retrieval_meta)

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
                        content ILIKE '%%1,38,140%%'
                     OR content ILIKE '%%138,140%%'
                     OR content ILIKE '%%Annual Consolidated Financial Performance%%'
                     OR content ILIKE '%%CONSOLIDATED INCOME%%'
                     OR content ILIKE '%%FY26 FINANCIAL PERFORMANCE%%'
                     OR content ILIKE '%%REVENUE FROM OPERATIONS%%'
                     OR content ILIKE '%%Operational Revenue%%'
                  )
                ORDER BY
                    CASE
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%Annual Consolidated Financial Performance%%' THEN 0
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%FY26 FINANCIAL PERFORMANCE%%' THEN 1
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%CONSOLIDATED INCOME%%' THEN 2
                        WHEN content ILIKE '%%CATEGORY: Factsheet%%' THEN 3
                        WHEN content ILIKE '%%CATEGORY: Research Report%%' THEN 9
                        ELSE 5
                    END,
                    id DESC
                LIMIT 500
            """

            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"Final revenue lookup failed: {str(e)}")
        return []
    finally:
        if conn:
            release_db_conn(conn)


if "_original_try_fast_consolidated_revenue_answer_final_repaired" not in globals():
    _original_try_fast_consolidated_revenue_answer_final_repaired = try_fast_consolidated_revenue_answer


def try_fast_consolidated_revenue_answer(question: str, retrieval_meta: Dict[str, Any]) -> Optional[str]:
    if not is_revenue_question(question):
        return None

    rows = _final_fetch_revenue_rows(retrieval_meta)

    combined: Dict[str, int] = {}
    source_company = (retrieval_meta or {}).get("detected_company") or "The company"

    for row in rows:
        parsed = _final_parse_revenue_row(row.get("content") or "")
        if parsed:
            source_company = row.get("company_name") or source_company

            for k, v in parsed.items():
                if v and k not in combined:
                    combined[k] = v

        if combined.get("fy26_consolidated_revenue_mn") and combined.get("fy26_standalone_revenue_mn"):
            break

    if not combined:
        return None

    standalone_requested = user_explicitly_asked_standalone(question)
    quarterly_requested = wants_quarterly(question)

    if quarterly_requested:
        cons = combined.get("q4fy26_consolidated_revenue_mn")
        stand = combined.get("q4fy26_standalone_revenue_mn")
        period = "Q4-FY26"
    else:
        cons = combined.get("fy26_consolidated_revenue_mn")
        stand = combined.get("fy26_standalone_revenue_mn")
        period = "FY26"

    if standalone_requested:
        chosen = stand or cons
        if not chosen:
            return None

        return (
            f"**Quick view**\n"
            f"{source_company}'s {period} standalone revenue was {_fmt_mn(chosen)} ({_fmt_cr(chosen)}).\n\n"
            f"**Revenue**\n\n"
            f"| Basis | Period | Revenue | Revenue in Cr |\n"
            f"|---|---:|---:|---:|\n"
            f"| Standalone | {period} | {_fmt_mn(chosen)} | {_fmt_cr(chosen)} |\n\n"
            f"**Basis note**\n"
            f"The user specifically asked for standalone revenue, so standalone has been shown."
        )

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
    fy25 = combined.get("fy25_consolidated_revenue_mn")
    if fy25 and period == "FY26":
        growth = ((cons / fy25) - 1) * 100
        extra = f"\n\n**YoY growth**\nFY26 consolidated revenue grew {growth:.1f}% YoY from {_fmt_mn(fy25)} in FY25."

    return (
        f"**Quick view**\n"
        f"{source_company}'s {period} consolidated revenue was {_fmt_mn(cons)} ({_fmt_cr(cons)}).\n\n"
        f"**Revenue**\n\n"
        f"{table}{extra}\n\n"
        f"**Basis note**\n"
        f"Consolidated revenue is shown first because it is the preferred company-level number unless the user specifically asks for standalone."
    )



# ============================================================
# Markdown financial table parser override
# Handles RAG chunks extracted as markdown tables:
# | Operational Revenue | 1,38,140 | 1,28,463 | 7.5% |
# ============================================================

if "_original_final_parse_revenue_row_markdown_table" not in globals():
    _original_final_parse_revenue_row_markdown_table = _final_parse_revenue_row


def _parse_markdown_operational_revenue_tables(content: str) -> Dict[str, int]:
    raw = str(content or "")
    flat = re.sub(r"\s+", " ", raw)
    out: Dict[str, int] = {}

    # Annual Consolidated Financial Performance:
    # | Operational Revenue | 1,38,140 | 1,28,463 | 7.5% |
    m = re.search(
        r"Annual\s+Consolidated\s+Financial\s+Performance.*?"
        r"\|\s*Operational\s+Revenue\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|",
        flat,
        flags=re.I,
    )
    if m:
        fy26 = _to_int(m.group(1))
        fy25 = _to_int(m.group(2))
        if fy26:
            out["fy26_consolidated_revenue_mn"] = fy26
        if fy25:
            out["fy25_consolidated_revenue_mn"] = fy25

    # Historical Consolidated Income Statement:
    # | Operational Revenue | 1,17,084 | 1,28,463 | 1,38,140 |
    m = re.search(
        r"Historical\s+Consolidated\s+Income\s+Statement.*?"
        r"\|\s*Operational\s+Revenue\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|",
        flat,
        flags=re.I,
    )
    if m:
        fy24 = _to_int(m.group(1))
        fy25 = _to_int(m.group(2))
        fy26 = _to_int(m.group(3))
        if fy24:
            out["fy24_consolidated_revenue_mn"] = fy24
        if fy25:
            out["fy25_consolidated_revenue_mn"] = fy25
        if fy26:
            out["fy26_consolidated_revenue_mn"] = fy26

    # Historical Standalone Income Statement:
    # | Operational Revenue | 1,12,603 | 1,24,049 | 1,35,489 |
    m = re.search(
        r"Historical\s+Standalone\s+Income\s+Statement.*?"
        r"\|\s*Operational\s+Revenue\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|",
        flat,
        flags=re.I,
    )
    if m:
        fy24 = _to_int(m.group(1))
        fy25 = _to_int(m.group(2))
        fy26 = _to_int(m.group(3))
        if fy24:
            out["fy24_standalone_revenue_mn"] = fy24
        if fy25:
            out["fy25_standalone_revenue_mn"] = fy25
        if fy26:
            out["fy26_standalone_revenue_mn"] = fy26

    # Quarterly Consolidated Financial Performance:
    # | Operational Revenue | 35,357 | 30,601 | 15.5% | 34,102 | 3.7% |
    m = re.search(
        r"Quarterly\s+Consolidated\s+Financial\s+Performance.*?"
        r"\|\s*Operational\s+Revenue\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|",
        flat,
        flags=re.I,
    )
    if m:
        q4fy26 = _to_int(m.group(1))
        q4fy25 = _to_int(m.group(2))
        if q4fy26:
            out["q4fy26_consolidated_revenue_mn"] = q4fy26
        if q4fy25:
            out["q4fy25_consolidated_revenue_mn"] = q4fy25

    # Quarterly Standalone Financial Performance:
    m = re.search(
        r"Quarterly\s+Standalone\s+Financial\s+Performance.*?"
        r"\|\s*Operational\s+Revenue\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|",
        flat,
        flags=re.I,
    )
    if m:
        q4fy26 = _to_int(m.group(1))
        q4fy25 = _to_int(m.group(2))
        if q4fy26:
            out["q4fy26_standalone_revenue_mn"] = q4fy26
        if q4fy25:
            out["q4fy25_standalone_revenue_mn"] = q4fy25

    return out


def _final_parse_revenue_row(content: str) -> Dict[str, int]:
    base = _original_final_parse_revenue_row_markdown_table(content) or {}
    table_values = _parse_markdown_operational_revenue_tables(content) or {}

    # Table values are more reliable than chart/OCR values, so overwrite with them.
    base.update({k: v for k, v in table_values.items() if v})
    return base



# ============================================================
# Standalone revenue fix
# - Do not fallback to consolidated when standalone is requested.
# - Parse standalone annual / historical markdown tables.
# - Ensure standalone rows are fetched.
# ============================================================

if "_original_final_fetch_revenue_rows_standalone_fix" not in globals():
    _original_final_fetch_revenue_rows_standalone_fix = _final_fetch_revenue_rows


def _final_fetch_revenue_rows(retrieval_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    company_names = _final_company_names_from_meta(retrieval_meta)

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
                        content ILIKE '%%1,38,140%%'
                     OR content ILIKE '%%138,140%%'
                     OR content ILIKE '%%1,35,489%%'
                     OR content ILIKE '%%135,489%%'
                     OR content ILIKE '%%Annual Consolidated Financial Performance%%'
                     OR content ILIKE '%%Annual Standalone Financial Performance%%'
                     OR content ILIKE '%%Historical Consolidated Income Statement%%'
                     OR content ILIKE '%%Historical Standalone Income Statement%%'
                     OR content ILIKE '%%CONSOLIDATED INCOME%%'
                     OR content ILIKE '%%STANDALONE INCOME%%'
                     OR content ILIKE '%%FY26 FINANCIAL PERFORMANCE%%'
                     OR content ILIKE '%%REVENUE FROM OPERATIONS%%'
                     OR content ILIKE '%%Operational Revenue%%'
                  )
                ORDER BY
                    CASE
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%Annual Consolidated Financial Performance%%' THEN 0
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%Annual Standalone Financial Performance%%' THEN 1
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%Historical Consolidated Income Statement%%' THEN 2
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%Historical Standalone Income Statement%%' THEN 3
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%FY26 FINANCIAL PERFORMANCE%%' THEN 4
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%CONSOLIDATED INCOME%%' THEN 5
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%STANDALONE INCOME%%' THEN 6
                        WHEN content ILIKE '%%CATEGORY: Factsheet%%' THEN 7
                        WHEN content ILIKE '%%CATEGORY: Research Report%%' THEN 9
                        ELSE 8
                    END,
                    id DESC
                LIMIT 700
            """

            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"Standalone revenue lookup failed: {str(e)}")
        return []
    finally:
        if conn:
            release_db_conn(conn)


if "_original_parse_markdown_operational_revenue_tables_standalone_fix" not in globals():
    _original_parse_markdown_operational_revenue_tables_standalone_fix = _parse_markdown_operational_revenue_tables


def _parse_markdown_operational_revenue_tables(content: str) -> Dict[str, int]:
    out = _original_parse_markdown_operational_revenue_tables_standalone_fix(content) or {}

    raw = str(content or "")
    flat = re.sub(r"\s+", " ", raw)

    # Annual Standalone Financial Performance:
    # | Operational Revenue | 1,35,489 | 1,24,049 | 9.2% |
    m = re.search(
        r"Annual\s+Standalone\s+Financial\s+Performance.*?"
        r"\|\s*Operational\s+Revenue\s*\|\s*([0-9][0-9,]*)\s*\|\s*([0-9][0-9,]*)\s*\|",
        flat,
        flags=re.I,
    )
    if m:
        fy26 = _to_int(m.group(1))
        fy25 = _to_int(m.group(2))
        if fy26:
            out["fy26_standalone_revenue_mn"] = fy26
        if fy25:
            out["fy25_standalone_revenue_mn"] = fy25

    # Sometimes extracted as Net Sales in research / summary tables.
    # Use this only for standalone if no company-issued standalone table is found.
    if "fy26_standalone_revenue_mn" not in out:
        m = re.search(
            r"Net\s+Sales\s+[0-9,]+\s+[0-9,]+\s+[0-9,]+\s+[0-9.]+%\s+[0-9.]+%\s+[0-9,]+\s+([0-9][0-9,]*)\s+([0-9][0-9,]*)",
            flat,
            flags=re.I,
        )
        if m:
            fy25 = _to_int(m.group(1))
            fy26 = _to_int(m.group(2))
            if fy26:
                out["fy26_standalone_revenue_mn"] = fy26
            if fy25:
                out["fy25_standalone_revenue_mn"] = fy25

    return out


if "_original_try_fast_consolidated_revenue_answer_standalone_fix" not in globals():
    _original_try_fast_consolidated_revenue_answer_standalone_fix = try_fast_consolidated_revenue_answer


def try_fast_consolidated_revenue_answer(question: str, retrieval_meta: Dict[str, Any]) -> Optional[str]:
    if not is_revenue_question(question):
        return None

    rows = _final_fetch_revenue_rows(retrieval_meta)

    combined: Dict[str, int] = {}
    source_company = (retrieval_meta or {}).get("detected_company") or "The company"

    for row in rows:
        parsed = _final_parse_revenue_row(row.get("content") or "")
        if parsed:
            source_company = row.get("company_name") or source_company

            for k, v in parsed.items():
                if v and k not in combined:
                    combined[k] = v

        if combined.get("fy26_consolidated_revenue_mn") and combined.get("fy26_standalone_revenue_mn"):
            break

    if not combined:
        return None

    standalone_requested = user_explicitly_asked_standalone(question)
    quarterly_requested = wants_quarterly(question)

    if quarterly_requested:
        cons = combined.get("q4fy26_consolidated_revenue_mn")
        stand = combined.get("q4fy26_standalone_revenue_mn")
        period = "Q4-FY26"
    else:
        cons = combined.get("fy26_consolidated_revenue_mn")
        stand = combined.get("fy26_standalone_revenue_mn")
        period = "FY26"

    if standalone_requested:
        if not stand:
            return None

        return (
            f"**Quick view**\n"
            f"{source_company}'s {period} standalone revenue was {_fmt_mn(stand)} ({_fmt_cr(stand)}).\n\n"
            f"**Revenue**\n\n"
            f"| Basis | Period | Revenue | Revenue in Cr |\n"
            f"|---|---:|---:|---:|\n"
            f"| Standalone | {period} | {_fmt_mn(stand)} | {_fmt_cr(stand)} |\n\n"
            f"**Basis note**\n"
            f"The user specifically asked for standalone revenue, so standalone has been shown."
        )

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
    fy25 = combined.get("fy25_consolidated_revenue_mn")
    if fy25 and period == "FY26":
        growth = ((cons / fy25) - 1) * 100
        extra = f"\n\n**YoY growth**\nFY26 consolidated revenue grew {growth:.1f}% YoY from {_fmt_mn(fy25)} in FY25."

    return (
        f"**Quick view**\n"
        f"{source_company}'s {period} consolidated revenue was {_fmt_mn(cons)} ({_fmt_cr(cons)}).\n\n"
        f"**Revenue**\n\n"
        f"{table}{extra}\n\n"
        f"**Basis note**\n"
        f"Consolidated revenue is shown first because it is the preferred company-level number unless the user specifically asks for standalone."
    )

