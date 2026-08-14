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


def _is_ebitda_margin_question(question: str) -> bool:
    q = normalize_text(question or "")
    return "ebitda" in q and ("margin" in q or "margins" in q)


def _wants_q4(question: str) -> bool:
    q = normalize_text(question or "")
    return "q4" in q or "quarter" in q or "quarterly" in q


def _wants_standalone(question: str) -> bool:
    q = normalize_text(question or "")
    return "standalone" in q or "stand alone" in q


def _company_names_from_meta(retrieval_meta: Dict[str, Any]) -> List[str]:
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


def _fetch_margin_rows(retrieval_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    company_names = _company_names_from_meta(retrieval_meta)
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
                        content ILIKE '%%EBITDA MARGINS%%'
                     OR content ILIKE '%%EBITDA Margin%%'
                     OR content ILIKE '%%Annual Consolidated Financial Performance%%'
                     OR content ILIKE '%%Quarterly Consolidated Financial Performance%%'
                     OR content ILIKE '%%FY26 FINANCIAL%%'
                  )
                ORDER BY
                    CASE
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%FY26 FINANCIAL%%'
                             AND content ILIKE '%%EBITDA MARGINS%%' THEN 0
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%'
                             AND content ILIKE '%%Annual Consolidated Financial Performance%%' THEN 1
                        WHEN content ILIKE '%%CATEGORY: Factsheet%%' THEN 2
                        WHEN content ILIKE '%%CATEGORY: Research Report%%' THEN 9
                        ELSE 5
                    END,
                    id DESC
                LIMIT 300
            """
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"Financial margin lookup failed: {str(e)}")
        return []
    finally:
        if conn:
            release_db_conn(conn)


def _parse_margin_row(content: str) -> Dict[str, Any]:
    flat = re.sub(r"\s+", " ", str(content or ""))
    out: Dict[str, Any] = {}

    # Key highlights format:
    # Q4 consolidated: INR 35,357 Mn INR 3,855 Mn 10.9%
    # FY26 consolidated: INR 1,38,140 Mn INR 14,971 Mn 10.8%
    m = re.search(
        r"PERFORMANCE\s*[-–]?\s*CONSOLIDATED.*?"
        r"INR\s*([0-9][0-9,]*)\s*Mn\s+INR\s*([0-9][0-9,]*)\s*Mn\s+([0-9]+(?:\.[0-9]+)?)%\s+"
        r"INR\s*([0-9][0-9,]*)\s*Mn\s+INR\s*([0-9][0-9,]*)\s*Mn\s+([0-9]+(?:\.[0-9]+)?)%",
        flat,
        flags=re.I,
    )
    if m:
        out["q4fy26_consolidated_revenue_mn"] = _to_int(m.group(1))
        out["q4fy26_consolidated_ebitda_mn"] = _to_int(m.group(2))
        out["q4fy26_consolidated_ebitda_margin"] = float(m.group(3))
        out["fy26_consolidated_revenue_mn"] = _to_int(m.group(4))
        out["fy26_consolidated_ebitda_mn"] = _to_int(m.group(5))
        out["fy26_consolidated_ebitda_margin"] = float(m.group(6))

    # Annual consolidated markdown table:
    # | EBITDA Margin | 10.8% | 12.6% |
    m = re.search(
        r"Annual\s+Consolidated\s+Financial\s+Performance.*?"
        r"\|\s*EBITDA\s+Margin[s]?\s*\|\s*([0-9]+(?:\.[0-9]+)?)%\s*\|\s*([0-9]+(?:\.[0-9]+)?)%",
        flat,
        flags=re.I,
    )
    if m:
        out["fy26_consolidated_ebitda_margin"] = float(m.group(1))
        out["fy25_consolidated_ebitda_margin"] = float(m.group(2))

    # Quarterly consolidated markdown table:
    # | EBITDA Margin | 10.9% | ...
    m = re.search(
        r"Quarterly\s+Consolidated\s+Financial\s+Performance.*?"
        r"\|\s*EBITDA\s+Margin[s]?\s*\|\s*([0-9]+(?:\.[0-9]+)?)%",
        flat,
        flags=re.I,
    )
    if m:
        out["q4fy26_consolidated_ebitda_margin"] = float(m.group(1))

    # Annual standalone markdown table, only used when explicitly asked.
    m = re.search(
        r"Annual\s+Standalone\s+Financial\s+Performance.*?"
        r"\|\s*EBITDA\s+Margin[s]?\s*\|\s*([0-9]+(?:\.[0-9]+)?)%",
        flat,
        flags=re.I,
    )
    if m:
        out["fy26_standalone_ebitda_margin"] = float(m.group(1))

    return out


def try_fast_ebitda_margin_answer(question: str, retrieval_meta: Dict[str, Any]) -> Optional[str]:
    if not _is_ebitda_margin_question(question):
        return None

    rows = _fetch_margin_rows(retrieval_meta)

    combined: Dict[str, Any] = {}
    source_company = (retrieval_meta or {}).get("detected_company") or "The company"

    for row in rows:
        parsed = _parse_margin_row(row.get("content") or "")
        if parsed:
            source_company = row.get("company_name") or source_company
            for k, v in parsed.items():
                if v is not None and k not in combined:
                    combined[k] = v

        if combined.get("fy26_consolidated_ebitda_margin") and combined.get("q4fy26_consolidated_ebitda_margin"):
            break

    if not combined:
        return None

    wants_q4 = _wants_q4(question)
    wants_standalone = _wants_standalone(question)

    if wants_standalone:
        val = combined.get("fy26_standalone_ebitda_margin")
        if val is None:
            return None
        basis = "standalone"
        period = "FY26"
    elif wants_q4:
        val = combined.get("q4fy26_consolidated_ebitda_margin")
        basis = "consolidated"
        period = "Q4-FY26"
    else:
        val = combined.get("fy26_consolidated_ebitda_margin")
        basis = "consolidated"
        period = "FY26"

    if val is None:
        return None

    table = (
        "| Metric | Basis | Period | Value |\n"
        "|---|---|---:|---:|\n"
        f"| EBITDA Margin | {basis.title()} | {period} | {val:.1f}% |"
    )

    note = (
        "Consolidated EBITDA margin is shown because it is the preferred company-level number unless the user specifically asks for standalone."
        if not wants_standalone
        else "Standalone EBITDA margin is shown because the user specifically asked for standalone."
    )

    return (
        f"**Quick view**\n"
        f"{source_company}'s {period} {basis} EBITDA margin was **{val:.1f}%**.\n\n"
        f"**EBITDA margin**\n\n"
        f"{table}\n\n"
        f"**Basis note**\n"
        f"{note}"
    )
