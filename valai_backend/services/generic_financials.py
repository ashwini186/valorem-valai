import re
from typing import List, Dict, Any, Optional, Tuple

from psycopg2.extras import RealDictCursor

from valai_backend.database import get_db_conn, release_db_conn
from valai_backend.services.text_utils import normalize_text


def _company_names_from_meta(meta: Dict[str, Any]) -> List[str]:
    names = []

    for key in ["company_aliases_used"]:
        for c in (meta or {}).get(key) or []:
            if c and c not in names:
                names.append(c)

    for key in ["detected_company", "frontend_company_hint"]:
        c = (meta or {}).get(key)
        if c and c not in names:
            names.append(c)

    expanded = []
    for n in names:
        expanded.append(n)
        if "Fertilisers" in n:
            expanded.append(n.replace("Fertilisers", "Fertilizers"))
        if "Fertilizers" in n:
            expanded.append(n.replace("Fertilizers", "Fertilisers"))

    final = []
    for n in expanded:
        if n and n not in final:
            final.append(n)

    return final


def _is_revenue_question(question: str) -> bool:
    q = normalize_text(question or "")
    return any(x in q for x in ["revenue", "sales", "income", "topline", "top line"])


def _is_balance_question(question: str) -> bool:
    q = normalize_text(question or "")
    return any(x in q for x in ["debt", "cash", "net debt", "working capital", "balance sheet", "borrowings"])


def _to_float(x: str) -> Optional[float]:
    try:
        s = str(x).replace(",", "").strip()
        if not s or s in {"-", "–"}:
            return None
        return float(s)
    except Exception:
        return None


def _fmt_num(x: float) -> str:
    if x is None:
        return ""
    if abs(x - int(x)) < 0.0001:
        return f"{int(x):,}"
    return f"{x:,.1f}"


def _detect_unit(text: str) -> str:
    t = normalize_text(text or "")
    if "inr mn" in t or "rs mn" in t:
        return "INR Mn"
    if "inr cr" in t or "rs cr" in t or "crore" in t:
        return "INR Cr"
    if "inr bn" in t or "rs bn" in t:
        return "INR Bn"
    return "as disclosed"


def _numbers_from_line(line: str) -> List[float]:
    # remove percentages first; they are usually growth/margins
    line = re.sub(r"\(?[0-9]+(?:\.[0-9]+)?\s*%\)?", " ", line)

    out = []
    for m in re.finditer(r"(?<![A-Za-z])[-]?[0-9][0-9,]*(?:\.[0-9]+)?(?![A-Za-z])", line):
        val = _to_float(m.group(0))
        if val is None:
            continue
        if 1900 <= val <= 2100:
            continue
        out.append(val)

    return out


def _fetch_rows(meta: Dict[str, Any], keywords: List[str], limit: int = 300) -> List[Dict[str, Any]]:
    company_names = _company_names_from_meta(meta)
    if not company_names:
        return []

    dataset_filter = (meta or {}).get("dataset_filter_used") or ["master_rag", "corporate_announcements"]

    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            company_clause = " OR ".join(["company_name ILIKE %s" for _ in company_names])
            keyword_clause = " OR ".join(["content ILIKE %s" for _ in keywords])

            params = [dataset_filter]
            params.extend([f"%{c}%" for c in company_names])
            params.extend([f"%{k}%" for k in keywords])

            sql = f"""
                SELECT id, company_name, dataset, content
                FROM corporate_announcements
                WHERE dataset = ANY(%s)
                  AND ({company_clause})
                  AND ({keyword_clause})
                ORDER BY
                    CASE
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%' THEN 0
                        WHEN content ILIKE '%%CATEGORY: Factsheet%%' THEN 1
                        WHEN content ILIKE '%%CATEGORY: Research Report%%' THEN 2
                        ELSE 5
                    END,
                    id DESC
                LIMIT {int(limit)}
            """
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"Generic financial lookup failed: {str(e)}")
        return []
    finally:
        if conn:
            release_db_conn(conn)


def _find_label_value(content: str, labels: List[str]) -> Optional[Tuple[str, float, str]]:
    raw = str(content or "")
    unit = _detect_unit(raw[:1500])

    candidates = []

    for line in raw.splitlines():
        line_norm = normalize_text(line)

        for label in labels:
            if label in line_norm:
                nums = _numbers_from_line(line)
                if nums:
                    # first number after the row label is usually latest-period value
                    candidates.append((labels.index(label), label, nums[0], unit, line))
                break

    if not candidates:
        flat = re.sub(r"\s+", " ", raw)
        flat_norm = normalize_text(flat)

        for label in labels:
            idx = flat_norm.find(label)
            if idx == -1:
                continue

            window = flat[max(0, idx - 120): idx + 500]
            nums = _numbers_from_line(window)
            if nums:
                return label, nums[0], unit

        return None

    candidates.sort(key=lambda x: (x[0], -abs(x[2])))
    _, label, value, unit, _line = candidates[0]
    return label, value, unit


def try_fast_generic_revenue_answer(question: str, meta: Dict[str, Any]) -> Optional[str]:
    if not _is_revenue_question(question):
        return None

    rows = _fetch_rows(
        meta,
        [
            "Revenue from Operations",
            "Operational Revenue",
            "Net Sales",
            "Total Income",
            "Sales",
            "Revenue",
        ],
    )

    labels = [
        "revenue from operations",
        "operational revenue",
        "net sales",
        "sales",
        "total income",
        "revenue",
    ]

    company = (meta or {}).get("detected_company") or "The company"

    for row in rows:
        parsed = _find_label_value(row.get("content") or "", labels)
        if not parsed:
            continue

        label, value, unit = parsed
        company = row.get("company_name") or company

        return (
            f"**Quick view**\n"
            f"{company}'s latest retrieved {label.title()} is **{_fmt_num(value)}** ({unit}).\n\n"
            f"**Revenue metric**\n\n"
            f"| Metric | Value | Unit |\n"
            f"|---|---:|---|\n"
            f"| {label.title()} | {_fmt_num(value)} | {unit} |\n\n"
            f"**Basis note**\n"
            f"If consolidated and standalone figures are not separately disclosed in the retrieved source, the available company-level figure is shown."
        )

    return None


def try_fast_generic_balance_sheet_answer(question: str, meta: Dict[str, Any]) -> Optional[str]:
    if not _is_balance_question(question):
        return None

    rows = _fetch_rows(
        meta,
        [
            "Net Debt",
            "Total Debt",
            "Borrowings",
            "Debt",
            "Cash and Cash Equivalents",
            "Cash",
            "Working Capital",
        ],
    )

    wanted = {
        "Debt": ["net debt", "total debt", "borrowings", "debt"],
        "Cash": ["cash and cash equivalents", "cash & cash equivalents", "cash"],
        "Working Capital": ["working capital"],
    }

    found = {}
    company = (meta or {}).get("detected_company") or "The company"

    for row in rows:
        content = row.get("content") or ""
        company = row.get("company_name") or company

        for display, labels in wanted.items():
            if display in found:
                continue
            parsed = _find_label_value(content, labels)
            if parsed:
                _label, value, unit = parsed
                found[display] = (value, unit)

        if len(found) >= 2:
            break

    if not found:
        return None

    lines = [
        "| Metric | Value | Unit |",
        "|---|---:|---|",
    ]

    for metric, (value, unit) in found.items():
        lines.append(f"| {metric} | {_fmt_num(value)} | {unit} |")

    return (
        f"**Quick view**\n"
        f"I found the following latest retrieved balance-sheet metrics for {company}.\n\n"
        f"**Balance sheet**\n\n"
        f"{chr(10).join(lines)}\n\n"
        f"**Note**\n"
        f"Where a full bridge is not disclosed in one table, I show the available numeric metrics instead of marking the whole request unavailable."
    )



# ============================================================
# Generic financial parser v2
# - Avoid narrative matches like "revenue due to..."
# - Match labels as rows, not substrings inside words like "debtors"
# - Prefer numbers after the label and values >= 100 for financial rows
# - Prefer latest FY26/Q4-FY26 rows in DB fetch
# ============================================================

def _label_regex(label: str):
    pattern = re.escape(label.strip())
    pattern = pattern.replace(r"\ ", r"\s+")
    return re.compile(r"(?<![A-Za-z])" + pattern + r"(?![A-Za-z])", flags=re.I)


def _is_strict_row_label(label: str, line: str) -> bool:
    label_l = normalize_text(label)
    strict_labels = {"revenue", "sales", "debt", "cash", "borrowings", "working capital"}

    if label_l not in strict_labels:
        return True

    # For generic labels, accept only if it appears like a row heading:
    # | Revenue | 2,449 | ...
    # Revenue 2,449 ...
    escaped = re.escape(label.strip()).replace(r"\ ", r"\s+")
    return bool(
        re.search(r"(^|\|)\s*" + escaped + r"\s*(\||[-]?[0-9])", line, flags=re.I)
    )


def _pick_financial_number_after_label(line: str, label: str) -> Optional[float]:
    rgx = _label_regex(label)
    m = rgx.search(line)
    if not m:
        return None

    if not _is_strict_row_label(label, line):
        return None

    segment = line[m.end():]
    nums = _numbers_from_line(segment)

    if not nums:
        return None

    # For financial rows, avoid picking tiny operational quantities / ratios.
    large_nums = [x for x in nums if abs(x) >= 100]
    if large_nums:
        return large_nums[0]

    return nums[0]


def _find_label_value(content: str, labels: List[str]) -> Optional[Tuple[str, float, str]]:
    raw = str(content or "")
    unit = _detect_unit(raw[:2000])

    candidates = []

    for line in raw.splitlines():
        for label in labels:
            value = _pick_financial_number_after_label(line, label)
            if value is None:
                continue

            priority = labels.index(label)
            value_priority = 0 if abs(value) >= 100 else 1
            candidates.append((priority, value_priority, -abs(value), label, value, unit, line))
            break

    if not candidates:
        flat = re.sub(r"\s+", " ", raw)

        for label in labels:
            rgx = _label_regex(label)
            m = rgx.search(flat)
            if not m:
                continue

            window = flat[m.start(): m.start() + 700]
            value = _pick_financial_number_after_label(window, label)
            if value is not None:
                return label, value, unit

        return None

    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    _priority, _value_priority, _neg_abs, label, value, unit, _line = candidates[0]
    return label, value, unit


def _fetch_rows(
    retrieval_meta: Dict[str, Any],
    keywords: List[str],
    limit: int = 250,
) -> List[Dict[str, Any]]:
    company_names = _company_names_from_meta(retrieval_meta)
    if not company_names:
        return []

    dataset_filter = (retrieval_meta or {}).get("dataset_filter_used") or ["master_rag", "corporate_announcements"]

    conn = None
    try:
        conn = get_db_conn()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            company_clause = " OR ".join(["company_name ILIKE %s" for _ in company_names])
            keyword_clause = " OR ".join(["content ILIKE %s" for _ in keywords])

            params = [dataset_filter]
            params.extend([f"%{c}%" for c in company_names])
            params.extend([f"%{k}%" for k in keywords])

            sql = f"""
                SELECT id, company_name, dataset, content
                FROM corporate_announcements
                WHERE dataset = ANY(%s)
                  AND ({company_clause})
                  AND ({keyword_clause})
                ORDER BY
                    CASE
                        WHEN content ILIKE '%%Q4-FY26%%' OR content ILIKE '%%Q4/FY26%%' THEN 0
                        WHEN content ILIKE '%%FY26%%' THEN 1
                        WHEN content ILIKE '%%Q3-FY26%%' OR content ILIKE '%%Q3/FY26%%' THEN 2
                        WHEN content ILIKE '%%Q2-FY26%%' OR content ILIKE '%%Q2/FY26%%' THEN 3
                        WHEN content ILIKE '%%Q1-FY26%%' OR content ILIKE '%%Q1/FY26%%' THEN 4
                        WHEN content ILIKE '%%Q4-FY25%%' OR content ILIKE '%%Q4/FY25%%' THEN 8
                        ELSE 9
                    END,
                    CASE
                        WHEN content ILIKE '%%CATEGORY: Earnings Presentation%%' THEN 0
                        WHEN content ILIKE '%%CATEGORY: Factsheet%%' THEN 1
                        WHEN content ILIKE '%%CATEGORY: Research Report%%' THEN 2
                        ELSE 5
                    END,
                    id DESC
                LIMIT {int(limit)}
            """
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"Generic financial lookup failed: {str(e)}")
        return []
    finally:
        if conn:
            release_db_conn(conn)

