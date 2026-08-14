import re
import time
import traceback
from typing import List, Dict, Any, Optional

from valai_backend.config import (
    GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
    MAX_CONTEXT_CHARS,
    CALC_CONTEXT_CHARS,
)
from valai_backend.model_clients import gemini_client
from valai_backend.services.text_utils import (
    normalize_text,
    compact_text,
    extract_as_on_date,
    extract_period_score,
    extract_latest_explicit_date_score,
)
from valai_backend.services.answer_guard import (
    answer_satisfies_question,
    fallback_answer_for_unsatisfied_question,
    should_force_clean_segment_fallback,
    should_force_segment_fallback_before_llm,
)
from valai_backend.services.answer_quality import (
    should_force_direct_metric_fallback_before_llm,
    fallback_answer_for_direct_metric,
)


def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    current_len = 0
    for i, chunk in enumerate(chunks, 1):
        text = compact_text(chunk.get("content", ""), max_len=1100)
        block = f"""
--- SOURCE {i} ---
SOURCE_ID: {chunk.get('id')}
COMPANY: {chunk.get('company_name')}
DATE: {chunk.get('published_date')}
DOCUMENT: {chunk.get('document')}
CATEGORY: {chunk.get('category')}
DATASET: {chunk.get('dataset')}
RETRIEVAL_METHOD: {chunk.get('retrieval_method')}
FINAL_RETRIEVAL_SCORE: {chunk.get('final_score')}
VECTOR_DISTANCE: {chunk.get('distance')}

CONTENT:
{text}
""".strip()
        if current_len + len(block) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(block)
        current_len += len(block)
    return "\n\n".join(context_parts)


def build_calculation_context_block(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    current_len = 0
    for i, chunk in enumerate(chunks[:8], 1):
        text = compact_text(chunk.get("content", ""), max_len=2600)
        block = f"""
--- SOURCE {i} ---
SOURCE_ID: {chunk.get('id')}
COMPANY: {chunk.get('company_name')}
DATE: {chunk.get('published_date')}
DOCUMENT: {chunk.get('document')}
CATEGORY: {chunk.get('category')}
DATASET: {chunk.get('dataset')}
RETRIEVAL_METHOD: {chunk.get('retrieval_method')}
FINAL_RETRIEVAL_SCORE: {chunk.get('final_score')}

CONTENT:
{text}
""".strip()
        if current_len + len(block) > CALC_CONTEXT_CHARS:
            break
        context_parts.append(block)
        current_len += len(block)
    return "\n\n".join(context_parts)


def clean_final_answer(answer: str) -> str:
    """Clean Gemini/fast-layer answers before sending them to the frontend."""
    if not answer:
        return "I do not have that data available in the current archives."

    answer = str(answer).strip()

    # Remove source-ID sections from user-facing output.
    answer = re.sub(
        r"\n?\s*\**Sources\s+used:\**\s*[#0-9,\s]+\.?\s*$",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    # Remove occasional source references Gemini may add in variations.
    answer = re.sub(
        r"\n?\s*\**Source\s*IDs?:\**\s*[#0-9,\s]+\.?\s*$",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    # Remove duplicate blank lines.
    answer = re.sub(r"\n{3,}", "\n\n", answer)

    return answer.strip() or "I do not have that data available in the current archives."

def enforce_latest_only_response(answer: str, retrieval_meta: Dict[str, Any]) -> str:
    """
    Final guardrail for direct metric questions.
    Gemini sometimes adds trend commentary from older rows even when not asked.
    Strip it for direct shareholding/metric questions when trend_requested is false.
    """
    answer = clean_final_answer(answer)
    if retrieval_meta.get("trend_requested"):
        return answer

    intent = retrieval_meta.get("primary_intent")
    if intent == "shareholding":
        # Remove Read-through / trend commentary when user asked for latest/direct holding only.
        answer = re.split(
            r"\n\s*(?:\*\*)?Read[- ]through(?:\*\*)?\s*\n",
            answer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        answer = re.split(
            r"\n\s*#{1,6}\s*Read[- ]through\s*\n",
            answer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()

    return clean_final_answer(answer)


def get_answer_style_instructions(retrieval_meta: Dict[str, Any]) -> str:
    intent = retrieval_meta.get("primary_intent", "general")

    base_style = """
Answer style rules:
1. Write like a senior capital-market analyst.
2. Be concise, structured, and decision-useful.
3. Do not include source IDs or a "Sources used" section.
4. Do not start with phrases like "Based on the retrieved sources" unless needed for clarity.
5. Use bold section labels like **Quick view**, **Key points**, **What to track**. Do not use markdown heading syntax such as ###.
6. Prefer exact numbers, periods and metrics where available.
7. Keep each bullet sharp: one idea per bullet.
8. Avoid generic statements unless supported by retrieved context.
9. If data is unavailable, say it clearly and do not fill gaps with assumptions.
10. Do not answer for any company other than retrieval_meta.detected_company.
11. Keep the answer compact unless the user asks for detail.
12. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap, give the latest available period first.
13. Do not mention older periods unless the user asks for trend, history, change, movement, increase/decrease, comparison, YoY or QoQ.
14. If older values are present in the source table, use them only to verify the latest value, not in the final answer.
"""

    if intent == "segment_contribution":
        return base_style + """
For segment / product contribution questions, use this structure:

**Quick view**
Directly state the requested contribution to revenue and volume.

**Contribution table**
| Metric | Contribution |
|---|---:|
| Revenue contribution | value if available |
| Volume contribution | value if available |

**Read-through**
Add 1-2 short bullets only if the contribution numbers are available.

Important:
- If the user asks "how much", "contribution", "revenue", or "volume", the answer must include the requested numeric value.
- If the exact revenue and volume contribution is not available, clearly say:
  "I found related information, but not the exact revenue and volume contribution in the current archives."
- Do not answer with raw-material mix, strategy, or general business commentary unless it directly answers the contribution question.
- Do not substitute raw-material contribution for revenue or volume contribution.
- Use bold section labels. Do not use markdown heading syntax like ###.
"""

    if intent == "growth_drivers":
        return base_style + """
For growth-driver questions, use this exact structure:

**Quick view**
One sentence summarizing the company’s growth setup.

**Key growth drivers**
- **Driver 1:** Short explanation with evidence/metric if available.
- **Driver 2:** Short explanation with evidence/metric if available.
- **Driver 3:** Short explanation with evidence/metric if available.
Add up to 5 drivers only if clearly supported by the retrieved sources.

**What to track**
- 3 to 5 monitorable indicators such as disbursement growth, AUM growth, geography expansion, product mix, asset quality, margins, cost of funds, order book, capacity utilization or execution.

**Key risk**
One short risk/caveat linked to the growth story, only if available in the retrieved sources.
"""

    if intent == "revenue":
        return base_style + """
For revenue questions, use this structure:

**Quick view**
State the latest relevant revenue figure with period and unit.

**Revenue trend**
- Latest full-year figure.
- Latest interim/quarterly figure only if useful.
- YoY/QoQ movement if available.

**Read-through**
Explain what drove the revenue movement in 2 to 3 bullets.

If the user did not ask for quarter/9M/H1, prefer the latest full-year FY figure over interim numbers.
"""

    if intent == "profitability":
        return base_style + """
For profitability questions, use this structure:

**Quick view**
State the latest EBITDA / PAT / margin figure with period.

**Profitability drivers**
- Revenue growth / operating leverage.
- Gross margin / EBITDA margin movement.
- Finance cost / depreciation / one-off items if relevant.

**What to track**
- EBITDA margin.
- PAT margin.
- Cost structure.
- One-off items.
"""

    if intent == "order_book":
        return base_style + """
For order-book questions, use this structure:

**Quick view**
State the latest order book with date and unit.

**Breakdown**
- Segment/customer/geography split if available.
- Include calculated total only when mathematically clear.

**Read-through**
Explain execution visibility and demand momentum in 2 to 3 bullets.

For chart/table calculations, validate that segment values match percentages before giving a calculated total.
"""

    if intent == "cash_flow":
        return base_style + """
For cash-flow questions, use this structure:

**Quick view**
State operating cash flow / free cash flow position.

**Cash-flow drivers**
- Working capital movement.
- Capex.
- Debt / interest / collections.
- Profitability conversion.

**What to track**
- CFO.
- FCF.
- Receivables / inventory / borrowings.
"""

    if intent == "debt":
        return base_style + """
For debt questions, use this structure:

**Quick view**
State latest debt / net debt / leverage figure.

**Debt profile**
- Borrowings / net debt.
- Debt-equity / leverage.
- Finance cost / repayment if available.

**What to track**
- Debt reduction.
- Cost of funds.
- Interest coverage.
- Working capital needs.
"""

    if intent == "valuation":
        return base_style + """
For valuation questions, use this structure:

**Quick view**
State valuation view only from retrieved sources.

**Valuation snapshot**
- Market cap / P/E / EV-EBITDA / target price if available.
- Compare with growth and margin outlook if available.

**Key caveat**
Mention whether the data is company-reported or analyst estimate.
"""

    if intent == "shareholding":
        return base_style + """
For shareholding questions, use this structure:

**Quick view**
State only the latest requested shareholding figure with date/period.

**Shareholding pattern**
- **Promoter:** latest percentage if available.
- **FII / NRI:** latest percentage if available.
- **DII:** latest percentage if available.
- **Public:** latest percentage if available.
- **Pledge:** mention only if available.

Important latest-data rules:
- Use the most recent shareholding date/period in retrieved context.
- Prefer March 2026 / FY26 / Q4-FY26 over 2025, 2024 or 2023 values.
- If retrieval_meta.trend_requested is false, DO NOT add **Read-through**, trend, history, or older-period commentary.
- If retrieval_meta.trend_requested is true, then add **Read-through** with historical movement.
- If the user asks promoter shareholding, return the latest promoter percentage in the Quick view.
- Do not mention older periods unless the user specifically asks for trend or comparison.
- Do not pick random nearby percentages.
- If a chart has labels like Promoter, FII, NRI, DII, DIIs, Public, preserve exact label-value pairing.
- If the chart says Promoter 46.88%, FII/NRI 2.37%, DII 21.51%, Public 29.24%, do not change or infer different values.
- Use bold section labels. Do not use markdown heading syntax like ###.
"""

    return base_style + """
For general questions, use this structure:

**Quick view**
One direct answer sentence.

**Key points**
- 3 to 5 concise bullets supported by retrieved context.

**What to track**
Add this section only if it is useful and supported by the context.
"""


def call_gemini_with_fallback(prompt: str, label: str = "Gemini") -> str:
    models_to_try = [GEMINI_MODEL, GEMINI_FALLBACK_MODEL]
    last_error = None
    for model_name in models_to_try:
        try:
            response = gemini_client.models.generate_content(model=model_name, contents=prompt)
            return clean_final_answer(response.text or "I do not have that data available in the current archives.")
        except Exception as e:
            last_error = e
            print(f"{label} model failed: {model_name} | Error: {str(e)}")
    raise last_error


def generate_calculation_answer(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> str:
    if should_force_segment_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_unsatisfied_question(question, retrieval_meta)

    if should_force_direct_metric_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_direct_metric(question, retrieval_meta)
    style_instructions = get_answer_style_instructions(retrieval_meta)

    prompt = f"""
You are Val.Ai, an expert capital-market and investor-relations intelligence assistant.

You must answer using ONLY the retrieved sources below.

This is a calculation-sensitive query.

Core rules:
Question fulfillment rule:
Before finalizing, check whether the answer directly answers the user's exact question.
If the user asks for a number, percentage, contribution, date, revenue, volume, margin, debt, shareholding, order book, capacity or guidance, the answer must provide that exact requested metric.
If the retrieved sources only contain related but different information, clearly say the exact metric is not available.
Do not answer adjacent topics.

1. Identify the latest relevant source by date/period.
2. For generic revenue, EBITDA, PAT, profit, debt or cash-flow questions without a specific quarter/9M/H1 request, prefer the latest full-year FY figure over interim Q3/9M/H1 figures.
3. Use interim Q3/9M/H1 data only if the user explicitly asks for Q3, 9M, H1, quarter, latest quarter, or interim performance.
4. If the user asks for FY26 or a full-year figure, prioritize rows/tables with FY26, Q4-FY26/FY26, Income Statement, Balance Sheet or Cash Flow Statement.
5. If a table says "Income Statement (Consolidated – INR Mn)" and has columns like FY25 FY26 FY27E, read the FY26 value from the row matching the requested metric.
6. If the latest source has a chart/table with segment-wise values, calculate the total only when safe.
7. Do not pair numbers with percentages only by text proximity.
8. If a pie chart has values and percentages, check whether each value / total approximately matches the percentage.
9. If there are multiple charts on one slide, do not mix values from different charts, and do not mix labels from one chart with values from another chart.
10. Preserve exact label-value pairing from the source. Do not infer or reorder labels unless you keep the pair intact.
11. Clearly say when a figure is calculated from segment values.
12. Convert INR Mn to INR Cr. Example: INR 17,001 Mn = INR 1,700.1 Cr.
13. Prefer company-issued Earnings Presentation / Investor Presentation for reported financial metrics. Use third-party Research Reports mainly for estimates, valuation or analyst view.
14. Do not hallucinate. If calculation is not safely possible, say so.
15. Do not include source IDs or a "Sources used" section.
16. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap:
    - Give the latest available period first.
    - Do not mention older periods unless the user asks for trend, history, change, movement, increase/decrease, comparison, YoY or QoQ.
    - If older values are present in the source table, use them only to verify the latest value, not in the final answer.
17. Use bold section labels like **Quick view**. Do not use markdown heading syntax such as ###.
18. Do not answer for any company other than retrieval_meta.detected_company.

{style_instructions}

Retrieval metadata:
{retrieval_meta}

User question:
{question}

Retrieved sources:
{context_block}

Now answer clearly.
"""
    answer = call_gemini_with_fallback(prompt, label="Gemini calculation")
    return enforce_latest_only_response(answer, retrieval_meta)


def generate_answer(question: str, context_block: str, retrieval_meta: Dict[str, Any]) -> str:
    if should_force_segment_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_unsatisfied_question(question, retrieval_meta)

    if should_force_direct_metric_fallback_before_llm(question, context_block, retrieval_meta):
        return fallback_answer_for_direct_metric(question, retrieval_meta)
    style_instructions = get_answer_style_instructions(retrieval_meta)

    prompt = f"""
You are Val.Ai, an expert capital-market and investor-relations intelligence assistant for Valorem Advisors.

You must answer using ONLY the retrieved Valorem database sources below.

Core rules:
Question fulfillment rule:
Before finalizing, check whether the answer directly answers the user's exact question.
If the user asks for a number, percentage, contribution, date, revenue, volume, margin, debt, shareholding, order book, capacity or guidance, the answer must provide that exact requested metric.
If the retrieved sources only contain related but different information, clearly say the exact metric is not available.
Do not answer adjacent topics.

1. Give a direct capital-market style answer.
2. Prefer exact company-specific evidence over generic evidence.
3. Prefer company-issued Earnings Presentation / Investor Presentation for reported financial metrics. Use third-party Research Reports mainly for estimates, valuation or analyst view.
4. For generic revenue, EBITDA, PAT, profit, debt or cash-flow questions without a specific quarter/9M/H1 request, prefer the latest full-year FY figure over interim Q3/9M/H1 figures.
5. Use interim Q3/9M/H1 data only if the user explicitly asks for Q3, 9M, H1, quarter, latest quarter, or interim performance.
6. If the user asks for FY26 or a full-year figure, prioritize rows/tables with FY26, Q4-FY26/FY26, Income Statement, Balance Sheet or Cash Flow Statement.
7. If a table says "Income Statement (Consolidated – INR Mn)" and has columns like FY25 FY26 FY27E, read the FY26 value from the row matching the requested metric.
8. If a value can be calculated from clearly provided segment values, calculate it and say that it is calculated.
9. Mention period/date/document wherever available.
10. Convert simple Indian financial units when obvious:
    - INR 15,380 Mn = INR 1,538 Cr
    - INR 1,000 Mn = INR 100 Cr
11. Do not hallucinate.
12. Do not use outside knowledge.
13. If the answer is genuinely not available in the retrieved sources, say: "I do not have that data available in the current archives."
14. Do not include source IDs or a "Sources used" section.
15. For direct metric questions such as promoter holding, shareholding, revenue, PAT, EBITDA, order book, debt, margin or market cap:
    - Give the latest available period first.
    - If retrieval_meta.trend_requested is false, do not mention older periods, trends, historical movements, YoY/QoQ or comparisons.
    - If older values are present in the source table, use them only to verify the latest value, not in the final answer.
16. For shareholding specifically, prefer March 2026 / FY26 / Q4-FY26 data over 2025, 2024 or 2023 values when available.
17. Use bold section labels like **Quick view**. Do not use markdown heading syntax such as ###.
17. Do not answer for any company other than retrieval_meta.detected_company. If retrieved context is not for that company, say data is unavailable.

{style_instructions}

Retrieval metadata:
{retrieval_meta}

User question:
{question}

Retrieved Valorem intelligence sources:
{context_block}

Now answer clearly.
"""
    answer = call_gemini_with_fallback(prompt, label="Gemini")
    return enforce_latest_only_response(answer, retrieval_meta)


# ============================================================
# 13. DEBUG LOGGING
# ============================================================



# ============================================================
# Segmental breakup answer-style wrapper
# ============================================================

if "_original_get_answer_style_instructions_for_segmental_breakup" not in globals():
    _original_get_answer_style_instructions_for_segmental_breakup = get_answer_style_instructions


def get_answer_style_instructions(retrieval_meta: Dict[str, Any]) -> str:
    base = _original_get_answer_style_instructions_for_segmental_breakup(retrieval_meta)

    if (retrieval_meta or {}).get("primary_intent") == "segmental_breakup":
        return base + """

SPECIAL INSTRUCTION FOR SEGMENTAL BREAKUP / BUSINESS MIX QUESTIONS:
- The user is asking for quantitative segmental breakup, not only a description of business segments.
- First answer with the latest available segment revenue mix or segment revenue contribution.
- Use a table wherever possible.
- If the source gives percentages, show percentages.
- If the source gives revenue / EBIT / EBIT margin by segment, show those numbers separately.
- Do not only explain what each segment does.
- If both a factsheet revenue mix and a quarterly segment performance page are available, show:
  1. Business / revenue mix
  2. Latest quarterly segment performance
- If exact segmental revenue contribution is unavailable, clearly say it is unavailable and then provide the closest available segment data.
"""

    return base

