"""Conservative question-only passage selection. Never generate an answer or edit a quote."""
import re

MEASURE = re.compile(
    r"\b(?:operating (?:profit|income)|net (?:profit|income)|(?:operating |investing |financing |free )?"
    r"cash flows?|revenue|assets|liabilities)\b", re.I
)
FORECAST = re.compile(r"\b(?:forecast\w*|project\w*|expect\w*|budget\w*|target\w*|estimated|outlook|will)\b", re.I)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
QUARTER = re.compile(r"\bQ[1-4]\b", re.I)
CURRENCY = re.compile(r"\b(?:USD|EUR|GBP|SEK|NOK|DKK|CAD|AUD|CHF|JPY|INR|CNY)\b", re.I)
UNIT = re.compile(r"\b(?:thousand|million|billion)s?\b", re.I)


def measures(text: str) -> set[str]:
    return {m.lower().replace("income", "profit").replace("cash flows", "cash flow")
            for m in MEASURE.findall(text)}


def single_measure(question: str) -> str | None:
    """Leave comparisons, calculations and compound questions to the full evidence path."""
    requested = measures(question)
    if len(requested) != 1 or len(YEAR.findall(question)) > 1 or re.search(
        r"\b(?:and|or|versus|vs|compare\w*|difference|change|increase|growth|margin|ratio|"
        r"percent\w*|why|explain|breakdown|trend|between|each|both|which companies|by region|by segment)\b|[,;&%]", question, re.I
    ):
        return None
    return next(iter(requested))


def compatible(question: str, metric: str, text: str) -> bool:
    """Reject explicit mismatches. Missing labels alone do not prove a mismatch."""
    found = measures(text)
    if found and metric not in found and not (metric == "cash flow" and any("cash flow" in x for x in found)):
        return False
    for pattern in (YEAR, QUARTER, CURRENCY, UNIT):
        wanted = {x.removesuffix("s") for x in pattern.findall(question.lower())}
        available = {x.removesuffix("s") for x in pattern.findall(text.lower())}
        if wanted and available and wanted.isdisjoint(available):
            return False
    if FORECAST.search(question) and not FORECAST.search(text):
        return False
    if not FORECAST.search(question) and FORECAST.search(text) and re.search(
        r"\b(was|were|actual|reported|historical)\b", question, re.I
    ):
        return False
    return True


def focus(question: str, passages: dict, metric: str | None) -> dict:
    """Prefer a unique, self-contained observation to redundant tables and other measures."""
    if not metric:
        return passages
    years = set(YEAR.findall(question))
    direct = {}
    for key, (chunk, quote) in passages.items():
        text = " ".join(quote.split())
        if chunk["kind"] != "text" or measures(text) != {metric} or not compatible(question, metric, text):
            continue
        periods = set(YEAR.findall(text))
        # A forecast sentence can give several years together. Keep the full comparison.
        if periods != years and not (years and years <= periods and FORECAST.search(question)):
            continue
        if not CURRENCY.search(text) or not re.search(r"\d", YEAR.sub("", text)):
            continue
        if set(QUARTER.findall(text.lower())) != set(QUARTER.findall(question.lower())):
            continue
        if "%" in text or bool(FORECAST.search(question)) != bool(FORECAST.search(text)):
            continue
        direct[key] = (chunk, quote)
    if len(direct) == 1:
        return direct
    # Keep whole tables (including their attached notes) for historical column lookups.
    tables = {}
    for key, (chunk, quote) in passages.items():
        if chunk["kind"] != "table" or metric not in measures(quote):
            continue
        table = " ".join([*map(str, chunk["header"]), quote,
                          *(s["quote"] for s in chunk.get("context", []))])
        if years and years.issubset(YEAR.findall(table)) and compatible(question, metric, table):
            tables[key] = (chunk, quote)
    return tables if not direct and len(tables) == 1 else passages


def table_cell(question: str, metric: str | None, chunk: dict) -> str:
    """Label one unambiguous row/column intersection for selection only."""
    years = YEAR.findall(question)
    if not metric or len(years) != 1 or chunk["kind"] != "table":
        return ""
    header = chunk["header"]
    columns = [i for i, label in enumerate(header) if i and str(label).strip() == years[0]]
    rows = [row for row in chunk["rows"] if row and measures(str(row[0])) == {metric}]
    if len(columns) != 1 or len(rows) != 1 or len(rows[0]) != len(header):
        return ""
    row, index = rows[0], columns[0]
    value = row[index]
    if value is None or not re.search(r"\d", str(value)):
        return ""
    return f"Table cell: {row[0]} | {header[index]} | {value} | {header[0]}\n"
