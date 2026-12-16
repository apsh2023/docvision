"""Presentation-only grouping of released claims. Never edit the original evidence."""
import re

TITLES = {
    "annual_report": "Financial performance",
    "business_plan": "Growth strategy",
    "due_diligence_report": "Key findings",
    "investment_memorandum": "Investment thesis",
    "pitch_deck": "Company & product",
}
MASTHEAD = re.compile(
    r"(.{2,90}?)\s+[/|–—]\s+(?:annual report|investment memo(?:randum)?|"
    r"pitch deck|business plan|due diligence report)(?:\s+((?:FY\s*)?(?:19|20)\d{2}))?", re.I
)
HEADINGS = {
    "management overview", "income statement", "balance sheet", "cash flow", "risk and outlook",
    "investment overview", "business objectives", "scope and findings", "investment thesis",
    "diligence priorities", "transaction", "company overview", "executive summary",
}
TOPICS = [
    ("Further investigation", r"outstanding|investigate|follow.up|unresolved|pending|requires? review"),
    ("Risks & concerns", r"risks?|dependencies|concentration|unhedged|litigation|exposure|breach"),
    ("Plans & projections", r"forecast|projected|expects?|plans? to|aims? to|outlook|milestones?|targets?"),
    ("Valuation & investment terms", r"valuation|pre.money|post.money|preference|equity investment|transaction terms"),
    ("Funding requirements", r"funding|raising|raise|financing needs|capital required"),
    ("Financial information", r"revenue|profit|assets|liabilities|equity|cash flow|expenses|ebitda|margin"),
    ("Market opportunity", r"market opportunity|market size|addressable market|expansion"),
    ("Team", r"founders?|leadership|team|management team"),
    ("Traction", r"customers|users|traction|subscribers"),
    ("Business model & strategy", r"strategy|business model|licens\w*|subscriptions?|sells|provides"),
]


def presentation(claim: dict) -> tuple[str, str, str, str]:
    """Separate an explicit masthead and page marker. Keep context and ambiguous text intact."""
    source = claim["sources"][0]
    lines = source["quote"].strip().splitlines()
    company = period = notice = ""
    if len(claim["sources"]) != 1 or not lines:
        return claim["text"], company, period, notice
    page = str(source["page_number"])
    for index, line in enumerate(lines[:3]):
        match = MASTHEAD.fullmatch(line.strip())
        if not match or index + 1 == len(lines):
            continue
        prefix = [part.strip() for part in lines[:index]]
        if prefix and prefix[-1] in (page, "Page " + page):
            prefix.pop()
        if prefix and (len(prefix) != 1 or not re.match(r"^(synthetic|confidential|draft)\b", prefix[0], re.I)):
            continue
        notice = " ".join(prefix)
        company, period = match[1], match[2] or ""
        lines = lines[index + 1:]
        break
    if len(lines) > 1 and lines[0].strip().lower() in HEADINGS:
        lines = lines[1:]
    if len(lines) > 1 and re.fullmatch(rf"Page {page}(?: of \d+)?", lines[-1].strip(), re.I):
        lines.pop()
    return " ".join(" ".join(lines).split()) or claim["text"], company, period, notice


def topic(text: str, kind: str) -> str:
    specific = {
        "annual_report": [("Balance sheet", r"assets|liabilities|equity"),
                          ("Cash flow", r"cash flow")],
        "business_plan": [("Growth strategy", r"growth strategy|sales strategy|expand|expansion"),
                          ("Milestones", r"milestones?|roadmap")],
        "due_diligence_report": [("Legal review", r"legal|litigation|contractual"),
                                 ("Operational review", r"operational|supplier|operations"),
                                 ("Financial review", r"financial|liquidity|solvency")],
        "investment_memorandum": [("Investment thesis", r"investment thesis|rationale"),
                                  ("Investment overview", r"proposed transaction|investment overview")],
        "pitch_deck": [("Company & product", r"product|solution|startup|platform")],
    }
    for name, pattern in specific.get(kind, []) + TOPICS:
        if re.search(rf"\b(?:{pattern})\b", text, re.I):
            if name == "Financial information" and kind == "annual_report":
                return TITLES[kind]
            if name == "Plans & projections" and kind == "annual_report":
                return "Management outlook"
            return name
    return "Key findings" if kind == "due_diligence_report" else "Executive summary"


# Only explicit standalone historical observations qualify. No unit inference or arithmetic.
OBSERVATION = re.compile(
    r"(?:Annual )?(revenue|operating profit|operating cash flow|net income|total assets|"
    r"total liabilities|equity) in ((?:19|20)\d{2}) (?:was|were) "
    r"((?:SEK|USD|EUR|GBP|NOK|DKK|CHF|CAD|AUD) )(-?\d+(?:\.\d+)?)"
    r"( thousand| million| billion)?\.?", re.I
)


def observation(text: str) -> tuple[str, str, str, str, str] | None:
    match = OBSERVATION.fullmatch(text)
    if match:
        name, year, currency, number, scale = match.groups()
        return name.capitalize(), year, currency.strip(), number, (scale or "").strip()
    return None

