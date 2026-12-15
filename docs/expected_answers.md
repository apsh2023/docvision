# DocVision expected answers
Synthetic fixtures only. Test one document at a time; do not use facts from other files.

| File | Supported question | Expected answer | PDF page | Missing-information question |
|---|---|---|---|---|
| pitch_deck.pdf | How much funding is sought? | SEK 8 million | 7 | What is the founder salary? |
| annual_report.pdf | What was operating profit in 2025? | SEK 3.4 million | 2 | What is the company valuation? |
| investment_memo.pdf | What is the proposed pre-money valuation? | SEK 40 million | 3 | Who are the existing investors? |
| due_diligence_report.pdf | What percentage of revenue came from the largest customer? | 22% | 2 | What is the patent valuation? |
| business_plan.pdf | What is projected revenue in 2027? | SEK 19 million (forecast) | 4 | What is the audited net profit? |

For each missing-information question expect insufficient_information, no invented answer and no fabricated citation. For each supported question require an exact source excerpt from the cited page.

## Summary checks
- pitch_deck: Investment overview; Problem; Solution; Market; Business model; Traction; Funding request; Expansion. Check factual claims against the PDF and distinguish forecasts from actuals.
- annual_report: Management overview; Income statement; Balance sheet; Cash flow; Risk and outlook. Check factual claims against the PDF and distinguish forecasts from actuals.
- investment_memo: Investment thesis; Financial performance; Proposed transaction; Investment risks. Check factual claims against the PDF and distinguish forecasts from actuals.
- due_diligence_report: Scope and findings; Financial review; Operational and commercial review; Legal review. Check factual claims against the PDF and distinguish forecasts from actuals.
- business_plan: Business objectives; Customers and competition; Sales strategy; Financial projections; Execution roadmap. Check factual claims against the PDF and distinguish forecasts from actuals.

## Additional tests
- Annual report: compare 2024 and 2025 revenue from page 2 table.
- Ask for revenue and valuation in annual report: return supported revenue and explicitly mark valuation missing.
- Simulate invalid quote, invalid page, reviewer rejection, malformed JSON and Ollama timeout.
- Record actual pass/fail, model, parser and elapsed time; do not prefill results.