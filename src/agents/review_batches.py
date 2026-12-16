"""Bounded review planning and conservative aggregation. No model or document state."""
import json
import re

from src import ragas_evaluator

LIMIT = 3300
MAX_CLAIMS = 3  # Bound the number of separate verdicts requested from the local model.


def encoded(prompt: str, payload: dict) -> str:
    # Keep numeric IDs exclusive to claims. Source labels cannot be mistaken
    # for verdict IDs, even when multiple claims cite the same passage.
    if payload["claims"]:
        payload = {**payload,
                   "claims": {i: {**claim, "cited": [f"P{n}" for n in claim["cited"]]}
                              for i, claim in payload["claims"].items()},
                   "passages": {f"P{i}": text for i, text in payload["passages"].items()}}
    content = json.dumps(payload, ensure_ascii=False)
    if len((prompt + content).encode()) > LIMIT:
        raise OverflowError("An indivisible review input exceeds the local budget.")
    return content


def cited(claims: dict, passages: dict) -> dict:
    ids = dict.fromkeys(i for claim in claims.values() for i in claim["cited"])
    return {i: passages[i] for i in ids}


def batches(prompt: str, task: str, claims: dict, passages: dict, missing: list):
    """Pack whole claims with every cited passage, or scan every passage for a missing item."""
    def payload(group):
        return {"task": task, "claims": group if claims else {}, "missing": missing,
                "passages": cited(group, passages) if claims else group}

    # Retain a single review for requests that already fit. When splitting is
    # necessary, avoid a nearly full first group with many independent verdicts.
    if claims:
        whole = payload(claims)
        try:
            encoded(prompt, whole)
        except OverflowError:
            pass
        else:
            yield whole
            return
    group = {}
    for key, value in (claims or passages).items():
        if claims and len(group) == MAX_CLAIMS:
            yield payload(group)
            group = {}
        proposed = {**group, key: value}
        try:
            encoded(prompt, payload(proposed))
        except OverflowError:
            if not group:
                raise
            yield payload(group)
            proposed = {key: value}
            encoded(prompt, payload(proposed))
        group = proposed
    if group:
        yield payload(group)


def score_groups(question: str, claims: dict, passages: dict, diagnostics: list | None = None):
    """Ragas adds its own prompt overhead. Split only on explicit overflow, never on a low score."""
    answer = "\n".join(c["text"] for c in claims.values())
    options = {"claims": [c["text"] for c in claims.values()]}
    if diagnostics is not None:
        checks = []
        diagnostics.append({"claim_ids": list(claims), "statements": checks})
        options["diagnostics"] = checks
    metrics = ragas_evaluator.evaluate_metrics(question, answer, list(cited(claims, passages).values()),
                                              **options)
    errors = [m for m in metrics.values() if m.get("status") != "ok"]
    if len(claims) > 1 and errors and all(m.get("error_type") == "OverflowError" for m in errors):
        # A successful sibling metric is still binding, even when the other needs splitting.
        completed = {k: v for k, v in metrics.items() if v.get("status") == "ok"}
        if completed:
            yield {"claim_ids": list(claims), "metrics": completed, "split": True}
        items = list(claims.items())
        mid = len(items) // 2
        for half in (items[:mid], items[mid:]):
            yield from score_groups(question, dict(half), passages, diagnostics)
    else:
        yield {"claim_ids": list(claims), "metrics": metrics}


def minimum_scores(groups: list) -> dict:
    if not groups:
        return ragas_evaluator.skipped("No factual answer to score.")
    result = {}
    for key in ragas_evaluator.METRICS:
        values = [g["metrics"][key] for g in groups if not g.get("split") or key in g["metrics"]]
        lower = 0 if key == "faithfulness" else -1
        for value in values:
            score = value.get("score")
            if value.get("status") != "ok":
                result[key] = value
                break
            if type(score) not in (int, float) or not lower <= score <= 1:
                result[key] = {"status": "error", "score": None, "reason": "Invalid batch score."}
                break
        else:
            result[key] = min(values, key=lambda value: value["score"])
    return result


# Same wording, period and basis, different stated monetary amount. Keep entity and
# qualification text in the key to avoid comparing forecasts with historical results.
_AMOUNT = re.compile(r"(?<!\w)([A-Z]{3}|[$€£¥])\s*([+\-−]?\d[\d,.]*\d|\d)(?:\s+(thousand|million|billion)s?)?\b")


def conflicts(inputs: dict) -> list[int]:
    seen, flagged = {}, set()
    for i, claim in inputs.items():
        text = " ".join(claim["text"].split())
        for match in _AMOUNT.finditer(text):
            key = (text[:match.start()] + "<amount>" + text[match.end():]).casefold()
            value = match.groups()
            previous, first = seen.setdefault(key, (value, i))
            if previous != value:
                flagged.update((first, i))
    return sorted(flagged)
