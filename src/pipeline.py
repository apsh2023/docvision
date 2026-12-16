"""One local, sequential DocVision session. No global document cache or automatic export."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from src.agents.analyst_agent import PreparedEvidence, analyze_document
from src.agents.evidence import repeated_banner
from src.agents.reviewer_agent import evaluate_answer
from src.data_ingestion import ingest_pdf
from src.data_processing import process_document
from src.data_storage import StorageError, export_document
from src.document_classifier import MAX_INPUT_BYTES, classify_document
from src.retriever import RetrievalError
from src.validation import validate_response


def _classification_input(evidence: PreparedEvidence, warnings: list) -> dict:
    """Bound only the classification preview, never the evidence used for analysis."""
    data = "\n\n".join(c["text"] for c in evidence.chunks).encode()
    banner = repeated_banner(evidence.document["pages"])
    if banner:
        data = banner[1].encode() + b"\n" + data
    if len(data) > MAX_INPUT_BYTES:
        size = (MAX_INPUT_BYTES - 8) // 5
        offsets = [(len(data) - size) * i // 4 for i in range(5)]
        preview = "\n\n".join(data[i:i+size].decode("utf-8", "ignore") for i in offsets)
        warnings.append("Classification sampled five excerpts. Check the type or use an override.")
    else:
        preview = data.decode()
    return {"pages": [{"cleaned_text": preview}]}


def _decision(candidate: dict, review: dict) -> tuple[str, str]:
    """Fail closed. Only supported, independently validated content can be released."""
    status = candidate["status"]
    if review.get("review_status") != "ok" or review.get("status") == "error":
        return "error", "evaluation_failed"
    if review.get("status") == "unsupported" or review.get("flagged_claims"):
        return "validation_failed", "unsupported"
    if review.get("evidence_for_missing") is not False:
        return "validation_failed", "needs_review"
    if status == "insufficient_information":
        if review["status"] == "abstention_consistent" and review["coverage"] == "all_eligible_chunks":
            return status, "abstained"
        return status, "limited_evidence"

    metrics = review["metrics"]
    for name in ("faithfulness", "answer_relevancy"):
        metric = metrics[name]
        score = metric.get("score")
        if (metric.get("status") != "ok" or type(score) not in (int, float)
                or not (-1 if name == "answer_relevancy" else 0) <= score <= 1):
            return "error", "evaluation_failed"
    expected = "partial" if status == "partial_answer" else "supported"
    if (review["status"] != expected or review.get("flagged_claims") != []
            or review.get("feedback") != [] or metrics["faithfulness"]["score"] != 1
            or metrics["answer_relevancy"]["score"] <= 0):
        return "validation_failed", "needs_review"
    return status, "verified_partial" if status == "partial_answer" else "verified"


class DocumentPipeline:
    """Keep one instance per user session. Each prepare call invalidates the previous handle."""

    def __init__(self):
        self._active = None
        self._metadata = {}

    def clear(self) -> None:
        if self._active is not None:
            self._active.clear()
        self._active = None
        self._metadata = {}

    def prepare(self, path: str | Path, *, override: str | None = None) -> dict:
        """Ingest once. Return the handle required for analysis and explicit exports."""
        start = perf_counter()
        self.clear()
        stage = "ingestion"
        try:
            extracted = ingest_pdf(path)
            stage = "processing"
            document = process_document(extracted)
            stage = "chunking"
            evidence = PreparedEvidence(document, uuid4().hex)
            warnings = document["warnings"] + evidence.warnings
            stage = "classification"
            preview = document if override is not None else _classification_input(evidence, warnings)
            classification = classify_document(preview, override=override)
            if classification["source"] == "error":
                warnings.append(classification["explanation"])
            document["document_type"] = classification["document_type"]
            self._metadata = {
                "banner": repeated_banner(document["pages"]),
                **evidence.scope, "document_name": document["document_name"],
                "page_count": document["page_count"], "parser": document["parser"],
                "chunk_count": len(evidence.original), "classification": classification,
                "warnings": warnings, "preparation_seconds": perf_counter() - start,
            }
            self._active = evidence
            return {"status": "ready", **deepcopy(self._metadata)}
        except Exception as exc:
            self.clear()
            return {"status": "error", "stage": stage, "error": f"{stage} failed ({type(exc).__name__}).",
                    "preparation_seconds": perf_counter() - start}

    def _matches(self, session_id: str) -> bool:
        return self._active is not None and session_id == self._active.scope["session_id"]

    def export(self, format: str, *, session_id: str) -> Path:
        """Explicit opt-in export of the processed document through the local storage module."""
        if not self._matches(session_id):
            raise StorageError("No matching active document.")
        return export_document(self._active.document, format)

    def analyze(self, *, session_id: str, mode: str = "summary", question: str = "",
                diagnostics: bool = False) -> dict:
        """One analysis, validation and review. Withhold failed candidates and raw prompts."""
        start = perf_counter()
        result = {
            "mode": mode, "metadata": {}, "answer": None, "claims": [], "missing_information": [],
            "validation": None, "evaluation": None, "warnings": [], "verified": False,
        }

        def finish(status, decision, error=None):
            result.update(status=status, verification_status=decision, error=error,
                          processing_seconds=perf_counter() - start)
            result["warnings"] = list(dict.fromkeys(result["warnings"]))
            return result

        if not self._matches(session_id):
            return finish("error", "session_failed", "No matching active document.")
        if (mode not in ("summary", "key_information", "question") or not isinstance(question, str)
                or (mode == "question") != bool(question.strip())):
            return finish("error", "invalid_request", "Choose a mode and provide text only for a question.")

        result["metadata"] = deepcopy(self._metadata)
        result["warnings"] = self._metadata["warnings"].copy()
        document = self._active.document
        trace = None
        selections = None
        if diagnostics:
            trace = {"searches": [], "unverified_candidates": {}, "faithfulness_checks": []}
            selections = trace["searches"] if mode == "question" else trace.setdefault("selection_batches", [])
            result["diagnostics"] = trace
        stage = "inference"
        try:
            candidate = analyze_document(document, mode=mode, question=question,
                                         session_id=session_id, prepared=self._active,
                                         diagnostics=selections)
            if isinstance(candidate, dict) and candidate.get("status") == "error":
                return finish("error", "inference_failed", candidate.get("error"))
            if trace is not None and isinstance(candidate, dict):
                trace["candidate_status"] = candidate.get("status")
                if mode != "question":
                    trace["searches"] = candidate.get("retrieval", {}).get("searches", [])
                trace["unverified_candidates"] = dict(enumerate(candidate.get("claims") or [], 1))
            stage = "validation"
            validation = validate_response(document, candidate, session_id=session_id)
            result["validation"] = validation
            if validation["valid"] is not True:
                return finish(validation["status"], "validation_failed", validation["errors"][0])

            result["warnings"].extend(candidate["warnings"])
            result["missing_information"] = candidate["missing_information"]
            stage = "evaluation"
            task = question or ("Summarize the document." if mode == "summary"
                                else "Extract the key information from the document.")
            review = evaluate_answer(document, candidate, question=task, session_id=session_id,
                                     diagnostics=trace["faithfulness_checks"] if trace else None,
                                     review_reasons=trace.setdefault("review_reasons", {}) if trace else None)
            result["evaluation"] = review
            result["warnings"].extend(review.get("warnings", []))
            status, decision = _decision(candidate, review)
            if decision in ("verified", "verified_partial"):
                result["claims"] = candidate["claims"]
                result["answer"] = "\n".join(c["text"] for c in candidate["claims"])
                result["verified"] = True
            if status == "insufficient_information":
                result["warnings"].append("No answer supported by the reviewed evidence. "
                                          "This does not establish absence from the entire document.")
            if status == "error":
                return finish(status, decision, "Evidence evaluation failed. Inspect evaluation details.")
            return finish(status, decision)
        except RetrievalError as exc:
            return finish("error", "retrieval_failed", str(exc))
        except Exception as exc:
            return finish("error", stage + "_failed", f"{stage} failed ({type(exc).__name__}).")
