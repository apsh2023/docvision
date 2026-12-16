"""Local Streamlit front end. One pipeline per browser session."""
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from src.dashboard import TITLES, observation, presentation, topic
from src.document_classifier import DOCUMENT_TYPES
from src.pipeline import DocumentPipeline

DECISIONS = {
    "verified": ("success", "Supported by cited evidence"),
    "verified_partial": ("success", "Partially supported · Only supported findings are shown"),
    "limited_evidence": ("warning", "Insufficient evidence in the selected passages. Other passages may contain the answer."),
    "abstained": ("info", "Insufficient evidence to answer from the reviewed passages."),
    "unsupported": ("error", "Unsupported answer · Withheld"),
    "needs_review": ("warning", "Further review needed · Answer withheld"),
    "validation_failed": ("error", "Source validation failed · Answer withheld"),
    "retrieval_failed": ("error", "Evidence retrieval failed"),
    "inference_failed": ("error", "Model inference failed"),
    "evaluation_failed": ("error", "Evidence evaluation failed · Answer withheld"),
    "session_failed": ("error", "Document session expired. Upload the PDF again."),
    "invalid_request": ("warning", "Invalid request"),
}


def label(value: str) -> str:
    return value.replace("_", " ").capitalize()


def messages(items: list[str], title: str) -> None:
    if items:
        with st.expander(f"{title} ({len(items)})"):
            for item in items:
                st.text(item)


def prepare(upload: UploadedFile, override: str | None = None) -> None:
    """Keep the parser's temporary copy only for the duration of preparation."""
    state = st.session_state
    state.results = {}
    state.pipeline.clear()
    with st.spinner("Reading pages and identifying the document type…"):
        try:
            # The existing PDF parsers require a path. Never accept a client path.
            name = Path(upload.name).name
            if not name.lower().endswith(".pdf") or ":" in name or Path(name).is_reserved():
                raise ValueError
            with TemporaryDirectory() as folder:
                path = Path(folder) / name
                path.write_bytes(upload.getbuffer())
                state.info = state.pipeline.prepare(path, override=override)
        except (ValueError, OSError):
            state.pipeline.clear()
            state.info = {"status": "error", "error": "Check the PDF filename and local temporary storage."}


def document_panel() -> bool:
    """Reset document-bound widgets and results whenever the upload changes."""
    state = st.session_state
    st.subheader("Document")
    upload = st.file_uploader("Upload one PDF", type=["pdf"])
    identity = upload.file_id if upload is not None else None
    if identity != state.get("upload_id") or (upload is not None and "info" not in state):
        state.pipeline.clear()
        for key in ("info", "results"):
            state.pop(key, None)
        if upload is not None:
            prepare(upload)
            if state.info["status"] == "ready" and state.get("next_trace", False):
                state["trace_" + state.info["session_id"]] = True
        state.upload_id = identity
    if upload is None:
        with st.expander("Analysis diagnostics · Optional"):
            st.checkbox("Capture details starting with the next upload", key="next_trace")
            st.caption("Includes the automatic executive summary. Session only.")
        return False
    info = state.info
    if info["status"] != "ready":
        st.error("PDF processing failed")
        st.text(info["error"])
        if st.button("Retry preparation"):
            prepare(upload)
            st.rerun()
        return False

    st.success("Document prepared")
    st.text(info["document_name"])
    pages = info["page_count"]
    st.caption(f"{pages} {'page' if pages == 1 else 'pages'}  ·  {info['preparation_seconds']:.1f} s")
    classification = info["classification"]
    current = classification["document_type"]
    st.caption(f"{label(classification['source'])} classification · {label(current)}")
    choices = list(DOCUMENT_TYPES)
    selected = st.selectbox("Document type", choices, index=choices.index(current),
                            format_func=label, key="classification_" + info["session_id"])
    if selected != current:
        st.caption("Changing type clears previous results.")
        if st.button("Apply document type"):
            prepare(upload, selected)
            st.rerun()
    messages(info["warnings"], "Document quality")
    return True


def evaluation_details(result: dict) -> None:
    validation = result["validation"]
    review = result["evaluation"]
    with st.expander("Technical evaluation details"):
        info = st.session_state.info
        st.caption(f"{info['parser']} · {info['chunk_count']} source chunks · Preparation {info['preparation_seconds']:.2f} s")
        st.text(info["classification"]["explanation"])
        st.text(f"Agent A · {label(result['mode'])} · {result['verification_status']}")
        st.caption("All eligible passages considered" if result["mode"] == "summary"
                   else "Hybrid retrieval · Up to three passages per search")
        st.caption(f"Analysis and review · {result['processing_seconds']:.2f} s")
        if result["error"]:
            st.text(result["error"])
        st.markdown("**Python source validation**")
        if validation:
            st.text("Passed" if validation["valid"] else "Failed")
            if "sources_checked" in validation:
                st.caption(f"References checked · {validation['sources_checked']}")
            for error in validation["errors"]:
                st.text(error)
        else:
            st.text("Unavailable")
        st.markdown("**Agent B · Evidence review**")
        if not review:
            st.text("Evaluation unavailable")
            return
        st.text(label(review["status"]))
        if review.get("coverage"):
            st.caption("Coverage · " + label(review["coverage"]))
        for column, key in zip(st.columns(2), ("faithfulness", "answer_relevancy")):
            metric = review.get("metrics", {}).get(key, {})
            value = metric.get("score")
            display = "Not applicable" if metric.get("status") == "not_applicable" else "Unavailable"
            if metric.get("status") == "ok" and type(value) in (float, int):
                display = f"{value:.4f}"
            column.metric("Ragas · " + label(key), display)
            if metric.get("reason"):
                column.text(metric["reason"])
        if result["mode"] != "question":
            st.caption("Relevancy compares a generated question to the broad task. It does not measure completeness.")
        for feedback in review.get("feedback", []):
            st.text(feedback)


def highlights(rows: list) -> None:
    """Show explicit figures with their own periods and matching units only."""
    series = {}
    cards = []
    for index, (text, *_) in enumerate(rows, 1):
        point = observation(text)
        if not point:
            continue
        name, year, currency, number, scale = point
        cards.append((name, year, currency, number, scale, index))
        series.setdefault((name, currency, scale), []).append((year, number))
    for start in range(0, len(cards), 3):
        for col, (name, year, currency, number, scale, index) in zip(st.columns(3), cards[start:start+3]):
            with col.container(border=True):
                st.caption(f"{name} · {year}")
                st.subheader(f"{currency} {number} {scale}")
                st.caption(f"Source {index}")
    for (name, currency, scale), values in series.items():
        if len(values) >= 2 and len(dict(values)) == len(values):
            st.caption(f"{name} · {currency} {scale}")
            st.bar_chart({"Year": [year for year, _ in sorted(values)],
                          name: [float(value) for _, value in sorted(values)]},
                         x="Year", y=name, color="#08796D", height=210)


def findings(claims: list, mode: str) -> None:
    rows = [presentation(claim) for claim in claims]
    kind = st.session_state.info["classification"]["document_type"]
    with st.container(key="identity"):
        for notice in dict.fromkeys(row[3] for row in rows if row[3]):
            st.text(notice)
    groups = {}
    names = {row[1] for row in rows if row[1]}
    periods = {row[2] for row in rows if row[2]}
    if mode == "question" and (names or periods):
        st.text(" | ".join(sorted(names | periods)))
    if mode != "question":
        if len(names) == 1:
            with st.container(key="company"):
                st.text(next(iter(names)))
        if len(periods) == 1:
            st.text("Reporting period · " + next(iter(periods)))
        if len(names) <= 1:
            highlights(rows)
    for i, (text, name, period, _) in enumerate(rows, 1):
        heading = "Answer" if mode == "question" else topic(text, kind)
        if len(names) > 1 or len(periods) > 1:
            text = claims[i - 1]["text"]
        groups.setdefault(heading, []).append((i, text))
    featured = ["Executive summary", TITLES.get(kind), "Financial information"]
    for heading in dict.fromkeys([*featured, *groups]):
        if heading not in groups:
            continue
        with st.container(border=True):
            st.markdown(f"**{heading}**")
            for i, text in groups[heading]:
                st.text(text)
                sources = claims[i - 1]["sources"]
                pages = ", ".join(dict.fromkeys(str(s["page_number"]) for s in sources))
                with st.expander(f"Source {i} · Page {pages}"):
                    for source in sources:
                        st.caption(f"Page {source['page_number']}")
                        st.code(source["quote"], language=None, wrap_lines=True)


def show_result(result: dict, question: str) -> None:
    if question:
        st.text(question)
    decision = result["verification_status"]
    style, message = DECISIONS.get(decision, ("error", "Unable to verify · Answer withheld"))
    if style == "success" and not result["verified"]:
        style, message = "error", "Unable to verify · Answer withheld"
    getattr(st, style)(message)
    review = result["evaluation"] or {}
    if "Review context too large." in review.get("feedback", []):
        st.info("There was too much evidence to verify in one review. Try a focused question about a specific topic.")
    if review.get("coverage") == "limited":
        st.warning("Limited coverage · Other passages may contain additional information.")
    elif style == "success":
        st.caption("Support applies to individual findings. This review may omit material information.")
    if style == "success":
        findings(result["claims"], result["mode"])
    if result["missing_information"]:
        st.markdown("**For further investigation**")
        for item in result["missing_information"]:
            st.text(item)
    messages([w for w in result["warnings"] if w not in st.session_state.info["warnings"]],
             "Review notes")
    evaluation_details(result)
    if "diagnostics" in result:
        with st.expander("Analysis trace · Unverified candidates"):
            st.warning("Unverified diagnostic content only. Rejected claims are not answers.")
            st.caption("Passage IDs restart per search or selection batch. Claim IDs refer to the final candidate list. "
                       "Ragas checks the candidate text. Reviewer reasons are model-generated.")
            st.json(result["diagnostics"], expanded=2)
            review = result["evaluation"] or {}
            st.json({"rejected_claim_ids": review.get("flagged_claims"),
                     "review_feedback": review.get("feedback"),
                     "python_validation": result["validation"], "agent_b": result["evaluation"],
                     "final_decision": result["verification_status"], "released": result["verified"]})


def workspace() -> None:
    state = st.session_state
    sid = state.info["session_id"]
    kind = state.info["classification"]["document_type"]
    st.title(label(kind) if kind != "unknown" else "Investment overview")
    if state.info.get("banner"):
        notice, masthead = state.info["banner"]
        st.text(masthead)
        st.caption(notice)
    choices = {"Overview": "summary", "Key information": "key_information",
               "Ask about this company": "question"}
    choice = st.segmented_control("View", list(choices), default="Overview",
                                  key="view_" + sid, label_visibility="collapsed")
    mode = choices.get(choice, "summary")
    question = ""
    with st.expander("Analysis diagnostics · Optional"):
        enabled = st.checkbox("Capture details for new analyses", key="trace_" + sid)
        st.caption("Session only. Turning this off clears all captured traces for this document.")
        if not enabled:
            for previous, _ in state.results.values():
                previous.pop("diagnostics", None)
        elif mode in state.results and "diagnostics" not in state.results[mode][0]:
            st.caption("This result has no trace. A new run may produce a different result.")
    options = {"diagnostics": True} if enabled else {}
    if mode == "question":
        with st.form("ask_" + sid):
            question = st.text_input("Ask about this company", key="question_" + sid,
                                     placeholder="Enter a question about this document").strip()
            run = st.form_submit_button("Get answer", type="primary")
        if run and not question:
            state.results.pop(mode, None)
            st.warning("Enter a question first.")
            return
    else:
        if mode == "summary":
            st.subheader("Executive summary")
        else:
            st.caption("Run a focused search for key facts, financial information and risks.")
        run = mode == "summary" and mode not in state.results
        if mode == "key_information" and mode not in state.results:
            run = st.button("Extract key information", type="primary")
        if enabled and mode in state.results:
            run = st.button("Run again with diagnostics")
        elif mode in state.results and not state.results[mode][0]["verified"]:
            run = st.button("Try again")
    if run:
        with st.spinner("Reviewing the document and checking citations. This can take a few minutes…",
                        show_time=True):
            result = state.pipeline.analyze(session_id=sid, mode=mode, question=question, **options)
            state.results[mode] = (result, question)
    if mode in state.results:
        show_result(*state.results[mode])


def main() -> None:
    st.set_page_config(page_title="DocVision | Investment intelligence", page_icon=":material/description:",
                       layout="wide", initial_sidebar_state="expanded")
    st.html("""<style>
    .stMainBlockContainer {max-width: 1080px; padding-top: 3.5rem;}
    .st-key-company [data-testid="stText"] {font-size:1.35rem; font-weight:650;}
    .st-key-identity [data-testid="stText"] {font-size:.8rem; color:#526575;}
    [data-testid="stMetricValue"] {font-size:1.4rem;}
    h1, h2, h3 {letter-spacing: -.03em}
    .brand {font: bold 26px sans-serif; letter-spacing:-1px; margin-bottom:12px}
    .brand span {color:#08796D}
    .eyebrow {color:#08796D; font:bold 12px sans-serif; letter-spacing:.14em}
    </style>""")
    state = st.session_state
    if "pipeline" not in state:
        state.pipeline = DocumentPipeline()
    with st.sidebar:
        st.html('<div class="brand">Doc<span>Vision</span></div>')
        ready = document_panel()
        st.divider()
        st.caption("Local processing · Remove the PDF to clear this workspace. Changing files resets all results.")
    st.html('<div class="eyebrow">DOCVISION &nbsp; / &nbsp; INVESTMENT INTELLIGENCE</div>')

    if not ready:
        st.title("Investment document intelligence")
        st.write("Upload a PDF in the sidebar. Your executive summary will appear here after the evidence is checked.")
        for col, (icon, name, detail) in zip(st.columns(3), [
            ("forum", "Ask about this company", "Trace answers to original quotations and page numbers."),
            ("article", "Summary", "Review the main findings across the document."),
            ("list_alt", "Key information", "Identify important facts and gaps in the evidence."),
        ]):
            with col.container(border=True):
                st.markdown(f":material/{icon}: **{name}**")
                st.write(detail)
        st.caption("Supported documents · " + " · ".join(label(t) for t in DOCUMENT_TYPES if t != "unknown"))
        return

    workspace()


if __name__ == "__main__":
    main()
