"""Streamlit reruns with a controlled pipeline boundary and real upload widgets."""
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest


def app():
    return AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=20).run()


def upload(ui, data=b"first"):
    ui.file_uploader[0].upload("same.pdf", data, "application/pdf").run()
    assert not ui.exception


@pytest.fixture
def workspace():
    with patch("src.pipeline.DocumentPipeline") as factory:
        backend = factory.return_value

        def prepare(path, override=None):
            return dict(status="ready", session_id=path.read_bytes().decode() + (override or ""), document_name=path.name,
                        page_count=2, parser="docling", preparation_seconds=1, warnings=["Layout warning"],
                        chunk_count=3, classification=dict(document_type=override or "annual_report",
                                                          source="manual" if override else "automatic",
                                                          explanation="Document structure"))

        backend.prepare.side_effect = prepare
        backend.analyze.return_value = dict(
            mode="summary", verified=True, verification_status="verified", processing_seconds=2, error=None,
            warnings=[], missing_information=[], validation=dict(valid=True, errors=[], sources_checked=1),
            evaluation=dict(status="supported", metrics={"faithfulness": dict(status="ok", score=1.0)}),
            claims=[dict(text="A finding", sources=[dict(page_number=2, quote="Original *text*")])])
        ui = app()
        upload(ui)
        yield ui, backend


def ask(ui):
    ui.segmented_control[0].set_value("Ask about this company").run()
    ui.text_input[0].input("Test question")
    ui.button[0].click().run()
    assert not ui.exception


def test_reuse_switch_clear_and_cleanup(workspace):
    ui, backend = workspace
    backend.analyze.assert_called_once_with(session_id="first", mode="summary", question="")
    ui.run()
    backend.analyze.assert_called_once()
    ask(ui)
    assert ui.code[0].value == "Original *text*"
    assert any("Page 2" in e.label for e in ui.expander)
    assert [m.value for m in ui.metric] == ["1.0000", "Unavailable"]
    assert not backend.prepare.call_args.args[0].exists()
    ui.segmented_control[0].set_value("Key information").run()
    ui.button[0].click().run()
    backend.analyze.assert_called_with(session_id="first", mode="key_information", question="")
    ui.segmented_control[0].set_value("Overview").run()
    assert backend.analyze.call_count == 3
    backend.prepare.assert_called_once()
    upload(ui, b"second")
    assert set(ui.session_state.results) == {"summary"} and not ui.text_input
    ask(ui)
    assert backend.analyze.call_args.kwargs["session_id"] == "second"
    ui.file_uploader[0].clear().run()
    assert not ui.code and not ui.text_input and not ui.exception
    assert "info" not in ui.session_state


def test_override(workspace):
    ui, backend = workspace
    ask(ui)
    ui.selectbox[0].select("business_plan").run()
    next(b for b in ui.button if b.label == "Apply document type").click().run()
    assert not ui.exception and set(ui.session_state.results) == {"summary"}
    assert backend.prepare.call_args.kwargs["override"] == "business_plan"
    assert ui.selectbox[0].value == "business_plan"


@pytest.mark.parametrize("decision,phrase", [
    ("unsupported", "Unsupported answer"), ("validation_failed", "Source validation failed"),
    ("retrieval_failed", "Evidence retrieval failed"), ("inference_failed", "Model inference failed"),
    ("evaluation_failed", "Evidence evaluation failed"), ("limited_evidence", "Insufficient evidence"),
    ("abstained", "Insufficient evidence"), ("needs_review", "Further review"),
])
def test_withheld(workspace, decision, phrase):
    ui, backend = workspace
    backend.analyze.return_value.update(verified=False, verification_status=decision,
                                        validation=None, evaluation=None)
    ask(ui)
    assert any(phrase in e.value for e in [*ui.warning, *ui.error, *ui.info])
    assert not ui.code and all(t.value != "A finding" for t in ui.text)


def test_partial(workspace):
    ui, backend = workspace
    backend.analyze.return_value.update(verification_status="verified_partial", missing_information=["Gap"])
    ask(ui)
    assert ui.code and any(t.value == "Gap" for t in ui.text)


def test_sessions_and_bad_pdf():
    first, second = app(), app()
    assert first.session_state.pipeline is not second.session_state.pipeline
    upload(first, b"invalid")
    assert first.error and not first.text_input and "info" not in second.session_state


def test_business_presentation_preserves_evidence(workspace):
    ui, backend = workspace
    quote = "DRAFT\n2\nExample Ltd / Annual report 2022\nIncome statement\nRevenue in 2022 was GBP 1.6 million."
    backend.analyze.return_value["claims"] = [
        dict(text=" ".join(quote.split()), sources=[dict(page_number=2, quote=quote)])]
    upload(ui, b"replacement")
    assert ui.code[0].value == quote
    assert "GBP 1.6 million" in [s.value for s in ui.subheader]
    assert any(e.label == "Technical evaluation details" for e in ui.expander)
    assert any(t.value == "Revenue in 2022 was GBP 1.6 million." for t in ui.text)


def test_failed_overview_does_not_repeat(workspace):
    ui, backend = workspace
    backend.analyze.return_value.update(verified=False, verification_status="evaluation_failed")
    upload(ui, b"replacement")
    ui.run()
    assert backend.analyze.call_count == 2
    assert not ui.code and ui.error


@pytest.mark.parametrize("text", [
    "Revenue in 2024 was USD 20 million, subject to adjustment.",
    "Forecast revenue in 2024 was USD 20 million.",
    "Revenue in 2024 was 20 million.",
    "Revenue in 2024 was negative USD 20 million.",
])
def test_ambiguous_values_stay_in_context(text):
    from src.dashboard import observation
    assert observation(text) is None



@pytest.mark.parametrize("currency,expected", [("GBP", 1), ("EUR", 0)])
def test_comparable_chart_only(workspace, currency, expected):
    ui, backend = workspace
    quotes = ["Revenue in 2022 was GBP 1 million.", f"Revenue in 2023 was {currency} 2 million."]
    backend.analyze.return_value["claims"] = [
        dict(text=q, sources=[dict(page_number=1, quote=q)]) for q in quotes]
    upload(ui, b"comparison")
    assert len(ui.get("vega_lite_chart")) == expected


def test_question_diagnostics_are_optional_and_clearable(workspace):
    ui, backend = workspace
    ui.segmented_control[0].set_value("Ask about this company").run()
    assert not ui.checkbox[0].value
    ui.checkbox[0].check().run()
    backend.analyze.return_value = dict(backend.analyze.return_value, verified=False,
                                        verification_status="unsupported", diagnostics={"searches": []})
    ask(ui)
    assert backend.analyze.call_args.kwargs["diagnostics"]
    assert any("Unverified diagnostic" in item.value for item in ui.warning)
    assert not ui.code
    ui.checkbox[0].uncheck().run()
    assert "diagnostics" not in ui.session_state.results["question"][0]
    assert not ui.json
    assert backend.analyze.call_count == 2


def test_optional_trace_across_modes_and_uploads(workspace):
    ui, backend = workspace
    ui.checkbox[0].check().run()
    backend.analyze.assert_called_once()  # Opt-in alone must not replace the original result.
    backend.analyze.side_effect = lambda **kw: dict(backend.analyze.return_value, mode=kw["mode"],
                                                   diagnostics={"selection_batches": []})
    ui.button[0].click().run()
    assert backend.analyze.call_args.kwargs["diagnostics"] and ui.json
    ui.segmented_control[0].set_value("Key information").run()
    ui.button[0].click().run()
    assert backend.analyze.call_args.kwargs["diagnostics"] and ui.json
    ui.checkbox[0].uncheck().run()
    assert not ui.json
    assert all("diagnostics" not in r for r, _ in ui.session_state.results.values())
    ui.checkbox[0].check().run()
    backend.analyze.side_effect = None
    upload(ui, b"other")
    assert not ui.checkbox[0].value and not ui.json


def test_capture_automatic_summary_on_explicit_opt_in(workspace):
    ui, backend = workspace
    ui.file_uploader[0].clear().run()
    ui.checkbox[0].check().run()
    upload(ui, b"fresh")
    backend.analyze.assert_called_with(session_id="fresh", mode="summary", question="", diagnostics=True)
    upload(ui, b"switched")
    backend.analyze.assert_called_with(session_id="switched", mode="summary", question="")
