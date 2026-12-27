"""Streamlit form tests with no external operations."""
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

import config
import llm.gemini
import orchestrator
import rag.retriever
from agents.analysis_agent import Statement
from llm.gemini import OutputError, ProviderError
from orchestrator import Report


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INDEX", tmp_path)
    (tmp_path / "chroma.sqlite3").touch()
    monkeypatch.setattr(config, "load_settings", lambda: config.Settings(google_api_key="fixture"))
    index = Mock()
    index.store.get.return_value = {"ids": ["chunk"]}
    monkeypatch.setattr(rag.retriever, "open_index", Mock(return_value=index))
    monkeypatch.setattr(llm.gemini, "create_model", Mock())
    run = Mock(return_value=Report("What is soil bulk density?", status="complete", items=[
        Statement(kind="finding", text="Reviewed response", sources=["D1"])]))
    monkeypatch.setattr(orchestrator, "run_research", run)
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception and not app.error
    assert [field.label for field in app.text_input] == ["Crop (optional)"]
    return app, run


def submit(app):
    next(b for b in app.button if b.label == "Run research").click().run()
    assert not app.exception


def test_consent_and_dedup(workspace):
    app, run = workspace
    app.text_area[0].set_value("What is soil bulk density?")
    submit(app)
    assert app.error and not run.called
    app.checkbox[0].check()
    submit(app)
    assert any(t.value == "Reviewed response" for t in app.text)
    submit(app)
    assert run.call_count == 1


def test_abstention_can_be_retried(workspace):
    app, run = workspace
    run.side_effect = [Report("Question"), run.return_value]
    app.text_area[0].set_value("What is reference evapotranspiration?")
    app.checkbox[0].check()
    submit(app)
    submit(app)
    assert run.call_count == 2
    assert any(t.value == "Reviewed response" for t in app.text)


@pytest.mark.parametrize("error, label", [(ProviderError("quota"), "Provider failure"),
                                          (OutputError("schema"), "Structured output failure")])
def test_no_old_result_on_error(workspace, error, label):
    app, run = workspace
    app.text_area[0].set_value("First")
    app.checkbox[0].check()
    submit(app)
    run.side_effect = error
    app.text_area[0].set_value("Second")
    submit(app)
    assert label in app.error[0].value
    assert not any(t.value == "Reviewed response" for t in app.text)
