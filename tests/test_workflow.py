"""Real LangChain structured parsing with scripted Google SDK responses. No network."""
import json
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from google.genai import types
from google.genai.models import Models
from pydantic import SecretStr

from config import Settings
from llm.gemini import OutputError, ProviderError, create_model
from orchestrator import run_research
from schemas.evidence import EvidenceChunk, Match

QUESTION = "How is soil bulk density calculated?"
PLAN = {"alternative": "dry soil mass and pore volume"}
FACT = {"kind": "finding", "text": "Divide dry mass by total volume.", "sources": ["D1"]}
DRAFT = {"items": [FACT]}
OK = {"item": 1, "status": "supported"}
PASS = {"judgments": [OK], "fully_answers": True}


def passage(key="abc"):
    return Match(similarity=0.8, evidence=EvidenceChunk(
        file_name="fixture.pdf", page_number=1, document_id="doc", chunk_id=key,
        content_hash="fixture", start_index=0, ingested_at=datetime.now(timezone.utc),
        text="Soil bulk density is dry mass divided by total volume."))


@pytest.fixture
def index():
    return Mock(**{"search.return_value": [passage()]})


@pytest.fixture
def script(monkeypatch):
    def setup(*responses):
        responses = iter(responses)

        def generate(self, **kwargs):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            finish = "MAX_TOKENS" if response == "truncated" else "STOP"
            text = response if isinstance(response, str) else json.dumps(response)
            return types.GenerateContentResponse(
                candidates=[types.Candidate(finish_reason=finish, content=types.Content(
                    role="model", parts=[types.Part(text=text)]))],
                model_version="gemini-3.5-flash-lite")

        monkeypatch.setattr(Models, "generate_content", generate)
        return create_model(Settings(google_api_key=SecretStr("fixture")))
    return setup


def test_supported(index, script):
    result = run_research(QUESTION, script(PLAN, DRAFT, PASS), index)
    assert result.status == "complete" and len(result.searches) == 1
    assert result.passages[result.items[0].sources[0]].chunk_id == "abc"


@pytest.mark.parametrize("status", ["partial", "unsupported", "contradicted"])
def test_partial(index, script, status):
    extra = dict(FACT, text="Always apply more water.", kind="recommendation")
    review = dict(judgments=[OK, dict(OK, item=2, status=status)], fully_answers=False)
    report = run_research(QUESTION, script(PLAN, {"items": [FACT, extra]}, review), index)
    assert report.status == "partial" and report.limitations
    assert [x.text for x in report.items] == [FACT["text"]]
    assert "Always apply" not in str(report)


@pytest.mark.parametrize("bad", ["not JSON", "truncated", json.dumps(PASS)[:-1], {}, dict(PASS, judgments=[]),
                                  dict(PASS, judgments=[OK, OK]), dict(PASS, judgments=[dict(OK, item=9)])])
def test_incomplete_review_blocks_release(index, script, bad):
    with pytest.raises(OutputError):
        run_research(QUESTION, script(PLAN, DRAFT, bad), index)


def test_provider_failure(index, script):
    with pytest.raises(ProviderError) as error:
        run_research(QUESTION, script(PLAN, DRAFT, RuntimeError("private")), index)
    assert "private" not in str(error.value)


def test_retry_only_unavailable(index, script, monkeypatch):
    from google.genai.errors import ClientError, ServerError
    delay = Mock()
    monkeypatch.setattr("llm.gemini.time", Mock(sleep=delay))
    unavailable = ServerError(503, {"error": {"status": "UNAVAILABLE"}})
    result = run_research(QUESTION, script(PLAN, DRAFT, unavailable, PASS), index)
    assert result.status == "complete" and len(result.searches) == 1
    delay.assert_called_once_with(10)
    delay.reset_mock()
    quota = ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(ProviderError, match="429"):
        run_research(QUESTION, script(quota), index)
    delay.assert_not_called()
    with pytest.raises(ProviderError, match="503"):
        run_research(QUESTION, script(unavailable, unavailable), index)
    delay.assert_called_once_with(10)


def test_unanswerable(index, script):
    index.search.return_value = []
    report = run_research("What is my field's soil moisture now?", script(PLAN), index)
    assert report.status == "insufficient_evidence" and not report.items
    assert index.search.call_count == 2


def test_rejected_with_no_new_evidence(index, script):
    reject = dict(PASS, judgments=[dict(OK, status="unsupported")])
    report = run_research(QUESTION, script(PLAN, DRAFT, reject), index)
    assert not report.items and report.status == "insufficient_evidence"
    assert len(report.searches) == 2


def test_second_search(index, script):
    index.search.side_effect = [[], [passage()]]
    report = run_research(QUESTION, script(PLAN, DRAFT, PASS), index)
    assert report.status == "complete" and report.searches == [QUESTION, PLAN["alternative"]]


def test_retry_review_failure(index, script):
    index.search.side_effect = [[passage()], [passage("new")]]
    with pytest.raises(OutputError):
        run_research(QUESTION, script(PLAN, {"items": []}, DRAFT, {}), index)
    assert index.search.call_count == 2


@pytest.mark.parametrize("source", ["D8", "W1"])
def test_invalid_citation(index, script, source):
    with pytest.raises(OutputError):
        run_research(QUESTION, script(PLAN, {"items": [dict(FACT, sources=[source])]}), index)


def test_local_development_index(script, monkeypatch):
    from config import INDEX, load_settings
    from rag.retriever import open_index

    if not (INDEX / "chroma.sqlite3").exists():
        pytest.skip("Local demo index unavailable")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    index = open_index(INDEX, load_settings())
    result = run_research(QUESTION, script(PLAN, DRAFT, PASS), index)
    assert result.passages["D1"].file_name == "density.json"
    assert "dry weight" in result.passages["D1"].text.lower()
    assert result.items[0].sources == ["D1"]
    empty = {"items": []}
    model = script(dict(PLAN, alternative="field-specific soil moisture"), empty, empty)
    result = run_research("What is the exact soil moisture in my field today?", model, index)
    assert result.status == "insufficient_evidence" and not result.items
