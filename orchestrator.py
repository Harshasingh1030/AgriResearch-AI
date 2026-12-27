"""One original search and at most one reformulation. Only reviewed items leave here."""
from dataclasses import dataclass, field

from agents.analysis_agent import Statement, analyze
from agents.research_agent import plan, retrieve
from agents.review_agent import review
from llm.gemini import OutputError
from schemas.evidence import EvidenceChunk


@dataclass
class Report:
    question: str
    status: str = "insufficient_evidence"
    items: list[Statement] = field(default_factory=list)
    passages: dict[str, EvidenceChunk] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)


def check_sources(items, documents):
    for item in items:
        if not item.text.strip() or not set(item.sources) <= documents.keys():
            raise OutputError("Draft contained empty text or an unknown citation.")


def run_research(question, model, index, progress=lambda message: None):
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Enter a question up to 2,000 characters.")
    report = Report(question)
    progress("Research · Planning the search")
    queries = [question]
    alternative = plan(model, question).alternative.strip()
    if alternative and alternative.casefold() != question.casefold():
        queries.append(alternative)

    for query in queries:
        report.searches.append(query)
        progress(f"Research · Local search {len(report.searches)}")
        added = retrieve(index, query, report.passages)
        if not added and len(report.searches) > 1:
            break
        if not report.passages:
            continue
        documents = {key: chunk.text for key, chunk in report.passages.items()}
        progress("Analysis · Drafting cited statements")
        draft = analyze(model, question, documents)
        if not draft.items:
            continue
        check_sources(draft.items, documents)
        progress("Review · Checking each statement against its sources")
        judgments, complete = review(model, question, documents, draft.items)
        report.decisions = [f"Item {j.item} · {j.status}" for j in judgments]
        report.items = [item for item, judgment in zip(draft.items, judgments, strict=True)
                        if judgment.status == "supported"]
        if report.items:
            if len(report.items) < len(draft.items):
                report.limitations.append("Review withheld statements without full support.")
            if not complete:
                report.limitations.append("The available evidence answers only part of your question.")
            report.status = "partial" if report.limitations else "complete"
            return report

    report.limitations.append("The available sources could not substantiate an answer to this question.")
    return report
