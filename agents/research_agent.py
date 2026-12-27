"""Research plans a fallback query and retrieves original, page-linked passages."""
from pydantic import BaseModel, Field

from llm.gemini import ask


class ResearchPlan(BaseModel):
    alternative: str = Field(max_length=300)


def plan(model, question):
    return ask(model, ResearchPlan, """
    Rephrase the question as one short agricultural literature search. Keep its scope
    and use scientific terminology. Return an empty alternative if that would not help.
    """, question=question)


def retrieve(index, query, passages):
    """Keep stable short IDs across attempts. The original IDs stay in the metadata."""
    seen = {p.chunk_id for p in passages.values()}
    before = len(passages)
    for match in index.search(query):
        chunk = match.evidence
        if chunk.chunk_id not in seen:
            passages[f"D{len(passages) + 1}"] = chunk
            seen.add(chunk.chunk_id)
    return len(passages) - before
