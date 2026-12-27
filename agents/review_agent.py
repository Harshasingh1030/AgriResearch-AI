"""Review the draft against raw evidence, then enforce exact item coverage in Python."""
from typing import Literal

from pydantic import BaseModel, Field

from llm.gemini import OutputError, ask


class Judgment(BaseModel):
    item: int
    status: Literal["supported", "partial", "unsupported", "contradicted"]


class Review(BaseModel):
    judgments: list[Judgment] = Field(max_length=5)
    fully_answers: bool


def review(model, question, documents, items):
    numbered = {i: item.model_dump() for i, item in enumerate(items, 1)}
    result = ask(model, Review, """
    Return one judgment per numbered statement. Mark supported only when its cited
    passages substantiate the whole statement, every citation contributes, no supplied
    passage contradicts it and it addresses the question. Reject unsupported advice
    and extrapolated measurements. Set fully_answers if supported items cover what
    was asked. Do not require extra background.
    """, question=question, documents=documents, items=numbered)
    if sorted(j.item for j in result.judgments) != list(numbered):
        raise OutputError("Review omitted, repeated or invented an item number.")
    return sorted(result.judgments, key=lambda j: j.item), result.fully_answers
