"""Draft individual statements grounded in the retrieved literature."""
from typing import Literal

from pydantic import BaseModel, Field

from llm.gemini import ask


class Statement(BaseModel):
    kind: Literal["finding", "recommendation"]
    text: str = Field(min_length=1, max_length=450)
    sources: list[str] = Field(min_length=1, max_length=5)


class Draft(BaseModel):
    items: list[Statement] = Field(max_length=5)


def analyze(model, question, documents):
    return ask(model, Draft, """
    Answer only from the supplied literature. Give up to five concise statements,
    one finding or recommendation per item. Cite directly supporting document IDs.
    Never infer current conditions or personal measurements from general publications.
    Give supported parts when possible. Return an empty items list if none apply.
    """, question=question, documents=documents)
