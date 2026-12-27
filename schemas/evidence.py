"""Validated records for local retrieval and extractive answers."""
from datetime import datetime

from pydantic import BaseModel, Field, HttpUrl, PositiveInt


class EvidenceChunk(BaseModel):
    document_id: str
    chunk_id: str
    file_name: str
    title: str | None = None
    author: str | None = None
    publication_year: int | None = Field(None, ge=1, le=9999)
    source_url: HttpUrl | None = None
    document_type: str = "pdf"
    page_number: PositiveInt
    start_index: int = Field(ge=0)
    ingested_at: datetime
    content_hash: str
    text: str = Field(min_length=1)


class Match(BaseModel):
    evidence: EvidenceChunk
    similarity: float
