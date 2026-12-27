"""Preserve page-local excerpts and stable source coordinates."""
from datetime import datetime, timezone
from hashlib import sha256

from langchain_text_splitters import RecursiveCharacterTextSplitter

from schemas.evidence import EvidenceChunk


def make_chunks(filename, doc_id, pages, settings, *, publication_year=None,
                source_url=None, document_type="pdf"):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    timestamp = datetime.now(timezone.utc)
    chunks = []
    for number, page in enumerate(pages, 1):
        text = page.page_content.replace("\r\n", "\n").replace("\x00", "")
        for piece in splitter.create_documents([text]):
            start = piece.metadata["start_index"]
            digest = sha256(piece.page_content.encode()).hexdigest()
            identity = f"{doc_id}:{number}:{start}:{digest}"
            chunks.append(EvidenceChunk(
                document_id=doc_id, chunk_id=sha256(identity.encode()).hexdigest(),
                file_name=filename, title=page.metadata.get("title") or None,
                author=page.metadata.get("author") or None,
                publication_year=publication_year, source_url=source_url,
                document_type=document_type, page_number=number, start_index=start,
                ingested_at=timestamp, content_hash=digest, text=piece.page_content,
            ))
    if not chunks:
        raise ValueError("No usable text chunks")
    return chunks
