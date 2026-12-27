"""Persistent, cosine-based LangChain retrieval."""
from pathlib import Path

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langsmith import tracing_context

from config import Settings
from rag.chunking import make_chunks
from rag.document_loader import load_pdf
from rag.embeddings import BgeEmbeddings
from schemas.evidence import EvidenceChunk, Match


class EvidenceRetriever(BaseRetriever):
    store: Chroma
    settings: Settings

    def ingest(self, root: Path, relative: str, **metadata) -> int:
        filename, doc_id, pages = load_pdf(root, relative)
        chunks = make_chunks(filename, doc_id, pages, self.settings, **metadata)
        stored = set(self.store.get(where={"document_id": doc_id}, include=[])["ids"])
        if stored.difference(c.chunk_id for c in chunks):
            raise ValueError("Chunking changed. Use a fresh index to avoid mixed versions.")
        missing = [c for c in chunks if c.chunk_id not in stored]
        for start in range(0, len(missing), 64):
            batch = missing[start:start + 64]
            self.store.add_texts(
                texts=[c.text for c in batch], ids=[c.chunk_id for c in batch],
                metadatas=[c.model_dump(mode="json", exclude_none=True, exclude={"text"})
                           for c in batch],
            )
        return len(missing)

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        if not query.strip():
            raise ValueError("Empty question")
        if not self.store.get(limit=1, include=[])["ids"]:
            return []
        results = self.store.similarity_search_with_score(
            query.strip(), k=self.settings.retrieval_top_k
        )
        documents = []
        for doc, distance in results:
            similarity = 1.0 - distance
            if similarity >= self.settings.min_similarity:
                doc.metadata["similarity"] = similarity
                documents.append(doc)
        return documents

    def search(self, query: str) -> list[Match]:
        results = []
        with tracing_context(enabled=False):
            documents = self.invoke(query)
        for doc in documents:
            metadata = dict(doc.metadata)
            score = metadata.pop("similarity")
            results.append(Match(
                evidence=EvidenceChunk(text=doc.page_content, **metadata),
                similarity=score,
            ))
        return results


def open_index(path: Path, settings: Settings, embeddings: Embeddings | None = None):
    store = Chroma(
        collection_name="agri_bge_small_en_v15_cosine_v1",
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=str(path.resolve()),
        client_settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True,
                                       persist_directory=str(path.resolve())),
        embedding_function=embeddings or BgeEmbeddings(),
    )
    return EvidenceRetriever(store=store, settings=settings)

