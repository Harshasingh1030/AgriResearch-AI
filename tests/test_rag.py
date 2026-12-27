"""Synthetic text only. No production index, documents or network calls."""
import json
import os
import subprocess
import sys

import pytest
from langchain_core.documents import Document
from pypdf import PdfWriter

from config import load_settings
from rag.chunking import make_chunks
from rag.document_loader import load_pdf


@pytest.mark.parametrize("name", ["../outside.pdf", "file.txt", "https://example.org/x.pdf"])
def test_reject_path(tmp_path, name):
    root = tmp_path / "kb"
    root.mkdir()
    (tmp_path / "outside.pdf").touch()
    with pytest.raises(ValueError, match="relative|inside"):
        load_pdf(root, name)


def test_broken_and_blank(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"%PDF-1.7 broken")
    with pytest.raises(ValueError, match="Cannot read"):
        load_pdf(tmp_path, path.name)
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(path)
    with pytest.raises(ValueError, match="OCR"):
        load_pdf(tmp_path, path.name)


def test_overlap_and_offsets(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "60")
    monkeypatch.setenv("CHUNK_OVERLAP", "60")
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        load_settings(tmp_path / ".env")
    monkeypatch.setenv("CHUNK_OVERLAP", "10")
    text = "abcdefghi " * 30
    chunks = make_chunks("sample.pdf", "doc", [Document(page_content=text)],
                         load_settings(tmp_path / ".env"))
    assert len(chunks) > 1 and len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(len(c.text) <= 60 and text.startswith(c.text, c.start_index) for c in chunks)


def test_restart_bge_chroma(tmp_path, pdf):
    def cli(*args):
        script = ("from pathlib import Path; import rag.__main__ as app; "
                  f"app.ROOT=Path({str(tmp_path)!r}); app.main()")
        env = dict(os.environ, HF_HUB_OFFLINE="1", RETRIEVAL_TOP_K="1",
                   MIN_SIMILARITY="0.62", CHUNK_SIZE="800", CHUNK_OVERLAP="120")
        return subprocess.check_output([sys.executable, "-c", script, *args],
                                       env=env, text=True, timeout=180).strip()

    query = "How does plot Delta supply water to rice?"
    assert cli("search", query) == "Insufficient evidence."
    assert cli("ingest", pdf.name) == "New chunks: 2"
    pdf.rename(pdf.with_name("copy.pdf"))
    assert cli("ingest", "copy.pdf") == "New chunks: 0"
    matches = json.loads(cli("search", query))
    assert len(matches) == 1
    chunk = matches[0]["evidence"]
    assert chunk["page_number"] == 2 and chunk["title"] == "Synthetic retrieval fixture"
    assert chunk["publication_year"] is None and chunk["source_url"] is None
    assert cli("search", "What is the orbital period of Neptune?") == "Insufficient evidence."
