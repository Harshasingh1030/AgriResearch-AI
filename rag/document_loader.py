"""Load one explicitly selected PDF inside the approved directory."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf(root: Path, relative: str):
    if not relative.strip() or Path(relative).drive or Path(relative).root or ":" in relative:
        raise ValueError("Provide a relative PDF path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix.lower() != ".pdf" or not path.is_file():
        raise ValueError("Select an existing PDF inside knowledge_base")
    raw = path.read_bytes()
    if b"%PDF-" not in raw[:1024]:
        raise ValueError("Missing PDF header")
    try:
        pdf = PdfReader(BytesIO(raw))
        metadata = {"title": pdf.metadata.title, "author": pdf.metadata.author} if pdf.metadata else {}
        pages = [Document(page_content=page.extract_text() or "", metadata=metadata)
                 for page in pdf.pages]
    except Exception as exc:
        raise ValueError("Cannot read PDF. Check for corruption or encryption.") from exc
    if not any(page.page_content.strip() for page in pages):
        raise ValueError("No extractable text. OCR may be required.")
    return path.name, sha256(raw).hexdigest(), pages
