"""Read supported local document formats into plain text."""

from pathlib import Path


def read_document(path: str) -> str:
    """Read TXT, Markdown, PDF, or DOCX input, with a clear dependency message."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".txt", ".md"}:
        return source.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install project requirements to read PDF files.") from exc
        reader = PdfReader(str(source))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("Install project requirements to read DOCX files.") from exc
        document = Document(str(source))
        return "\n\n".join(paragraph.text for paragraph in document.paragraphs)
    raise ValueError("Supported input formats are .txt, .md, .pdf, and .docx.")
