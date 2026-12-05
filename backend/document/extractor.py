"""Universal Document Extraction & Chunking for Sovereign AI Workbench.

Supports multi-format parsing:
- PDF (via PyMuPDF / fitz) with automatic OCR fallback (pytesseract) for scanned pages.
- Word (via python-docx) extracting paragraphs and structured tables.
- Excel (via openpyxl) extracting sheets and row tables.
- Code / Text files (txt, md, py, json, yaml, csv).
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import docx
import openpyxl
from PIL import Image
import pymupdf
import pytesseract
from pydantic import BaseModel, Field

from backend.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)


class ExtractedChunk(BaseModel):
    """Represents a text chunk prepared for embedding."""

    content: str = Field(..., description="Text content of the chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Provenance metadata")


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    base_metadata: Optional[Dict[str, Any]] = None,
) -> List[ExtractedChunk]:
    """Split text into overlapping character chunks with provenance metadata."""
    if not text:
        return []

    clean_text = text.strip()
    if not clean_text:
        return []

    chunks: List[ExtractedChunk] = []
    base_meta = base_metadata or {}
    total_len = len(clean_text)

    if total_len <= chunk_size:
        meta = dict(base_meta)
        meta["chunk_index"] = 0
        meta["char_start"] = 0
        meta["char_end"] = total_len
        return [ExtractedChunk(content=clean_text, metadata=meta)]

    start = 0
    chunk_idx = 0
    step = chunk_size - overlap
    if step <= 0:
        step = chunk_size // 2 or 1

    while start < total_len:
        end = min(start + chunk_size, total_len)

        # Try to break on whitespace if not at end
        if end < total_len:
            space_pos = clean_text.rfind(" ", start + (chunk_size // 2), end)
            if space_pos != -1:
                end = space_pos

        chunk_str = clean_text[start:end].strip()
        if chunk_str:
            meta = dict(base_meta)
            meta["chunk_index"] = chunk_idx
            meta["char_start"] = start
            meta["char_end"] = end
            chunks.append(ExtractedChunk(content=chunk_str, metadata=meta))
            chunk_idx += 1

        start += step

    return chunks


class DocumentExtractor:
    """Universal parser for extracting text and tabular data from diverse document formats."""

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".docx",
        ".xlsx",
        ".xlsm",
        ".txt",
        ".md",
        ".py",
        ".json",
        ".yaml",
        ".yml",
        ".csv",
    }

    def __init__(self, enable_ocr: bool = True) -> None:
        self.enable_ocr = enable_ocr

    def extract_file(self, file_path: str | Path) -> List[Dict[str, Any]]:
        """Extract sections/pages from file based on extension.

        Returns:
            List of dicts: [{"content": str, "metadata": dict}]
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Document file not found: {path}")

        ext = path.suffix.lower()

        if ext == ".pdf":
            return self._extract_pdf(path)
        elif ext == ".docx":
            return self._extract_docx(path)
        elif ext in (".xlsx", ".xlsm"):
            return self._extract_excel(path)
        elif ext in (".txt", ".md", ".py", ".json", ".yaml", ".yml", ".csv"):
            return self._extract_plaintext(path)
        else:
            # Attempt plain text reading as fallback
            return self._extract_plaintext(path)

    def extract_and_chunk(
        self,
        file_path: str | Path,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> List[ExtractedChunk]:
        """Extract document contents and split into indexed chunks."""
        sections = self.extract_file(file_path)
        all_chunks: List[ExtractedChunk] = []

        for sec in sections:
            content = sec.get("content", "")
            meta = sec.get("metadata", {})
            chunks = chunk_text(content, chunk_size=chunk_size, overlap=overlap, base_metadata=meta)
            all_chunks.extend(chunks)

        return all_chunks

    def ingest_into_vector_store(
        self,
        file_path: str | Path,
        vector_store: VectorStore,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> List[str]:
        """Convenience method to extract, chunk, and index a document into ChromaDB."""
        chunks = self.extract_and_chunk(file_path, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            logger.warning("No text extracted from document: %s", file_path)
            return []

        docs = [c.content for c in chunks]
        metas = [c.metadata for c in chunks]
        return vector_store.add_documents(documents=docs, metadatas=metas)

    def _extract_pdf(self, path: Path) -> List[Dict[str, Any]]:
        """Extract text from PDF with OCR fallback for scanned pages."""
        sections: List[Dict[str, Any]] = []
        doc = pymupdf.open(path)

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text().strip()

            # If page text is negligible and OCR is enabled, attempt OCR on page render
            if len(text) < 20 and self.enable_ocr:
                try:
                    pix = page.get_pixmap(dpi=150)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_text = pytesseract.image_to_string(img).strip()
                    if ocr_text:
                        text = f"[OCR Extracted]\n{ocr_text}"
                except Exception as ocr_err:
                    logger.debug("OCR failed on PDF page %d: %s", page_num + 1, ocr_err)

            if text:
                sections.append(
                    {
                        "content": text,
                        "metadata": {
                            "source": path.name,
                            "file_path": str(path),
                            "file_type": "pdf",
                            "page": page_num + 1,
                        },
                    }
                )

        doc.close()
        return sections

    def _extract_docx(self, path: Path) -> List[Dict[str, Any]]:
        """Extract paragraphs and tables from Word (.docx) documents."""
        sections: List[Dict[str, Any]] = []
        doc = docx.Document(str(path))

        # 1. Paragraphs
        paragraphs_text = []
        for p in doc.paragraphs:
            txt = p.text.strip()
            if txt:
                paragraphs_text.append(txt)

        if paragraphs_text:
            sections.append(
                {
                    "content": "\n\n".join(paragraphs_text),
                    "metadata": {
                        "source": path.name,
                        "file_path": str(path),
                        "file_type": "docx",
                        "section": "paragraphs",
                    },
                }
            )

        # 2. Structured Tables
        for t_idx, table in enumerate(doc.tables):
            table_rows = []
            for row in table.rows:
                row_cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                table_rows.append(" | ".join(row_cells))

            if table_rows:
                table_content = "\n".join(table_rows)
                sections.append(
                    {
                        "content": f"[Table {t_idx + 1}]\n{table_content}",
                        "metadata": {
                            "source": path.name,
                            "file_path": str(path),
                            "file_type": "docx",
                            "section": f"table_{t_idx + 1}",
                        },
                    }
                )

        return sections

    def _extract_excel(self, path: Path) -> List[Dict[str, Any]]:
        """Extract sheets and tabular records from Excel (.xlsx) workbooks."""
        sections: List[Dict[str, Any]] = []
        wb = openpyxl.load_workbook(str(path), data_only=True)

        for sheet_name in wb.sheetnames:
            sheet = wb[sheet_name]
            sheet_rows = []

            for row in sheet.iter_rows(values_only=True):
                # Filter rows that have at least one non-None value
                if any(v is not None for v in row):
                    formatted_row = [str(v).strip() if v is not None else "" for v in row]
                    sheet_rows.append(" | ".join(formatted_row))

            if sheet_rows:
                content = f"[Sheet: {sheet_name}]\n" + "\n".join(sheet_rows)
                sections.append(
                    {
                        "content": content,
                        "metadata": {
                            "source": path.name,
                            "file_path": str(path),
                            "file_type": "excel",
                            "sheet": sheet_name,
                        },
                    }
                )

        wb.close()
        return sections

    def _extract_plaintext(self, path: Path) -> List[Dict[str, Any]]:
        """Read standard UTF-8 plaintext / source code files."""
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1", errors="replace")

        return [
            {
                "content": content,
                "metadata": {
                    "source": path.name,
                    "file_path": str(path),
                    "file_type": path.suffix.replace(".", "") or "text",
                },
            }
        ]
