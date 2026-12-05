"""Document ingestion package for Sovereign AI Workbench."""

from backend.document.extractor import (
    DocumentExtractor,
    ExtractedChunk,
    chunk_text,
)

__all__ = ["DocumentExtractor", "ExtractedChunk", "chunk_text"]
