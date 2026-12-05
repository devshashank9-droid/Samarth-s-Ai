"""Local Air-Gapped Vector Store for Sovereign AI Workbench.

Integrates ChromaDB with local Ollama embeddings (nomic-embed-text)
to provide 100% offline document embedding, indexing, and similarity retrieval.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.api.models.Collection import Collection
from pydantic import BaseModel, Field

from backend.config.loader import get_config
from backend.models.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    """Structured result item from vector similarity search."""

    id: str = Field(..., description="Document chunk ID")
    content: str = Field(..., description="Document chunk text")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")
    distance: Optional[float] = Field(default=None, description="Cosine distance to query vector")


class VectorStore:
    """Air-gapped vector store using persistent ChromaDB and local Ollama embeddings."""

    DEFAULT_COLLECTION = "sovereign_knowledge_base"
    DEFAULT_EMBED_MODEL = "nomic-embed-text:latest"

    def __init__(
        self,
        persist_directory: Optional[str | Path] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        ollama_client: Optional[OllamaClient] = None,
    ) -> None:
        self.persist_directory = Path(
            persist_directory or "./knowledge_base/chroma_db"
        ).resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name or self.DEFAULT_COLLECTION
        self.embedding_model = embedding_model or self.DEFAULT_EMBED_MODEL
        self.ollama_client = ollama_client or OllamaClient()

        # Initialize persistent ChromaDB client
        self._chroma_client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection: Collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore initialized at %s (collection: %s, embed_model: %s)",
            self.persist_directory,
            self.collection_name,
            self.embedding_model,
        )

    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate vector embeddings for text chunks using local Ollama model."""
        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                # Use raw client embed method which returns batch embeddings
                res = self.ollama_client._raw_client.embed(
                    model=self.embedding_model,
                    input=batch,
                )
                if hasattr(res, "embeddings"):
                    all_embeddings.extend(res.embeddings)
                elif isinstance(res, dict) and "embeddings" in res:
                    all_embeddings.extend(res["embeddings"])
                else:
                    raise ValueError(f"Unexpected response format from Ollama embed: {res}")
            except Exception as e:
                logger.error("Failed to generate local embeddings for batch %d-%d: %s", i, i + len(batch), e)
                raise e

        return all_embeddings

    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """Index text documents/chunks into the persistent ChromaDB collection."""
        if not documents:
            return []

        doc_count = len(documents)
        assigned_ids = ids or [f"doc_{uuid.uuid4().hex[:12]}" for _ in range(doc_count)]
        assigned_metadatas = metadatas or [{} for _ in range(doc_count)]

        # ChromaDB requires metadata values to be primitives (str, int, float, bool)
        sanitized_metadatas = [self._sanitize_metadata(m) for m in assigned_metadatas]

        # Generate embeddings using local nomic-embed-text
        embeddings = self.generate_embeddings(documents)

        self._collection.add(
            ids=assigned_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=sanitized_metadatas,
        )

        logger.info("Indexed %d document chunks into collection '%s'", doc_count, self.collection_name)
        return assigned_ids

    def query_similar(
        self,
        query: str,
        top_k: int = 4,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Perform vector similarity search against the local collection."""
        if self.count() == 0:
            return []

        query_embedding = self.generate_embeddings([query])[0]

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self.count()),
        }
        if where:
            query_kwargs["where"] = where

        results = self._collection.query(**query_kwargs)

        search_results: List[SearchResult] = []
        if results and results.get("documents"):
            ret_docs = results["documents"][0]
            ret_ids = results["ids"][0]
            ret_metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ret_docs)
            ret_dists = results["distances"][0] if results.get("distances") else [None] * len(ret_docs)

            for doc_id, content, meta, dist in zip(ret_ids, ret_docs, ret_metas, ret_dists):
                search_results.append(
                    SearchResult(
                        id=doc_id,
                        content=content,
                        metadata=meta or {},
                        distance=round(dist, 4) if dist is not None else None,
                    )
                )

        return search_results

    def count(self) -> int:
        """Return the number of document chunks indexed in the collection."""
        return self._collection.count()

    def delete_documents(self, ids: List[str]) -> None:
        """Delete specific document chunks by ID."""
        if ids:
            self._collection.delete(ids=ids)

    def reset_collection(self) -> None:
        """Delete and re-create the collection to clear all indexed chunks."""
        self._chroma_client.delete_collection(self.collection_name)
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Reset collection '%s'", self.collection_name)

    def _sanitize_metadata(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure metadata values are valid ChromaDB primitives."""
        sanitized: Dict[str, Any] = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                sanitized[k] = v
            elif v is None:
                sanitized[k] = ""
            else:
                sanitized[k] = str(v)
        return sanitized
