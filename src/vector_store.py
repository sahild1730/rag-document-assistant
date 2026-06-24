"""
vector_store.py
---------------
Manages the FAISS vector store: building, persisting, loading, and
querying the index.  Each call to build() or add_documents() updates the
index on disk so the state survives page reloads.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from src.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)

DEFAULT_STORE_DIR = "vectorstore"
INDEX_NAME = "faiss_index"


class VectorStore:
    """
    Wraps a FAISS index with load / save helpers and a similarity-search
    interface that returns (Document, score) pairs.
    """

    def __init__(
        self,
        store_dir: str = DEFAULT_STORE_DIR,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._embedding_model = EmbeddingModel(model_name)
        self._index: Optional[FAISS] = None

    # ------------------------------------------------------------------
    # Build / update
    # ------------------------------------------------------------------

    def build(self, documents: List[Document]) -> None:
        """
        Create a new FAISS index from *documents*, replacing any existing one.
        """
        if not documents:
            raise ValueError("Cannot build an index from an empty document list.")

        logger.info("Building FAISS index from %d documents…", len(documents))
        self._index = FAISS.from_documents(
            documents, self._embedding_model.embeddings
        )
        self._save()
        logger.info("FAISS index built and saved.")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add *documents* to an existing index (or create one if none exists).
        """
        if not documents:
            return

        if self._index is None:
            self.load()  # try to load from disk first

        if self._index is None:
            # No existing index – create fresh
            self.build(documents)
        else:
            self._index.add_documents(documents)
            self._save()
            logger.info("Added %d documents to existing FAISS index.", len(documents))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self) -> None:
        if self._index is not None:
            self._index.save_local(str(self.store_dir), index_name=INDEX_NAME)
            logger.debug("FAISS index saved to '%s'.", self.store_dir)

    def load(self) -> bool:
        """
        Load the FAISS index from disk.  Returns True on success, False if
        no saved index is found.
        """
        index_path = self.store_dir / f"{INDEX_NAME}.faiss"
        if not index_path.exists():
            logger.debug("No saved FAISS index found at '%s'.", self.store_dir)
            return False

        try:
            self._index = FAISS.load_local(
                str(self.store_dir),
                self._embedding_model.embeddings,
                index_name=INDEX_NAME,
                allow_dangerous_deserialization=True,
            )
            logger.info("FAISS index loaded from disk.")
            return True
        except Exception as exc:
            logger.error("Failed to load FAISS index: %s", exc)
            return False

    def clear(self) -> None:
        """Delete the persisted index and reset the in-memory instance."""
        self._index = None
        for ext in (".faiss", ".pkl"):
            p = self.store_dir / f"{INDEX_NAME}{ext}"
            if p.exists():
                os.remove(p)
        logger.info("FAISS index cleared.")

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def similarity_search(
        self, query: str, k: int = 4
    ) -> List[Document]:
        """Return the top-k most relevant Document chunks for *query*."""
        self._ensure_loaded()
        return self._index.similarity_search(query, k=k)

    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> List[Tuple[Document, float]]:
        """Return (Document, L2-distance) pairs for the top-k results."""
        self._ensure_loaded()
        return self._index.similarity_search_with_score(query, k=k)

    def mmr_search(
        self,
        query: str,
        k: int = 8,
        fetch_k: int = 20,
        lambda_mult: float = 0.6,
    ) -> List[Document]:
        """
        Max Marginal Relevance search.
        Balances relevance (high similarity) against diversity (low redundancy).

        Args:
            query:       The user question.
            k:           Number of final documents to return.
            fetch_k:     Candidate pool size before MMR re-ranking (should be >> k).
            lambda_mult: 1.0 = pure relevance, 0.0 = pure diversity. 0.6 is a
                         good balance for RAG.
        Returns:
            List of Document objects, ordered by MMR score.
        """
        self._ensure_loaded()
        # Clamp fetch_k to index size to avoid FAISS errors on small indexes
        n_total = self._index.index.ntotal
        fetch_k = min(fetch_k, n_total)
        k       = min(k, n_total)
        return self._index.max_marginal_relevance_search(
            query, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def is_ready(self) -> bool:
        """True if an index is available (in memory or on disk)."""
        if self._index is not None:
            return True
        return self.load()

    def _ensure_loaded(self) -> None:
        if self._index is None:
            loaded = self.load()
            if not loaded or self._index is None:
                raise RuntimeError(
                    "No FAISS index available. Please upload and process documents first."
                )

    @property
    def index(self) -> Optional[FAISS]:
        return self._index
