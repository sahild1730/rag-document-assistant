"""
embeddings.py
-------------
Wraps the Hugging Face sentence-transformers model used to convert text
into dense vector embeddings.  The model is cached after the first load
so repeated calls within the same process are fast.
"""

import logging
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# Default embedding model – lightweight and well-suited for semantic search
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    """
    Singleton-style wrapper around a HuggingFace embedding model.
    The underlying model is loaded once and reused.
    """

    _instance = None

    def __new__(cls, model_name: str = DEFAULT_MODEL):
        # Simple module-level singleton so the model is loaded only once
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(self, model_name: str = DEFAULT_MODEL):
        if self._initialised:
            return  # already loaded
        self.model_name = model_name
        logger.info("Loading embedding model: %s", model_name)
        self._embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self._initialised = True
        logger.info("Embedding model loaded successfully.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Return the underlying LangChain-compatible embeddings object."""
        return self._embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        return self._embeddings.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document strings."""
        return self._embeddings.embed_documents(texts)

    @staticmethod
    def get_model_name() -> str:
        """Return the name of the currently loaded model."""
        instance = EmbeddingModel._instance
        return instance.model_name if instance else DEFAULT_MODEL
