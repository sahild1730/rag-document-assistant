"""
text_splitter.py
----------------
Splits raw page text into smaller overlapping chunks suitable for embedding.
Uses LangChain's RecursiveCharacterTextSplitter under the hood and preserves
source metadata (document name, page number) in each chunk.
"""

import logging
from typing import List, Dict, Any

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

logger = logging.getLogger(__name__)

# Sensible defaults – override via constructor or environment
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


class TextSplitter:
    """
    Converts a list of page dicts (from PDFLoader) into LangChain Document
    objects with clean chunk text and full metadata.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        logger.debug(
            "TextSplitter initialised (chunk_size=%d, overlap=%d)",
            chunk_size,
            chunk_overlap,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def split_pages(self, pages: List[Dict[str, Any]]) -> List[Document]:
        """
        Split a list of page dicts into LangChain Document chunks.

        Args:
            pages: Output from PDFLoader.load_pdf / load_multiple_pdfs.

        Returns:
            List of LangChain Document objects with metadata.
        """
        documents: List[Document] = []
        for page in pages:
            chunks = self._splitter.split_text(page["text"])
            for idx, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": page["source"],
                        "page": page["page"],
                        "chunk_index": idx,
                        "file_path": page.get("file_path", ""),
                    },
                )
                documents.append(doc)

        logger.info(
            "Split %d pages into %d chunks", len(pages), len(documents)
        )
        return documents

    def get_chunk_stats(self, documents: List[Document]) -> Dict[str, Any]:
        """Return simple statistics about a list of Document chunks."""
        if not documents:
            return {"total_chunks": 0, "avg_chunk_length": 0, "sources": []}

        lengths = [len(d.page_content) for d in documents]
        sources = list({d.metadata.get("source", "unknown") for d in documents})
        return {
            "total_chunks": len(documents),
            "avg_chunk_length": sum(lengths) // len(lengths),
            "min_chunk_length": min(lengths),
            "max_chunk_length": max(lengths),
            "sources": sorted(sources),
        }
