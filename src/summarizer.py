"""
summarizer.py
-------------
Extractive document summarizer — no model download, instant results.

Strategy (TextRank-style):
  1. Split each chunk into sentences.
  2. Embed all sentences with the already-cached all-MiniLM-L6-v2 model.
  3. Score each sentence by its average similarity to all others (centrality).
  4. Return top-N central sentences in reading order as the summary.

This reuses the embedding model that is already loaded for FAISS — zero
extra download, instant, and produces coherent summaries.
"""

import logging
import re
from typing import List, Dict, Any

from langchain.schema import Document

logger = logging.getLogger(__name__)


class Summarizer:
    """Extractive summarizer using sentence centrality — no LLM needed."""

    def __init__(
        self,
        llm_model: str = "",       # kept for interface compat, not used
        api_token: str = "",
        max_new_tokens: int = 200,
        temperature: float = 0.3,
    ):
        self._embedder = None

    # ------------------------------------------------------------------
    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        return self._embedder

    # ------------------------------------------------------------------
    def summarize_documents(
        self, documents: List[Document], source_filter: str = ""
    ) -> Dict[str, Any]:

        docs = documents
        if source_filter:
            docs = [d for d in documents
                    if source_filter.lower() in d.metadata.get("source", "").lower()]

        if not docs:
            return {
                "summary": "No content found for the selected document.",
                "source": source_filter or "all",
                "chunk_count": 0,
            }

        # Collect sentences from all chunks (cap to avoid slowness)
        all_sentences: List[str] = []
        for doc in docs[:20]:
            raw = re.split(r'(?<=[.!?])\s+', doc.page_content.strip())
            for s in raw:
                s = s.strip()
                if len(s) > 25:
                    all_sentences.append(s)

        if not all_sentences:
            return {
                "summary": docs[0].page_content[:400],
                "source": source_filter or "all documents",
                "chunk_count": len(docs),
            }

        try:
            import numpy as np
            embedder = self._get_embedder()

            # Embed all sentences
            embs = embedder.encode(
                all_sentences,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )

            # Centrality score = mean cosine similarity to all other sentences
            sim_matrix = embs @ embs.T          # (N, N) cosine similarities
            centrality = sim_matrix.mean(axis=1)

            # Pick top sentences (roughly 15% of total, min 3 max 8)
            n_top = max(3, min(8, len(all_sentences) // 6 + 1))
            top_idx = np.argsort(centrality)[::-1][:n_top]
            top_idx_ordered = sorted(top_idx)   # preserve reading order

            summary = " ".join(all_sentences[i] for i in top_idx_ordered)

        except Exception as exc:
            logger.error("Extractive summarization failed: %s", exc)
            # Plain fallback: first 400 chars of first chunk
            summary = docs[0].page_content[:400].strip()

        return {
            "summary": summary,
            "source": source_filter or "all documents",
            "chunk_count": len(docs),
        }
