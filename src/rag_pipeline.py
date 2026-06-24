"""
rag_pipeline.py
---------------
Production RAG pipeline: smart retrieval + strict Groq generation.

Retrieval strategy (auto-selected by document size):
  SMALL  (total chunks < 20): bypass FAISS entirely — send the full
         document text to Groq so nothing can be missed by retrieval.
  LARGE  (chunks >= 20): MMR k=10 (fetch_k=30) merged with
         similarity_search_with_score k=10, plus keyword-boosting for
         factual questions (duration, date, location, eligibility, …).

Generation:
  - Groq llama-3.1-8b-instant with a strict no-hallucination system prompt.
  - Extractive sentence-ranking fallback when no Groq key is set.

Every answer() call returns a "chunks" key with full debug info.
"""

import logging
import os
import re
from typing import List, Dict, Any, Tuple, Optional

from langchain.schema import Document
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

GROQ_MODEL = "llama-3.1-8b-instant"

# Documents with fewer than this many chunks get full-text mode
SMALL_DOC_THRESHOLD = 20

# For large docs: retrieve this many chunks via each method
TOP_K = 10

# Keywords that flag a factual/specific question needing careful retrieval
FACTUAL_KEYWORDS = [
    "duration", "how long", "period", "months", "weeks", "days",
    "location", "where", "remote", "office", "onsite", "on-site",
    "when", "date", "deadline", "start", "end",
    "eligibility", "who can", "qualification", "requirement",
    "salary", "stipend", "pay", "compensation",
    "role", "responsibilities", "duties",
]

# ── Prompts ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a document question-answering assistant.

STRICT RULES — follow every one without exception:
1. Answer ONLY using the provided document context below.
2. NEVER infer, assume, or guess any information not explicitly written in the context.
3. NEVER use external knowledge or general knowledge about the topic.
4. Do NOT paraphrase vaguely — use the exact facts from the text (numbers, durations, dates, names).
5. If the answer is not explicitly present in the context, respond with exactly:
   "The answer is not available in the retrieved document context."
6. Do NOT say things like "typically", "usually", "generally", or make any assumption.
7. Do NOT mention chunk numbers, excerpt labels, or source markers in your answer.
8. Keep the answer concise and factual."""

RAG_PROMPT = """\
DOCUMENT CONTEXT:
{context}

---
QUESTION: {question}

Answer strictly using only the document context above. \
If the exact answer is not present in the context, say: \
"The answer is not available in the retrieved document context." \
Do not infer or guess."""


class RAGPipeline:
    """
    Smart RAG pipeline:
      - Small docs  → full-text mode (no retrieval, no missed chunks)
      - Large docs  → MMR + similarity retrieval with keyword boosting
    """

    def __init__(
        self,
        vector_store: VectorStore,
        groq_api_key: str = "",
        top_k: int = TOP_K,
        temperature: float = 0.0,        # 0 = deterministic, no creative guessing
        # legacy compat
        llm_model: str = "",
        api_token: str = "",
        max_new_tokens: int = 512,
    ):
        self.vector_store = vector_store
        self.top_k        = top_k
        self.temperature  = temperature
        self._groq_key    = groq_api_key or os.getenv("GROQ_API_KEY", "")
        self._groq_client = None
        self._embedder    = None
        # Full document store (all chunks) — populated by set_all_documents()
        self._all_documents: List[Document] = []

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #
    def set_groq_key(self, key: str):
        self._groq_key = key.strip()
        self._groq_client = None

    def has_groq_key(self) -> bool:
        return bool(self._groq_key)

    def set_all_documents(self, docs: List[Document]):
        """Called by app.py after processing to keep a full-text copy."""
        self._all_documents = docs

    def answer(self, question: str) -> Dict[str, Any]:
        if not self.vector_store.is_ready():
            return {
                "answer":  "No documents indexed yet. Please upload and process PDFs first.",
                "sources": [],
                "context": "",
                "mode":    "none",
                "chunks":  [],
                "retrieval_mode": "none",
            }

        total_chunks = len(self._all_documents)
        use_full_text = (total_chunks > 0 and total_chunks < SMALL_DOC_THRESHOLD)

        if use_full_text:
            # ── SMALL DOC: send everything ────────────────────────────
            logger.info(
                "Small doc mode (%d chunks < %d) — sending full text",
                total_chunks, SMALL_DOC_THRESHOLD
            )
            context, merged, retrieval_mode = self._full_text_context()
        else:
            # ── LARGE DOC: MMR + similarity + keyword boost ───────────
            logger.info(
                "Large doc mode (%d chunks) — MMR + similarity retrieval",
                total_chunks
            )
            context, merged, retrieval_mode = self._retrieve(question)

        chunks = self._build_chunk_debug(merged)

        # Generate
        if self._groq_key:
            answer_text = self._groq_answer(question, context)
            mode = "groq"
        else:
            answer_text = self._extractive_answer(question, [d for d, _ in merged])
            mode = "extractive"

        sources = self._build_citations(merged)

        return {
            "answer":         answer_text,
            "sources":        sources,
            "context":        context,
            "mode":           mode,
            "chunks":         chunks,
            "retrieval_mode": retrieval_mode,
        }

    # ------------------------------------------------------------------ #
    #  Full-text mode (small documents)                                   #
    # ------------------------------------------------------------------ #
    def _full_text_context(
        self,
    ) -> Tuple[str, List[Tuple[Document, Optional[float]]], str]:
        """Return all chunks as context — no retrieval needed."""
        # Sort by source then page then chunk_index for coherent reading order
        docs = sorted(
            self._all_documents,
            key=lambda d: (
                d.metadata.get("source", ""),
                d.metadata.get("page", 0),
                d.metadata.get("chunk_index", 0),
            ),
        )
        merged: List[Tuple[Document, Optional[float]]] = [(d, None) for d in docs]
        context = self._build_context(docs)
        return context, merged, "full-text"

    # ------------------------------------------------------------------ #
    #  Retrieval mode (large documents)                                   #
    # ------------------------------------------------------------------ #
    def _retrieve(
        self, question: str
    ) -> Tuple[str, List[Tuple[Document, Optional[float]]], str]:
        """MMR + similarity search with keyword boosting for factual questions."""

        # Determine if this is a factual question needing extra care
        q_lower = question.lower()
        is_factual = any(kw in q_lower for kw in FACTUAL_KEYWORDS)

        # Build augmented query for keyword-sensitive questions
        search_query = question
        if is_factual:
            # Extract key nouns from the question and append them
            # so the embedding vector is pulled toward relevant chunks
            kws = [kw for kw in FACTUAL_KEYWORDS if kw in q_lower]
            search_query = question + " " + " ".join(kws[:4])
            logger.info("Factual question detected — augmented query: %s", search_query)

        k = min(self.top_k, self.vector_store.index.ntotal)

        # similarity_search_with_score
        sim_hits = self.vector_store.similarity_search_with_score(search_query, k=k)

        # MMR search
        try:
            mmr_docs = self.vector_store.mmr_search(
                search_query,
                k=k,
                fetch_k=min(30, self.vector_store.index.ntotal),
                lambda_mult=0.5,   # balanced relevance/diversity
            )
        except Exception as exc:
            logger.warning("MMR search failed: %s", exc)
            mmr_docs = []

        merged = self._merge_results(sim_hits, mmr_docs)

        # For factual questions: if top score looks weak, also do a raw
        # keyword search by scanning all stored docs for exact keyword matches
        if is_factual and merged:
            top_score = merged[0][1]
            if top_score is None or top_score > 0.9:
                logger.info("Weak top score (%.4f) — injecting keyword-matched chunks",
                            top_score or 999)
                merged = self._inject_keyword_chunks(question, merged)

        context = self._build_context([d for d, _ in merged])
        return context, merged, "mmr+similarity"

    def _inject_keyword_chunks(
        self,
        question: str,
        existing: List[Tuple[Document, Optional[float]]],
    ) -> List[Tuple[Document, Optional[float]]]:
        """
        Scan ALL stored documents for chunks that contain keywords from
        the question. Insert them at the top of the merged list so Groq
        sees them first.
        """
        # Extract meaningful words (len > 3, not stopwords)
        stopwords = {"what", "when", "where", "which", "that", "this", "with",
                     "from", "have", "does", "will", "your", "about", "there",
                     "their", "been", "they", "were", "more", "also", "some"}
        words = [w.lower() for w in re.findall(r'\b\w{4,}\b', question)
                 if w.lower() not in stopwords]

        if not words:
            return existing

        existing_keys = {doc.page_content[:120] for doc, _ in existing}
        injected: List[Tuple[Document, Optional[float]]] = []

        for doc in self._all_documents:
            key = doc.page_content[:120]
            if key in existing_keys:
                continue
            content_lower = doc.page_content.lower()
            if any(w in content_lower for w in words):
                injected.append((doc, None))
                existing_keys.add(key)
                logger.debug("Keyword-injected chunk from %s p.%s",
                             doc.metadata.get("source"), doc.metadata.get("page"))

        # Put keyword-injected chunks BEFORE the rest so they appear first in context
        return injected + existing

    # ------------------------------------------------------------------ #
    #  Merge helper                                                       #
    # ------------------------------------------------------------------ #
    def _merge_results(
        self,
        sim_hits: List[Tuple[Document, float]],
        mmr_docs: List[Document],
    ) -> List[Tuple[Document, Optional[float]]]:
        seen: Dict[str, Tuple[Document, Optional[float]]] = {}
        for doc, score in sim_hits:
            key = doc.page_content[:120]
            if key not in seen:
                seen[key] = (doc, score)
        for doc in mmr_docs:
            key = doc.page_content[:120]
            if key not in seen:
                seen[key] = (doc, None)

        def sort_key(item: Tuple[Document, Optional[float]]) -> float:
            return item[1] if item[1] is not None else 999.0

        return sorted(seen.values(), key=sort_key)

    # ------------------------------------------------------------------ #
    #  Context builder — includes rich metadata header per chunk          #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_context(docs: List[Document]) -> str:
        parts = []
        for i, doc in enumerate(docs, start=1):
            src   = doc.metadata.get("source", "unknown")
            pg    = doc.metadata.get("page",   "?")
            cidx  = doc.metadata.get("chunk_index", "?")
            # Rich metadata header so Groq can see exactly where each passage is from
            header = f"[Document: {src} | Page: {pg} | Chunk: {cidx}]"
            parts.append(f"{header}\n{doc.page_content.strip()}")
        return "\n\n---\n\n".join(parts)

    # ------------------------------------------------------------------ #
    #  Groq generation                                                    #
    # ------------------------------------------------------------------ #
    def _get_groq_client(self):
        if self._groq_client is None:
            from groq import Groq
            self._groq_client = Groq(api_key=self._groq_key)
        return self._groq_client

    def _groq_answer(self, question: str, context: str) -> str:
        try:
            client = self._get_groq_client()
            prompt = RAG_PROMPT.format(context=context[:8000], question=question)
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=512,
            )
            answer = response.choices[0].message.content.strip()
            logger.info("Groq answer (%d chars): %s…", len(answer), answer[:120])
            return answer
        except Exception as exc:
            logger.error("Groq API call failed: %s", exc)
            err = str(exc)
            if "invalid_api_key" in err.lower() or "401" in err:
                return "⚠️ Invalid Groq API key. Please check the key in the sidebar."
            if "proxies" in err.lower():
                return "⚠️ Groq SDK conflict — run `pip install groq --upgrade` then restart."
            logger.info("Falling back to extractive after Groq error.")
            return self._extractive_answer_from_context(question, context)

    # ------------------------------------------------------------------ #
    #  Extractive fallback                                                #
    # ------------------------------------------------------------------ #
    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        return self._embedder

    def _extractive_answer(self, question: str, docs: List[Document]) -> str:
        try:
            import numpy as np
            embedder = self._get_embedder()
            sentences = []
            for doc in docs:
                for s in re.split(r'(?<=[.!?])\s+', doc.page_content.strip()):
                    s = s.strip()
                    if len(s) > 30:
                        sentences.append(s)
            if not sentences:
                return docs[0].page_content[:500].strip() if docs else (
                    "I couldn't find a relevant answer in the uploaded documents."
                )
            q_emb  = embedder.encode([question], normalize_embeddings=True)
            s_embs = embedder.encode(sentences, normalize_embeddings=True,
                                     batch_size=32, show_progress_bar=False)
            scores = (s_embs @ q_emb.T).squeeze()
            if scores.ndim == 0:
                scores = [float(scores)]
            top_n   = min(4, len(sentences))
            top_idx = sorted(sorted(range(len(scores)),
                                    key=lambda i: scores[i],
                                    reverse=True)[:top_n])
            return " ".join(sentences[i] for i in top_idx) or (
                docs[0].page_content[:500].strip() if docs else "No relevant answer found."
            )
        except Exception as exc:
            logger.error("Extractive answer failed: %s", exc)
            return docs[0].page_content[:500].strip() if docs else (
                "I couldn't find a relevant answer."
            )

    def _extractive_answer_from_context(self, question: str, context: str) -> str:
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', context)
                     if len(s.strip()) > 30]
        if not sentences:
            return context[:500]
        try:
            import numpy as np
            embedder = self._get_embedder()
            q_emb  = embedder.encode([question], normalize_embeddings=True)
            s_embs = embedder.encode(sentences[:80], normalize_embeddings=True,
                                     show_progress_bar=False)
            scores = (s_embs @ q_emb.T).squeeze()
            top_idx = sorted(sorted(range(len(scores)),
                                    key=lambda i: scores[i],
                                    reverse=True)[:4])
            return " ".join(sentences[i] for i in top_idx)
        except Exception:
            return sentences[0] if sentences else context[:500]

    # ------------------------------------------------------------------ #
    #  Debug / citation builders                                          #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_chunk_debug(
        merged: List[Tuple[Document, Optional[float]]]
    ) -> List[Dict[str, Any]]:
        chunks = []
        for i, (doc, score) in enumerate(merged, start=1):
            chunks.append({
                "rank":    i,
                "source":  doc.metadata.get("source",      "unknown"),
                "page":    doc.metadata.get("page",        "?"),
                "chunk_index": doc.metadata.get("chunk_index", "?"),
                "score":   round(float(score), 4) if score is not None else None,
                "content": doc.page_content.strip(),
            })
        return chunks

    @staticmethod
    def _build_citations(
        merged: List[Tuple[Document, Optional[float]]]
    ) -> List[Dict[str, Any]]:
        seen, citations = set(), []
        for doc, score in merged:
            src = doc.metadata.get("source", "unknown")
            pg  = doc.metadata.get("page",   "?")
            key = (src, pg)
            if key not in seen:
                seen.add(key)
                citations.append({
                    "source":  src,
                    "page":    pg,
                    "snippet": doc.page_content[:200].replace("\n", " "),
                    "score":   round(float(score), 4) if score is not None else None,
                })
        return citations
