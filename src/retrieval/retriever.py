"""Hybrid evidence retrieval (BM25 + TF-IDF + optional dense SentenceTransformer)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.retrieval.claim_extractor import split_sentences
from src.schemas import EvidenceItem

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


class BM25Index:
    """Lightweight Okapi BM25 scorer over a list of text passages."""

    def __init__(self, corpus: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = list(corpus)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(doc) for doc in self.corpus]
        self.doc_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avg_dl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0

        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            for term in set(tokens):
                df[term] += 1
        n_docs = len(self.corpus)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_query(self, query: str) -> List[float]:
        if not self.corpus:
            return []
        q_tokens = _tokenize(query)
        scores: List[float] = []
        for idx, freqs in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx] or 1
            score = 0.0
            for term in q_tokens:
                if term not in freqs:
                    continue
                tf = freqs[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)
            scores.append(score)
        return scores


class EvidenceRetriever:
    """Retrieves top-k ranked evidence passages from context and knowledge sources."""

    def __init__(
        self,
        chunk_size_sentences: int = 2,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        embedding_model: Optional[Any] = None,
    ) -> None:
        self.chunk_size_sentences = max(1, chunk_size_sentences)
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.embedding_model = embedding_model

    def build_passages(
        self,
        context: str,
        knowledge_chunks: Optional[List[str]] = None,
    ) -> List[tuple[str, str]]:
        """Split context into overlapping sentence passages and merge optional knowledge chunks."""
        passages: List[tuple[str, str]] = []
        seen: set[str] = set()

        sentences = split_sentences(context or "")
        if sentences:
            # Include individual sentences and multi-sentence windows for better recall
            for sent in sentences:
                norm = sent.lower()
                if norm not in seen:
                    seen.add(norm)
                    passages.append((sent, "context"))
            if self.chunk_size_sentences > 1 and len(sentences) > 1:
                for i in range(0, len(sentences) - self.chunk_size_sentences + 1):
                    window = " ".join(sentences[i : i + self.chunk_size_sentences])
                    norm = window.lower()
                    if norm not in seen:
                        seen.add(norm)
                        passages.append((window, "context_window"))
        elif (context or "").strip():
            passages.append((context.strip(), "context"))

        for chunk in knowledge_chunks or []:
            text = (chunk or "").strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                passages.append((text, "knowledge_base"))

        return passages

    def retrieve(
        self,
        query: str,
        context: str,
        knowledge_chunks: Optional[List[str]] = None,
        top_k: int = 3,
    ) -> List[EvidenceItem]:
        """Rank evidence passages for a claim using BM25, TF-IDF, and optional dense embeddings."""
        passages = self.build_passages(context=context, knowledge_chunks=knowledge_chunks)
        if not passages or not (query or "").strip():
            return []

        texts = [p[0] for p in passages]
        sources = [p[1] for p in passages]

        bm25_raw = np.asarray(BM25Index(texts, k1=self.bm25_k1, b=self.bm25_b).score_query(query), dtype=float)
        bm25_max = float(np.max(bm25_raw)) if len(bm25_raw) else 0.0
        bm25_norm = bm25_raw / bm25_max if bm25_max > 0 else np.zeros_like(bm25_raw)

        tfidf_scores = self._compute_tfidf_similarity(query, texts)
        sparse_scores = 0.5 * bm25_norm + 0.5 * tfidf_scores

        dense_scores = self._compute_dense_similarity(query, texts)
        if dense_scores is not None:
            combined = self.sparse_weight * sparse_scores + self.dense_weight * dense_scores
        else:
            combined = sparse_scores

        ranked_indices = np.argsort(-combined)[: max(1, top_k)]
        results: List[EvidenceItem] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            score = float(combined[idx])
            results.append(
                EvidenceItem(
                    text=texts[idx],
                    source=sources[idx],
                    score=round(score, 4),
                    rank=rank,
                    metadata={
                        "bm25": round(float(bm25_norm[idx]), 4),
                        "tfidf": round(float(tfidf_scores[idx]), 4),
                        "dense": round(float(dense_scores[idx]), 4) if dense_scores is not None else None,
                    },
                )
            )
        return results

    @staticmethod
    def _compute_tfidf_similarity(query: str, texts: Sequence[str]) -> np.ndarray:
        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            matrix = vectorizer.fit_transform([query, *texts])
            sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            return np.clip(sims, 0.0, 1.0)
        except ValueError:
            return np.zeros(len(texts), dtype=float)

    def _compute_dense_similarity(self, query: str, texts: Sequence[str]) -> Optional[np.ndarray]:
        if self.embedding_model is None:
            return None
        try:
            q_emb = self.embedding_model.encode([query], normalize_embeddings=True)
            d_emb = self.embedding_model.encode(list(texts), normalize_embeddings=True)
            sims = np.matmul(np.asarray(q_emb), np.asarray(d_emb).T).flatten()
            return np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
        except Exception:
            return None
