from __future__ import annotations

import re
from collections import Counter

import numpy as np

from rag_lab.data_models import RetrievedChunk
from rag_lab.vector_store import InMemoryVectorStore


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def lexical_score(query: str, text: str) -> float:
    q = Counter(tokenize(query))
    d = Counter(tokenize(text))
    if not q:
        return 0.0
    overlap = sum(min(q[t], d[t]) for t in q)
    norm = sum(q.values())
    return overlap / max(1, norm)


def expand_query(query: str) -> list[str]:
    expansions = [query]
    expansions.append(f"Explain in simple words: {query}")
    expansions.append(f"Definition and key idea of {query}")
    return expansions


def _mmr_select(
    chunks_with_vectors: list[tuple[RetrievedChunk, np.ndarray]],
    query_vec: np.ndarray,
    lambda_mult: float,
    top_k: int,
) -> list[RetrievedChunk]:
    if not chunks_with_vectors:
        return []

    selected: list[int] = []
    remaining = set(range(len(chunks_with_vectors)))

    while remaining and len(selected) < top_k:
        best_idx = None
        best_value = -1e9

        for i in remaining:
            item, vec = chunks_with_vectors[i]
            relevance = float(np.dot(vec, query_vec))
            diversity = 0.0
            if selected:
                diversity = max(
                    float(np.dot(vec, chunks_with_vectors[j][1])) for j in selected
                )
            value = lambda_mult * relevance - (1 - lambda_mult) * diversity
            value += 0.01 * item.score

            if value > best_value:
                best_value = value
                best_idx = i

        selected.append(best_idx)
        remaining.remove(best_idx)

    return [chunks_with_vectors[i][0] for i in selected]


def retrieve(
    query: str,
    store: InMemoryVectorStore,
    embed_fn,
    top_k: int,
    use_hybrid: bool,
    alpha: float,
    use_query_expansion: bool,
    use_mmr: bool,
    mmr_lambda: float,
) -> list[RetrievedChunk]:
    queries = expand_query(query) if use_query_expansion else [query]

    scored: dict[str, tuple[RetrievedChunk, np.ndarray]] = {}
    main_query_vec = np.array(embed_fn([query])[0], dtype=np.float32)
    for q in queries:
        qvec = embed_fn([q])[0]
        dense = store.dense_search(qvec, top_k * 4)

        for chunk, dscore, chunk_vec in dense:
            lscore = lexical_score(q, chunk.text) if use_hybrid else 0.0
            final = alpha * dscore + (1 - alpha) * lscore if use_hybrid else dscore
            prev = scored.get(chunk.chunk_id)
            if prev is None or final > prev[1]:
                scored[chunk.chunk_id] = (
                    RetrievedChunk(chunk=chunk, score=final),
                    np.array(chunk_vec, dtype=np.float32),
                )

    ranked = sorted(scored.values(), key=lambda x: x[0].score, reverse=True)[: top_k * 3]
    if use_mmr:
        return _mmr_select(ranked, main_query_vec, mmr_lambda, top_k)
    return [item[0] for item in ranked[:top_k]]
