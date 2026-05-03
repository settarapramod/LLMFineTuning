from __future__ import annotations

import numpy as np

from rag_lab.data_models import Chunk


class InMemoryVectorStore:
    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.chunks = chunks
        self.matrix = np.array(vectors, dtype=np.float32)

    def dense_search(
        self, query_vec: list[float], top_k: int
    ) -> list[tuple[Chunk, float, list[float]]]:
        q = np.array(query_vec, dtype=np.float32)
        sims = self.matrix @ q
        idx = np.argsort(-sims)[:top_k]
        return [
            (self.chunks[i], float(sims[i]), self.matrix[i].tolist())
            for i in idx
        ]
