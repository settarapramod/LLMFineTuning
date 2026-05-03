from __future__ import annotations

from rag_lab.chunking import chunk_documents
from rag_lab.config import RAGConfig
from rag_lab.embedder import Embedder
from rag_lab.generator import generate_answer
from rag_lab.loaders import load_markdown_documents
from rag_lab.retrievers import retrieve
from rag_lab.vector_store import InMemoryVectorStore


class RAGPipeline:
    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self.embedder = Embedder(config.embedding_model)

        docs = load_markdown_documents(config.data_dir)
        if not docs:
            raise ValueError(
                f"No markdown documents found in data directory: {config.data_dir}"
            )

        self.chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)
        if not self.chunks:
            raise ValueError(
                "No chunks were produced from the knowledge base. "
                "Check chunk settings and document content."
            )

        vectors = self.embedder.embed([c.text for c in self.chunks])
        self.store = InMemoryVectorStore(self.chunks, vectors)

    def retrieve(self, question: str):
        return retrieve(
            query=question,
            store=self.store,
            embed_fn=self.embedder.embed,
            top_k=self.config.top_k,
            use_hybrid=self.config.use_hybrid,
            alpha=self.config.hybrid_alpha,
            use_query_expansion=self.config.use_query_expansion,
            use_mmr=self.config.use_mmr,
            mmr_lambda=self.config.mmr_lambda,
        )

    def ask(self, question: str) -> dict:
        results = self.retrieve(question)
        answer = generate_answer(question, results)
        return {
            "question": question,
            "answer": answer,
            "sources": [r.chunk.doc_id for r in results],
        }
