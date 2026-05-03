from rag_lab.data_models import RetrievedChunk


def compress_context(chunks: list[RetrievedChunk], max_chars: int = 1200) -> str:
    lines: list[str] = []
    used = 0

    for item in chunks:
        snippet = item.chunk.text.strip()
        if not snippet:
            continue
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(snippet) > remaining:
            snippet = snippet[:remaining]
        lines.append(f"[{item.chunk.doc_id}] {snippet}")
        used += len(snippet)

    return "\n".join(lines)


def generate_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "I could not find relevant context for this question."

    context = compress_context(chunks)
    answer = (
        f"Question: {question}\n\n"
        "Answer (grounded summary):\n"
        f"{context}\n\n"
        "Key idea: Use retrieved evidence above to answer with traceable context."
    )
    return answer
