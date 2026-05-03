from rag_lab.data_models import Chunk, Document


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)

    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start += step

    return chunks


def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for idx, piece in enumerate(chunk_text(doc.text, chunk_size, chunk_overlap)):
            chunk_id = f"{doc.doc_id}::chunk-{idx}"
            chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc.doc_id, text=piece))
    return chunks
