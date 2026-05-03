from pathlib import Path

from rag_lab.data_models import Document


def load_markdown_documents(data_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(data_dir.glob("*.md")):
        docs.append(Document(doc_id=path.stem, text=path.read_text(encoding="utf-8")))
    return docs
