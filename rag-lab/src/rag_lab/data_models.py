from dataclasses import dataclass


@dataclass
class Document:
    doc_id: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
