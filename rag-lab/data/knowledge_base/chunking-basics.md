# Chunking Basics

Chunking breaks long source text into smaller pieces that can be embedded and retrieved.
Without chunking, retrieval may miss relevant spans buried in long documents.

Chunk size controls how much context each chunk contains.
Small chunks improve precision but can lose context.
Large chunks preserve context but can lower retrieval precision.

Chunk overlap helps preserve continuity across chunk boundaries.
Overlap can reduce lost information when key facts span the split boundary.

Sentence-aware chunking avoids splitting ideas in awkward places.
It often improves semantic coherence and downstream answer quality.
